//! Policy-driven placement planner for a fused device.
//!
//! The planner assigns every [`FusionRole`] to the best physical member. When
//! the working set does not fit on a single chip it enables tensor
//! parallelism *only* on members that advertise it, and spills the remaining
//! bytes to an offload member (shared memory / largest RAM preferred).

use std::cmp::Ordering;

use anyhow::{bail, Result};

use crate::device::{FusionMember, FusionPolicy, FusionRole, FUSED_DEVICE_ID};

/// One role-to-chip decision inside a fusion plan.
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    pub role: FusionRole,
    pub member_id: String,
    pub reason: String,
    pub shards: usize,
    pub offload_mem_bytes: u64,
}

/// Complete placement decision for one fused (virtual) device.
#[derive(Debug, Clone, PartialEq)]
pub struct FusionPlan {
    pub virtual_device_id: String,
    pub members: usize,
    pub total_memory_bytes: u64,
    pub placements: Vec<Placement>,
    pub tensor_parallel_degree: usize,
}

impl FusionPlan {
    /// Human-readable single-line summary (handy for logs and diagnostics).
    pub fn describe(&self) -> String {
        format!(
            "FusionPlan {{ virtual_device_id: {}, members: {}, total_memory_bytes: {}, placements: {}, tensor_parallel_degree: {} }}",
            self.virtual_device_id,
            self.members,
            self.total_memory_bytes,
            self.placements.len(),
            self.tensor_parallel_degree
        )
    }
}

const ROLES: [FusionRole; 6] = [
    FusionRole::Prefill,
    FusionRole::Decode,
    FusionRole::Attention,
    FusionRole::Expert,
    FusionRole::Offload,
    FusionRole::Control,
];

fn total_memory(members: &[FusionMember]) -> u64 {
    members
        .iter()
        .fold(0u128, |acc, m| {
            acc.saturating_add(m.free_memory_bytes as u128)
        })
        .min(u64::MAX as u128) as u64
}

/// Highest-scoring member for a role; ties go to the lexicographically first id.
fn best_for<'a>(
    pool: &[&'a FusionMember],
    role: FusionRole,
    policy: &FusionPolicy,
) -> Option<&'a FusionMember> {
    pool.iter()
        .max_by(|a, b| {
            a.score(role, policy)
                .partial_cmp(&b.score(role, policy))
                .unwrap_or(Ordering::Equal)
                .then_with(|| b.id.cmp(&a.id))
        })
        .copied()
}

/// Offload preference: shared memory first, then the largest free RAM, then id.
fn offload_choice<'a>(pool: &[&'a FusionMember]) -> Option<&'a FusionMember> {
    pool.iter()
        .max_by(|a, b| {
            a.shared_memory
                .cmp(&b.shared_memory)
                .then_with(|| a.free_memory_bytes.cmp(&b.free_memory_bytes))
                .then_with(|| b.id.cmp(&a.id))
        })
        .copied()
}

/// Build a fusion plan for `tokens` tokens and a KV-cache of `kv_bytes`.
///
/// Errors only on invalid input: an empty member set or a zero token count.
pub fn plan(
    members: &[FusionMember],
    policy: FusionPolicy,
    tokens: usize,
    kv_bytes: u64,
) -> Result<FusionPlan> {
    if members.is_empty() {
        bail!("device fusion requires at least one enrolled member");
    }
    if tokens == 0 {
        bail!("device fusion requires a positive token count");
    }

    let all: Vec<&FusionMember> = members.iter().collect();
    let tensor_capable: Vec<&FusionMember> =
        members.iter().filter(|m| m.can_tensor_parallel).collect();

    // The primary compute chip decides whether a single device can hold the
    // working set. A big CPU RAM pool alone must not suppress sharding.
    let primary = best_for(&tensor_capable[..], FusionRole::Prefill, &policy)
        .or_else(|| best_for(&all[..], FusionRole::Prefill, &policy))
        .expect("member set was validated as non-empty");
    let primary_capacity = primary.free_memory_bytes;
    let need_shards = kv_bytes > primary_capacity;

    // Only tensor-parallel-capable chips may contribute shards, ordered by
    // their attention score then free memory (id breaks exact ties).
    let mut shard_order = tensor_capable.clone();
    shard_order.sort_by(|a, b| {
        b.score(FusionRole::Attention, &policy)
            .total_cmp(&a.score(FusionRole::Attention, &policy))
            .then_with(|| b.free_memory_bytes.cmp(&a.free_memory_bytes))
            .then_with(|| a.id.cmp(&b.id))
    });

    let (shards, covered) = if need_shards && !shard_order.is_empty() {
        let mut acc = 0u128;
        let mut count = 0usize;
        for member in &shard_order {
            acc = acc.saturating_add(member.free_memory_bytes as u128);
            count += 1;
            if acc >= kv_bytes as u128 {
                break;
            }
        }
        let shards = if count >= 2 && acc > 0 { count } else { 1 };
        (shards, acc.min(kv_bytes as u128) as u64)
    } else if need_shards {
        // No sharding-capable chip: cover what one ordinary member can hold.
        let cap = all
            .iter()
            .map(|m| m.free_memory_bytes)
            .max()
            .unwrap_or(0)
            .min(kv_bytes);
        (1, cap)
    } else {
        (1, kv_bytes)
    };

    let overflow = kv_bytes.saturating_sub(covered);
    let offload = offload_choice(&all).expect("member set was validated as non-empty");

    // Compute roles are drawn from the tensor-parallel pool when sharding is
    // active, so a `shards > 1` placement always names a TP-capable member.
    let compute_pool: &[&FusionMember] = if need_shards && !tensor_capable.is_empty() {
        &tensor_capable[..]
    } else {
        &all[..]
    };

    let mut placements = Vec::with_capacity(ROLES.len());
    for role in ROLES {
        if role == FusionRole::Offload {
            let reason = if overflow > 0 {
                format!(
                    "offload {overflow} overflow bytes to {} (shared_memory={}, free={} bytes)",
                    offload.id, offload.shared_memory, offload.free_memory_bytes
                )
            } else {
                format!(
                    "offload standby on {} (free={} bytes, shared_memory={})",
                    offload.id, offload.free_memory_bytes, offload.shared_memory
                )
            };
            placements.push(Placement {
                role,
                member_id: offload.id.clone(),
                reason,
                shards: 1,
                offload_mem_bytes: overflow,
            });
            continue;
        }

        let member =
            best_for(compute_pool, role, &policy).expect("compute pool was validated as non-empty");
        let role_shards = if member.can_tensor_parallel {
            shards
        } else {
            1
        };
        let reason = if role_shards > 1 {
            format!(
                "{role:?} sharded across {role_shards} tensor-parallel members: {kv_bytes} bytes exceed single-device capacity {primary_capacity}"
            )
        } else {
            format!(
                "{role:?} on {} (score {:.3}, {policy:?} policy, {tokens} tokens)",
                member.id,
                member.score(role, &policy)
            )
        };
        placements.push(Placement {
            role,
            member_id: member.id.clone(),
            reason,
            shards: role_shards,
            offload_mem_bytes: 0,
        });
    }

    tracing::debug!(
        ?policy,
        members = members.len(),
        total_memory_bytes = total_memory(members),
        tensor_parallel_degree = shards,
        "device fusion plan ready"
    );

    Ok(FusionPlan {
        virtual_device_id: FUSED_DEVICE_ID.to_string(),
        members: members.len(),
        total_memory_bytes: total_memory(members),
        placements,
        tensor_parallel_degree: shards,
    })
}
