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
    /// Number of weight-routing decisions recorded for this plan (0 until a
    /// session calls `route_weights`).
    pub weight_routes: usize,
}

impl FusionPlan {
    /// Human-readable single-line summary (handy for logs and diagnostics).
    pub fn describe(&self) -> String {
        format!(
            "FusionPlan {{ virtual_device_id: {}, members: {}, total_memory_bytes: {}, placements: {}, tensor_parallel_degree: {}, weight_routes: {} }}",
            self.virtual_device_id,
            self.members,
            self.total_memory_bytes,
            self.placements.len(),
            self.tensor_parallel_degree,
            self.weight_routes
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
        weight_routes: 0,
    })
}

// ---------------------------------------------------------------------------
// Link-aware weight routing
// ---------------------------------------------------------------------------
//
// The link types below intentionally mirror `novium_transport::{LinkKind,
// LinkProfile, LinkEndpoint}`. They are defined locally so this crate keeps
// compiling while the sibling `novium-transport` crate is being created. Once
// `novium-transport.workspace = true` is added to this crate's Cargo.toml, the
// parent can replace these three definitions with a `pub use novium_transport::…`
// re-export: the router signatures and the `transfer_ms` method are identical.

/// Kind of physical interconnect between two fusion members.
///
/// Mirror of `novium_transport::LinkKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LinkKind {
    Local,
    SharedMemory,
    Pcie,
    Nvlink,
    Infiniband,
    Ethernet,
    Rdma,
    Unknown,
}

/// Bandwidth / latency characteristics of one link.
///
/// Mirror of `novium_transport::LinkProfile`.
#[derive(Debug, Clone, PartialEq)]
pub struct LinkProfile {
    pub kind: LinkKind,
    pub name: String,
    /// Gigabits per second.
    pub bandwidth_gbps: f64,
    pub latency_us: f64,
    pub mtu: u32,
    pub reliable: bool,
    pub ip_based: bool,
}

impl LinkProfile {
    /// Estimated one-way transfer time in milliseconds (payload + latency).
    pub fn transfer_ms(&self, bytes: u64) -> f64 {
        let latency = if self.latency_us.is_finite() {
            self.latency_us.max(0.0) / 1000.0
        } else {
            0.0
        };
        let payload = if self.bandwidth_gbps.is_finite() && self.bandwidth_gbps > 0.0 {
            // bytes * 8 bits / (gbps * 1e9 bits/s) * 1000 ms/s
            (bytes as f64) * 8.0 / (self.bandwidth_gbps * 1e6)
        } else {
            f64::INFINITY
        };
        latency + payload
    }
}

/// One endpoint of a link, as seen from a fusion member.
///
/// Mirror of `novium_transport::LinkEndpoint`.
#[derive(Debug, Clone, PartialEq)]
pub struct LinkEndpoint {
    pub profile: LinkProfile,
    pub addr: String,
}

/// Convert a real transport link kind into the router's internal topology class.
impl From<novium_transport::LinkKind> for LinkKind {
    fn from(k: novium_transport::LinkKind) -> Self {
        use novium_transport::LinkKind as T;
        match k {
            T::Ethernet | T::Wifi => Self::Ethernet,
            T::UsbC | T::Usb | T::Thunderbolt => Self::Pcie,
            T::Qsfp => Self::Infiniband,
            T::Rdma => Self::Rdma,
            T::Loopback => Self::Local,
            T::Virtual => Self::SharedMemory,
        }
    }
}

impl From<&novium_transport::LinkEndpoint> for LinkEndpoint {
    fn from(e: &novium_transport::LinkEndpoint) -> Self {
        let p = &e.profile;
        Self {
            profile: LinkProfile {
                kind: p.kind.into(),
                name: p.name.clone(),
                bandwidth_gbps: p.bandwidth_gbps,
                latency_us: p.latency_us,
                mtu: p.mtu as u32,
                reliable: p.reliable,
                ip_based: p.ip_based,
            },
            addr: e.addr.clone(),
        }
    }
}

/// Route using the real transport layer's discovered links.
pub fn route_weight_transport(
    req: &WeightRequest,
    members: &[crate::FusionMember],
    links: &[novium_transport::LinkEndpoint],
    policy: FusionPolicy,
) -> anyhow::Result<WeightRoute> {
    let local: Vec<LinkEndpoint> = links.iter().map(LinkEndpoint::from).collect();
    route_weight(req, members, &local, policy)
}

/// Batch version of [`route_weight_transport`].
pub fn route_all_transport(
    reqs: &[WeightRequest],
    members: &[crate::FusionMember],
    links: &[novium_transport::LinkEndpoint],
    policy: FusionPolicy,
) -> anyhow::Result<Vec<WeightRoute>> {
    let local: Vec<LinkEndpoint> = links.iter().map(LinkEndpoint::from).collect();
    route_all(reqs, members, &local, policy)
}

/// What the router decided to do with a weight tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteAction {
    /// Run the computation on a single member that already holds the tensor.
    ComputeLocal,
    /// Pull the tensor from another member before computing.
    FetchRemote,
    /// Keep the tensor in host RAM and fetch it on demand.
    StageInRam,
    /// No memory pool fits: spill the tensor to disk.
    OffloadToDisk,
    /// Split the tensor across tensor-parallel members.
    ShardAcross,
    /// Copy the reusable tensor to several members over a cheap link.
    Replicate,
}

/// A weight (or its computation) that needs a placement decision.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightRequest {
    pub tensor_name: String,
    pub bytes: u64,
    pub compute_flops: f64,
    pub quant_bits: u8,
    pub reusable: bool,
}

/// Deterministic result of routing one [`WeightRequest`].
#[derive(Debug, Clone, PartialEq)]
pub struct WeightRoute {
    pub tensor: String,
    pub action: RouteAction,
    pub target_member_id: String,
    pub link_kind: Option<LinkKind>,
    pub estimated_ms: f64,
    pub reason: String,
}

/// A link bandwidth at or above this value makes replication "cheap enough".
const REPLICATE_MIN_GBPS: f64 = 100.0;
/// Effective disk throughput used for `OffloadToDisk` estimates (GB/s).
const DISK_GB_PER_S: f64 = 0.5;

#[inline]
fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

/// Compute time in ms for `req` on a chip with `tflops` TFLOPs.
#[inline]
fn compute_ms(req: &WeightRequest, tflops: f64) -> f64 {
    if !tflops.is_finite() || tflops <= 0.0 {
        return f64::INFINITY;
    }
    if !req.compute_flops.is_finite() || req.compute_flops <= 0.0 {
        return 0.0;
    }
    // Lower quantization -> fewer effective operations -> faster compute.
    let quant = (req.quant_bits.max(1) as f64 / 16.0).clamp(0.25, 1.0);
    req.compute_flops / (tflops * 1e9) * quant
}

/// Link toward member `idx`. When the link list has one entry per member the
/// index is matched; otherwise the fastest link for this payload is used for
/// every member (the "unspecified" case).
fn link_for<'a>(
    links: &'a [LinkEndpoint],
    members_len: usize,
    member_idx: usize,
    bytes: u64,
) -> Option<&'a LinkEndpoint> {
    if links.is_empty() {
        return None;
    }
    if links.len() == members_len {
        links.get(member_idx)
    } else {
        links.iter().min_by(|a, b| {
            a.profile
                .transfer_ms(bytes)
                .total_cmp(&b.profile.transfer_ms(bytes))
        })
    }
}

fn transfer_ms_for(links: &[LinkEndpoint], members_len: usize, idx: usize, bytes: u64) -> f64 {
    link_for(links, members_len, idx, bytes)
        .map(|l| l.profile.transfer_ms(bytes))
        .unwrap_or(0.0)
}

#[derive(Debug, Clone, Copy)]
struct Candidate<'a> {
    idx: usize,
    member: &'a FusionMember,
    compute_ms: f64,
    transfer_ms: f64,
}

impl Candidate<'_> {
    fn est_ms(&self) -> f64 {
        self.compute_ms + self.transfer_ms
    }
}

/// Index of the best candidate: fastest estimate, then role score, then id.
fn best_candidate(cands: &[Candidate<'_>], policy: &FusionPolicy) -> Option<usize> {
    cands
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| {
            a.est_ms()
                .total_cmp(&b.est_ms())
                .then_with(|| {
                    b.member
                        .score(FusionRole::Prefill, policy)
                        .total_cmp(&a.member.score(FusionRole::Prefill, policy))
                })
                .then_with(|| a.member.id.cmp(&b.member.id))
        })
        .map(|(i, _)| i)
}

/// Decide where a weight tensor (or its computation) should live.
///
/// Suitability combines: free memory (must hold the tensor), available TFLOPs,
/// the member's role score under `policy`, and the transfer time of the link
/// toward that member. Ties are broken by member id.
pub fn route_weight(
    req: &WeightRequest,
    members: &[FusionMember],
    links: &[LinkEndpoint],
    policy: FusionPolicy,
) -> Result<WeightRoute> {
    if members.is_empty() {
        bail!("weight routing requires at least one enrolled member");
    }

    let candidates: Vec<Candidate<'_>> = members
        .iter()
        .enumerate()
        .map(|(idx, member)| Candidate {
            idx,
            member,
            compute_ms: compute_ms(req, member.tflops),
            transfer_ms: transfer_ms_for(links, members.len(), idx, req.bytes),
        })
        .collect();

    // 1. A single member holds the tensor and can compute it: run local on the
    //    member with the fastest estimated time.
    let fitting: Vec<Candidate<'_>> = candidates
        .iter()
        .copied()
        .filter(|c| c.member.free_memory_bytes >= req.bytes && c.compute_ms.is_finite())
        .collect();
    if let Some(best) = best_candidate(&fitting, &policy) {
        let c = &fitting[best];
        let kind = link_for(links, members.len(), c.idx, req.bytes).map(|l| l.profile.kind);
        let link_desc = match kind {
            Some(k) => format!("{k:?} link {:.3} ms", c.transfer_ms),
            None => "no link (local)".to_string(),
        };
        return Ok(WeightRoute {
            tensor: req.tensor_name.clone(),
            action: RouteAction::ComputeLocal,
            target_member_id: c.member.id.clone(),
            link_kind: kind,
            estimated_ms: c.est_ms(),
            reason: format!(
                "compute local on {} (free {:.2} GiB >= {:.2} GiB, {:.1} TFLOPs, {})",
                c.member.id,
                gib(c.member.free_memory_bytes),
                gib(req.bytes),
                c.member.tflops,
                link_desc
            ),
        });
    }

    // 1b. One member holds the tensor but cannot compute it, while another can
    //     compute but cannot hold it: fetch the tensor to the compute chip.
    let compute_only: Vec<Candidate<'_>> = candidates
        .iter()
        .copied()
        .filter(|c| c.compute_ms.is_finite() && c.member.free_memory_bytes < req.bytes)
        .collect();
    let storage_only: Vec<&FusionMember> = members
        .iter()
        .filter(|m| m.free_memory_bytes >= req.bytes && (!m.tflops.is_finite() || m.tflops <= 0.0))
        .collect();
    if !compute_only.is_empty() && !storage_only.is_empty() {
        let best = best_candidate(&compute_only, &policy).expect("compute pool is non-empty");
        let c = &compute_only[best];
        let source = storage_only
            .iter()
            .max_by(|a, b| {
                a.free_memory_bytes
                    .cmp(&b.free_memory_bytes)
                    .then_with(|| b.id.cmp(&a.id))
            })
            .expect("storage pool is non-empty");
        return Ok(WeightRoute {
            tensor: req.tensor_name.clone(),
            action: RouteAction::FetchRemote,
            target_member_id: c.member.id.clone(),
            link_kind: link_for(links, members.len(), c.idx, req.bytes)
                .map(|l| l.profile.kind),
            estimated_ms: c.est_ms(),
            reason: format!(
                "tensor only fits {} (no compute); fetch remote to {} (free {:.2} GiB < {:.2} GiB, {:.1} TFLOPs, {:.3} ms link)",
                source.id,
                c.member.id,
                gib(c.member.free_memory_bytes),
                gib(req.bytes),
                c.member.tflops,
                c.transfer_ms
            ),
        });
    }

    // 2. No single member fits, but tensor-parallel members together do.
    let tp: Vec<(usize, &FusionMember)> = members
        .iter()
        .enumerate()
        .filter(|(_, m)| m.can_tensor_parallel && m.free_memory_bytes > 0)
        .collect();
    let tp_total: u128 = tp.iter().map(|(_, m)| m.free_memory_bytes as u128).sum();
    if tp.len() >= 2 && tp_total >= req.bytes as u128 {
        let total_tflops: f64 = tp.iter().map(|(_, m)| m.tflops).sum();
        let shard_compute = compute_ms(req, total_tflops);
        let (target_idx, target) = *tp
            .iter()
            .min_by(|(ia, ma), (ib, mb)| {
                let ta = transfer_ms_for(links, members.len(), *ia, req.bytes);
                let tb = transfer_ms_for(links, members.len(), *ib, req.bytes);
                ta.total_cmp(&tb)
                    .then_with(|| {
                        mb.score(FusionRole::Attention, &policy)
                            .total_cmp(&ma.score(FusionRole::Attention, &policy))
                    })
                    .then_with(|| ma.id.cmp(&mb.id))
            })
            .expect("tensor-parallel pool is non-empty");
        let mut free_order: Vec<(u64, String)> = tp
            .iter()
            .map(|(_, m)| (m.free_memory_bytes, m.id.clone()))
            .collect();
        free_order.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut acc = 0u128;
        let mut shards = 0usize;
        for (free, _) in &free_order {
            acc = acc.saturating_add(*free as u128);
            shards += 1;
            if acc >= req.bytes as u128 {
                break;
            }
        }
        let transfer = transfer_ms_for(links, members.len(), target_idx, req.bytes);
        return Ok(WeightRoute {
            tensor: req.tensor_name.clone(),
            action: RouteAction::ShardAcross,
            target_member_id: target.id.clone(),
            link_kind: link_for(links, members.len(), target_idx, req.bytes)
                .map(|l| l.profile.kind),
            estimated_ms: shard_compute + transfer,
            reason: format!(
                "shard {:.2} GiB across {} tensor-parallel members (combined {:.2} GiB); primary {}",
                gib(req.bytes),
                shards,
                gib(tp_total.min(u64::MAX as u128) as u64),
                target.id
            ),
        });
    }

    // 3. Host RAM can hold it. Replicate a reusable weight only when a cheap
    //    interconnect is available; otherwise stage it once in RAM.
    let ram_members: Vec<&FusionMember> = members.iter().filter(|m| m.shared_memory).collect();
    let ram_total: u128 = ram_members
        .iter()
        .map(|m| m.free_memory_bytes as u128)
        .sum();
    if ram_total >= req.bytes as u128 {
        let cheap_link = links.iter().any(|l| {
            l.profile.bandwidth_gbps.is_finite() && l.profile.bandwidth_gbps >= REPLICATE_MIN_GBPS
        });
        if req.reusable && cheap_link && members.len() >= 2 {
            let best = best_candidate(&candidates, &policy).expect("members are non-empty");
            let c = &candidates[best];
            return Ok(WeightRoute {
                tensor: req.tensor_name.clone(),
                action: RouteAction::Replicate,
                target_member_id: c.member.id.clone(),
                link_kind: link_for(links, members.len(), c.idx, req.bytes)
                    .map(|l| l.profile.kind),
                estimated_ms: c.est_ms(),
                reason: format!(
                    "reusable weight over cheap >= {:.0} Gbps link; replicate across {} members via {}",
                    REPLICATE_MIN_GBPS,
                    members.len(),
                    c.member.id
                ),
            });
        }
        let target = offload_choice(&ram_members).unwrap_or(&members[0]);
        let idx = members.iter().position(|m| m.id == target.id).unwrap_or(0);
        let transfer = transfer_ms_for(links, members.len(), idx, req.bytes);
        let compute = compute_ms(req, target.tflops);
        return Ok(WeightRoute {
            tensor: req.tensor_name.clone(),
            action: RouteAction::StageInRam,
            target_member_id: target.id.clone(),
            link_kind: link_for(links, members.len(), idx, req.bytes).map(|l| l.profile.kind),
            estimated_ms: transfer + compute,
            reason: format!(
                "stage {:.2} GiB in host RAM on {} (RAM pool {:.2} GiB); fetch via {}",
                gib(req.bytes),
                target.id,
                gib(ram_total.min(u64::MAX as u128) as u64),
                if links.is_empty() {
                    "local bus".to_string()
                } else {
                    format!("{:.3} ms link", transfer)
                }
            ),
        });
    }

    // 4. Not even host RAM fits: spill to disk on the best offload member.
    let all: Vec<&FusionMember> = members.iter().collect();
    let target = offload_choice(&all).expect("members are non-empty");
    let disk_ms = req.bytes as f64 / (DISK_GB_PER_S * 1e6);
    Ok(WeightRoute {
        tensor: req.tensor_name.clone(),
        action: RouteAction::OffloadToDisk,
        target_member_id: target.id.clone(),
        link_kind: None,
        estimated_ms: disk_ms,
        reason: format!(
            "no RAM pool fits {:.2} GiB (largest RAM {:.2} GiB); offload to disk on {} at {:.1} GB/s",
            gib(req.bytes),
            gib(ram_total.min(u64::MAX as u128) as u64),
            target.id,
            DISK_GB_PER_S
        ),
    })
}

/// Route every requested weight, in input order.
pub fn route_all(
    reqs: &[WeightRequest],
    members: &[FusionMember],
    links: &[LinkEndpoint],
    policy: FusionPolicy,
) -> Result<Vec<WeightRoute>> {
    reqs.iter()
        .map(|req| route_weight(req, members, links, policy))
        .collect()
}
