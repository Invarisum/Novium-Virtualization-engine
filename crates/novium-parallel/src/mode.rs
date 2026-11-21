//! Parallelism modes and process-group topology primitives.

use std::collections::HashSet;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// The five parallelism strategies supported by the planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParallelMode {
    /// Tensor / intra-layer parallelism: split a layer's matrices across ranks.
    Tensor,
    /// Pipeline / inter-layer parallelism: split the model into stage groups.
    Pipeline,
    /// Data parallelism: replicate the whole model for more throughput.
    Data,
    /// Expert parallelism: shard MoE experts across ranks.
    Expert,
    /// Context parallelism: shard a long sequence across ranks.
    Context,
}

impl ParallelMode {
    /// Short prefix used when naming groups for this mode.
    pub fn prefix(self) -> &'static str {
        match self {
            ParallelMode::Tensor => "tp",
            ParallelMode::Pipeline => "pp",
            ParallelMode::Data => "dp",
            ParallelMode::Expert => "ep",
            ParallelMode::Context => "cp",
        }
    }

    /// Stable, human-readable name for this mode.
    pub fn label(self) -> &'static str {
        match self {
            ParallelMode::Tensor => "tensor",
            ParallelMode::Pipeline => "pipeline",
            ParallelMode::Data => "data",
            ParallelMode::Expert => "expert",
            ParallelMode::Context => "context",
        }
    }
}

/// A single process group for one parallelism mode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallelGroup {
    pub mode: ParallelMode,
    pub name: String,
    pub ranks: Vec<usize>,
    pub world_size: usize,
}

impl ParallelGroup {
    pub fn new(
        mode: ParallelMode,
        name: impl Into<String>,
        ranks: Vec<usize>,
        world_size: usize,
    ) -> Self {
        Self {
            mode,
            name: name.into(),
            ranks,
            world_size,
        }
    }

    /// Whether `rank` belongs to this group.
    pub fn is_member(&self, rank: usize) -> bool {
        self.ranks.contains(&rank)
    }

    /// Number of ranks in this group.
    pub fn size(&self) -> usize {
        self.ranks.len()
    }

    /// Check that the group is structurally valid: non-empty, in-bounds, and
    /// containing no duplicate ranks.
    pub fn validate(&self) -> Result<()> {
        if self.world_size == 0 {
            bail!("group '{}' has world_size = 0", self.name);
        }
        if self.ranks.is_empty() {
            bail!("group '{}' has no ranks", self.name);
        }
        if self.ranks.len() > self.world_size {
            bail!(
                "group '{}' has {} ranks but world_size is {}",
                self.name,
                self.ranks.len(),
                self.world_size
            );
        }
        let mut seen = HashSet::with_capacity(self.ranks.len());
        for &rank in &self.ranks {
            if rank >= self.world_size {
                bail!(
                    "group '{}' contains out-of-range rank {} (world_size {})",
                    self.name,
                    rank,
                    self.world_size
                );
            }
            if !seen.insert(rank) {
                bail!("group '{}' contains duplicate rank {}", self.name, rank);
            }
        }
        Ok(())
    }

    /// One-line description of this group.
    pub fn describe(&self) -> String {
        format!(
            "{}[{}] ({} mode, {} rank(s), world_size {})",
            self.name,
            self.ranks
                .iter()
                .map(|r| r.to_string())
                .collect::<Vec<_>>()
                .join(","),
            self.mode.label(),
            self.size(),
            self.world_size
        )
    }
}

/// All process groups across all modes for a given cluster.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallelTopology {
    pub world_size: usize,
    pub groups: Vec<ParallelGroup>,
}

impl ParallelTopology {
    pub fn new(world_size: usize, groups: Vec<ParallelGroup>) -> Self {
        Self { world_size, groups }
    }

    /// Every group that `rank` is a member of.
    pub fn rank_groups(&self, rank: usize) -> Vec<&ParallelGroup> {
        self.groups.iter().filter(|g| g.is_member(rank)).collect()
    }

    /// Look up a group by mode and exact name.
    pub fn group(&self, mode: ParallelMode, name: &str) -> Option<&ParallelGroup> {
        self.groups
            .iter()
            .find(|g| g.mode == mode && g.name == name)
    }

    /// Validate every group in the topology.
    pub fn validate(&self) -> Result<()> {
        for group in &self.groups {
            if group.world_size != self.world_size {
                bail!(
                    "group '{}' declares world_size {} but topology has {}",
                    group.name,
                    group.world_size,
                    self.world_size
                );
            }
            group.validate()?;
        }
        Ok(())
    }

    /// Multi-line, deterministic description of the topology.
    pub fn describe(&self) -> String {
        let mut out = format!("ParallelTopology(world_size={}):\n", self.world_size);
        for group in &self.groups {
            out.push_str(&format!("  {}\n", group.describe()));
        }
        out
    }
}
