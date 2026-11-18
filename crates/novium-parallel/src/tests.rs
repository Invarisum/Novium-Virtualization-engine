//! Tests for parallelism modes, topology, and planning.

use std::collections::HashMap;

use crate::mode::{ParallelGroup, ParallelMode, ParallelTopology};
use crate::planner::{plan, ParallelRequest};

fn base_req() -> ParallelRequest {
    ParallelRequest {
        total_flops: 1e12,
        weight_bytes: 800,
        kv_bytes: 0,
        layers: 8,
        experts: 1,
        seq_len: 1024,
        replicas: 1,
    }
}

#[test]
fn tp_triggers_when_weights_do_not_fit() {
    let mut req = base_req();
    req.weight_bytes = 1_000; // > memory(100) * world_size(8) = 800
    let p = plan(&req, 8, 100).unwrap();
    assert!(
        p.degree(ParallelMode::Tensor) > 1,
        "TP should trigger: {}",
        p.reason
    );
    assert_eq!(p.degree(ParallelMode::Tensor), 2);
}

#[test]
fn tp_does_not_trigger_when_weights_fit() {
    let req = base_req(); // 800 bytes, 100 * 8 = 800 capacity
    let p = plan(&req, 8, 100).unwrap();
    assert_eq!(p.degree(ParallelMode::Tensor), 1);
}

#[test]
fn pp_triggers_for_many_layers() {
    let mut req = base_req();
    req.layers = 64; // layers >= 32 forces pipeline parallelism
    let p = plan(&req, 8, 100).unwrap();
    assert!(
        p.degree(ParallelMode::Pipeline) > 1,
        "PP should trigger: {}",
        p.reason
    );
    assert_eq!(p.degree(ParallelMode::Pipeline), 2);
}

#[test]
fn pp_triggers_when_layer_still_too_large() {
    let mut req = base_req();
    req.layers = 2;
    req.weight_bytes = 1_000; // per-layer = 500 > 100 with TP=1
                              // weight 1000 > 100*8 so TP=2 -> per-layer after TP = 250 > 100 -> PP>1
    let p = plan(&req, 8, 100).unwrap();
    assert!(
        p.degree(ParallelMode::Pipeline) > 1,
        "PP should trigger: {}",
        p.reason
    );
}

#[test]
fn ep_triggers_for_moe_when_enough_ranks() {
    let mut req = base_req();
    req.weight_bytes = 80; // fits everywhere, no TP/PP
    req.experts = 8;
    let p = plan(&req, 8, 100).unwrap();
    assert!(
        p.degree(ParallelMode::Expert) > 1,
        "EP should trigger: {}",
        p.reason
    );
    assert_eq!(p.degree(ParallelMode::Expert), 8);
}

#[test]
fn ep_does_not_trigger_without_enough_ranks() {
    let mut req = base_req();
    req.weight_bytes = 80;
    req.experts = 64; // 8 >= 64/2 is false
    let p = plan(&req, 8, 100).unwrap();
    assert_eq!(p.degree(ParallelMode::Expert), 1);
}

#[test]
fn dp_comes_from_requested_replicas() {
    let mut req = base_req();
    req.weight_bytes = 80;
    req.replicas = 4;
    let p = plan(&req, 8, 100).unwrap();
    assert_eq!(p.degree(ParallelMode::Data), 4, "{}", p.reason);
}

#[test]
fn cp_triggers_for_long_context() {
    let mut req = base_req();
    req.weight_bytes = 80;
    req.seq_len = 32_768;
    let p = plan(&req, 8, 100).unwrap();
    assert!(
        p.degree(ParallelMode::Context) > 1,
        "CP should trigger: {}",
        p.reason
    );
    assert_eq!(p.degree(ParallelMode::Context), 4);
}

#[test]
fn cp_does_not_trigger_for_short_context() {
    let mut req = base_req();
    req.weight_bytes = 80;
    req.seq_len = 8_192; // threshold is strictly greater than
    let p = plan(&req, 8, 100).unwrap();
    assert_eq!(p.degree(ParallelMode::Context), 1);
}

#[test]
fn group_membership_size_and_validation() {
    let g = ParallelGroup::new(ParallelMode::Tensor, "tp_0", vec![0, 1, 2, 3], 8);
    assert_eq!(g.size(), 4);
    assert!(g.is_member(0));
    assert!(g.is_member(3));
    assert!(!g.is_member(4));
    assert!(g.validate().is_ok());
    assert!(g.describe().contains("tp_0"));
}

#[test]
fn group_validation_rejects_bad_groups() {
    let empty = ParallelGroup::new(ParallelMode::Tensor, "empty", vec![], 8);
    assert!(empty.validate().is_err());

    let out_of_range = ParallelGroup::new(ParallelMode::Data, "oor", vec![0, 8], 8);
    assert!(out_of_range.validate().is_err());

    let duplicate = ParallelGroup::new(ParallelMode::Data, "dup", vec![1, 1], 8);
    assert!(duplicate.validate().is_err());

    let zero_world = ParallelGroup::new(ParallelMode::Data, "zero", vec![0], 0);
    assert!(zero_world.validate().is_err());
}

#[test]
fn topology_queries_and_describe() {
    let groups = vec![
        ParallelGroup::new(ParallelMode::Tensor, "tp_0", vec![0, 1], 4),
        ParallelGroup::new(ParallelMode::Tensor, "tp_1", vec![2, 3], 4),
        ParallelGroup::new(ParallelMode::Data, "dp_0", vec![0, 2], 4),
        ParallelGroup::new(ParallelMode::Data, "dp_1", vec![1, 3], 4),
    ];
    let topo = ParallelTopology::new(4, groups);
    assert!(topo.validate().is_ok());

    assert_eq!(topo.rank_groups(0).len(), 2);
    assert_eq!(topo.rank_groups(3).len(), 2);

    let g = topo.group(ParallelMode::Tensor, "tp_1").unwrap();
    assert_eq!(g.ranks, vec![2, 3]);
    assert!(topo.group(ParallelMode::Expert, "tp_1").is_none());
    assert!(topo.group(ParallelMode::Tensor, "missing").is_none());

    let desc = topo.describe();
    assert!(desc.contains("ParallelTopology(world_size=4)"));
    assert!(desc.contains("tp_0[0,1]"));
}

#[test]
fn every_mode_group_partitions_the_world() {
    let mut req = base_req();
    req.weight_bytes = 4_000;
    req.layers = 64;
    req.experts = 8;
    req.seq_len = 65_536;
    req.replicas = 2;
    let p = plan(&req, 16, 100).unwrap();
    assert!(p.validate_groups(16).is_ok());

    for mode in [
        ParallelMode::Tensor,
        ParallelMode::Pipeline,
        ParallelMode::Data,
        ParallelMode::Expert,
        ParallelMode::Context,
    ] {
        let mut counts: HashMap<usize, usize> = HashMap::new();
        for g in p.groups.iter().filter(|g| g.mode == mode) {
            g.validate().unwrap();
            for &r in &g.ranks {
                *counts.entry(r).or_insert(0) += 1;
            }
        }
        assert_eq!(counts.len(), 16, "mode {:?} did not cover all ranks", mode);
        assert!(
            counts.values().all(|&c| c == 1),
            "mode {:?} overlapped ranks",
            mode
        );
    }
}

#[test]
fn mixed_mode_plan_for_large_moe_and_long_context() {
    let mut req = base_req();
    req.weight_bytes = 4_000;
    req.layers = 64;
    req.experts = 8;
    req.seq_len = 65_536;
    req.replicas = 2;

    let p = plan(&req, 16, 100).unwrap();
    for mode in [
        ParallelMode::Tensor,
        ParallelMode::Pipeline,
        ParallelMode::Data,
        ParallelMode::Expert,
        ParallelMode::Context,
    ] {
        assert!(
            p.degree(mode) > 1,
            "expected {:?} in mixed plan: {}",
            mode,
            p.reason
        );
    }
    assert_eq!(p.mode_sizes.len(), 5);
    assert_eq!(p.degree(ParallelMode::Expert), 8);
    assert_eq!(p.degree(ParallelMode::Context), 8);
    assert!(p.describe().contains("ParallelPlan"));
    assert!(!p.reason.is_empty());
}

#[test]
fn plan_is_deterministic() {
    let mut req = base_req();
    req.weight_bytes = 4_000;
    req.layers = 64;
    req.experts = 8;
    req.seq_len = 65_536;
    req.replicas = 2;

    let a = plan(&req, 16, 100).unwrap();
    let b = plan(&req, 16, 100).unwrap();
    assert_eq!(a.mode_sizes, b.mode_sizes);
    assert_eq!(a.reason, b.reason);
    assert_eq!(a.groups.len(), b.groups.len());
    for (ga, gb) in a.groups.iter().zip(b.groups.iter()) {
        assert_eq!(ga.name, gb.name);
        assert_eq!(ga.ranks, gb.ranks);
    }
}

#[test]
fn invalid_inputs_return_errors() {
    let req = base_req();
    assert!(plan(&req, 0, 100).is_err(), "world_size = 0 must fail");
    assert!(plan(&req, 8, 0).is_err(), "memory_per_rank = 0 must fail");
}

#[test]
fn single_rank_plan_is_valid() {
    let req = base_req();
    let p = plan(&req, 1, 1_000_000).unwrap();
    assert_eq!(p.groups.len(), 5);
    for (_, d) in &p.mode_sizes {
        assert_eq!(*d, 1);
    }
    assert!(p.validate_groups(1).is_ok());
}
