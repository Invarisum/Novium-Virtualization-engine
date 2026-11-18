//! Tests for heterogeneous role routing, memory overflow, policies and sessions.

use novium_virt_core::{Arch, DeviceMesh, DeviceSpec};

use super::*;

const GIB: u64 = 1024 * 1024 * 1024;

fn member(
    id: &str,
    arch: Arch,
    tflops: f64,
    bw_gbps: f64,
    free_gib: u64,
    latency_us: f64,
    shared_memory: bool,
    can_tensor_parallel: bool,
) -> FusionMember {
    FusionMember {
        id: id.to_string(),
        arch,
        tflops,
        mem_bw_gbps: bw_gbps,
        free_memory_bytes: free_gib * GIB,
        latency_us,
        shared_memory,
        thermal_c: 45.0,
        throttled: false,
        can_tensor_parallel,
    }
}

/// CPU (large shared RAM), iGPU (low latency), dGPU (raw compute).
fn trio() -> Vec<FusionMember> {
    vec![
        member("cpu0", Arch::X86_64, 2.0, 40.0, 64, 4.0, true, false),
        member("igpu0", Arch::IntegratedGpu, 4.0, 80.0, 8, 1.5, true, true),
        member("cuda0", Arch::CudaGpu, 120.0, 900.0, 24, 8.0, false, true),
    ]
}

fn placement<'a>(plan: &'a FusionPlan, role: FusionRole) -> &'a Placement {
    plan.placements
        .iter()
        .find(|p| p.role == role)
        .unwrap_or_else(|| panic!("no placement for {role:?}"))
}

#[test]
fn default_policy_is_balanced() {
    assert_eq!(FusionPolicy::default(), FusionPolicy::Balanced);
}

#[test]
fn routes_roles_across_heterogeneous_members() {
    let plan = plan(&trio(), FusionPolicy::Balanced, 128, 2 * GIB).unwrap();

    assert_eq!(plan.virtual_device_id, FUSED_DEVICE_ID);
    assert_eq!(plan.members, 3);
    assert_eq!(plan.placements.len(), 6);
    assert_eq!(plan.tensor_parallel_degree, 1);

    // Prefill is compute-bound -> dGPU; decode is latency-bound -> iGPU;
    // offload prefers shared memory and the largest RAM -> CPU.
    assert_eq!(placement(&plan, FusionRole::Prefill).member_id, "cuda0");
    assert_eq!(placement(&plan, FusionRole::Decode).member_id, "igpu0");
    assert_eq!(placement(&plan, FusionRole::Offload).member_id, "cpu0");
    assert_eq!(placement(&plan, FusionRole::Offload).offload_mem_bytes, 0);

    for role in [
        FusionRole::Prefill,
        FusionRole::Decode,
        FusionRole::Attention,
        FusionRole::Expert,
        FusionRole::Offload,
        FusionRole::Control,
    ] {
        assert!(!placement(&plan, role).reason.is_empty());
    }
}

#[test]
fn memory_overflow_enables_shards_and_offload() {
    // 40 GiB > any single chip. TP pool (dGPU 24 + iGPU 8 = 32 GiB) is used
    // first, the remaining 8 GiB spills to the CPU's shared RAM.
    let plan = plan(&trio(), FusionPolicy::Balanced, 512, 40 * GIB).unwrap();

    assert_eq!(plan.tensor_parallel_degree, 2);
    let prefill = placement(&plan, FusionRole::Prefill);
    assert_eq!(prefill.member_id, "cuda0");
    assert_eq!(prefill.shards, 2);

    let members = trio();
    for p in &plan.placements {
        if p.shards > 1 {
            let owner = members.iter().find(|m| m.id == p.member_id).unwrap();
            assert!(owner.can_tensor_parallel, "shards on a non-TP member");
        }
    }

    let offload = placement(&plan, FusionRole::Offload);
    assert_eq!(offload.member_id, "cpu0");
    assert_eq!(offload.offload_mem_bytes, 8 * GIB);
}

#[test]
fn policy_change_choses_a_different_member() {
    let mut members = trio();
    if let Some(dgpu) = members.iter_mut().find(|m| m.id == "cuda0") {
        dgpu.throttled = true;
        dgpu.thermal_c = 95.0;
    }

    let balanced = plan(&members, FusionPolicy::Balanced, 128, 2 * GIB).unwrap();
    let thermal = plan(&members, FusionPolicy::Thermal, 128, 2 * GIB).unwrap();

    assert_eq!(placement(&balanced, FusionRole::Prefill).member_id, "cuda0");
    assert_eq!(placement(&thermal, FusionRole::Prefill).member_id, "igpu0");

    let dgpu = members.iter().find(|m| m.id == "cuda0").unwrap();
    assert!(
        dgpu.score(FusionRole::Prefill, &FusionPolicy::Throughput)
            > dgpu.score(FusionRole::Prefill, &FusionPolicy::Power)
    );
}

#[test]
fn invalid_inputs_are_rejected() {
    assert!(plan(&[], FusionPolicy::Balanced, 8, 0).is_err());
    assert!(plan(&trio(), FusionPolicy::Balanced, 0, 2 * GIB).is_err());
    assert!(FusionSession::new(vec![], FusionPolicy::Balanced, 8, 0).is_err());
}

#[test]
fn session_place_and_migration_stats() {
    let mut session = FusionSession::new(trio(), FusionPolicy::Balanced, 128, 2 * GIB).unwrap();

    assert_eq!(session.place(FusionRole::Prefill).as_deref(), Some("cuda0"));
    assert_eq!(session.place(FusionRole::Decode).as_deref(), Some("igpu0"));
    assert_eq!(session.place(FusionRole::Offload).as_deref(), Some("cpu0"));

    let stats = session.stats();
    assert_eq!(stats.members, 3);
    assert_eq!(stats.placements, 3);
    assert_eq!(stats.migrations, 0);
    assert_eq!(stats.virtual_device_id, FUSED_DEVICE_ID);

    session.note_migration("cuda0", "igpu0");
    assert_eq!(session.stats().migrations, 1);
    assert_eq!(session.stats().placements, 3);
    assert_eq!(session.members().len(), 3);
    assert_eq!(FusionSession::virtual_device_id(), FUSED_DEVICE_ID);
}

#[test]
fn describe_mentions_virtual_device_id() {
    let plan = plan(&trio(), FusionPolicy::Balanced, 64, GIB).unwrap();
    let description = plan.describe();
    assert!(description.contains(FUSED_DEVICE_ID));
    assert!(description.contains("tensor_parallel_degree"));
    assert!(description.contains("placements"));
}

#[test]
fn from_device_maps_mesh_specs() {
    let igpu = DeviceSpec::integrated("igpu0", 4.0, 80_000.0, 1.5);
    let m = FusionMember::from_device(&igpu);
    assert_eq!(m.arch, Arch::IntegratedGpu);
    assert!(m.shared_memory);
    assert!((m.mem_bw_gbps - 80.0).abs() < 1e-9);
    assert_eq!(m.free_memory_bytes, 8 * GIB);
    assert!(m.can_tensor_parallel);

    let dgpu = DeviceSpec::with_network(
        "cuda0",
        Arch::CudaGpu,
        120.0,
        8192,
        900_000.0,
        8.0,
        0,
        None,
        0,
    );
    let m = FusionMember::from_device(&dgpu);
    assert_eq!(m.free_memory_bytes, 8192 * 1024 * 1024);
    assert!(!m.shared_memory);
    assert!(m.can_tensor_parallel);
    assert!(!m.throttled);
}

#[test]
fn fused_from_mesh_builds_a_session() {
    let cpu = DeviceSpec {
        id: "cpu0".into(),
        arch: Arch::X86_64,
        tflops: 2.0,
        vram_mb: 65_536,
        mem_bw_mbps: 40_000.0,
        latency_us: 4.0,
        numa_node: 0,
        pcie_addr: None,
        network_group: 0,
        load_factor: 0.0,
        supports_same_network_comm: true,
    };
    let mesh = DeviceMesh::new(vec![
        cpu,
        DeviceSpec::integrated("igpu0", 4.0, 80_000.0, 1.5),
        DeviceSpec::with_network(
            "cuda0",
            Arch::CudaGpu,
            120.0,
            24_576,
            900_000.0,
            8.0,
            0,
            None,
            0,
        ),
    ]);

    let session = fused_from_mesh(&mesh, FusionPolicy::Balanced, 64, 512 * 1024 * 1024).unwrap();
    assert_eq!(session.stats().members, 3);
    assert_eq!(session.plan.placements.len(), 6);
    assert_eq!(
        placement(&session.plan, FusionRole::Prefill).member_id,
        "cuda0"
    );
}

// ---------------------------------------------------------------------------
// Link-aware weight router
// ---------------------------------------------------------------------------

fn link(kind: LinkKind, name: &str, gbps: f64, latency_us: f64) -> LinkEndpoint {
    LinkEndpoint {
        profile: LinkProfile {
            kind,
            name: name.to_string(),
            bandwidth_gbps: gbps,
            latency_us,
            mtu: 4096,
            reliable: true,
            ip_based: matches!(
                kind,
                LinkKind::Ethernet | LinkKind::Infiniband | LinkKind::Rdma
            ),
        },
        addr: format!("{name}:0"),
    }
}

fn weight(name: &str, gib_bytes: u64, flops: f64, reusable: bool) -> WeightRequest {
    WeightRequest {
        tensor_name: name.to_string(),
        bytes: gib_bytes * GIB,
        compute_flops: flops,
        quant_bits: 16,
        reusable,
    }
}

#[test]
fn route_compute_local_uses_fastest_member() {
    let route = route_weight(
        &weight("w0", 2, 1e12, false),
        &trio(),
        &[],
        FusionPolicy::Balanced,
    )
    .unwrap();

    assert_eq!(route.tensor, "w0");
    assert_eq!(route.action, RouteAction::ComputeLocal);
    assert_eq!(route.target_member_id, "cuda0");
    assert_eq!(route.link_kind, None);
    assert!(route.estimated_ms > 0.0);
    assert!(route.reason.contains("compute local"));
}

#[test]
fn fast_link_changes_the_target() {
    // Two identical members; only the per-index link speed differs.
    let members = vec![
        member("a", Arch::CudaGpu, 10.0, 100.0, 16, 2.0, false, false),
        member("b", Arch::CudaGpu, 10.0, 100.0, 16, 2.0, false, false),
    ];
    let req = weight("w0", 8, 1e12, false);
    let slow = link(LinkKind::Pcie, "slow", 1.0, 10.0);
    let fast = link(LinkKind::Nvlink, "fast", 1000.0, 1.0);

    let route = route_weight(
        &req,
        &members,
        &[slow.clone(), fast.clone()],
        FusionPolicy::Balanced,
    )
    .unwrap();
    assert_eq!(route.action, RouteAction::ComputeLocal);
    assert_eq!(route.target_member_id, "b");
    assert_eq!(route.link_kind, Some(LinkKind::Nvlink));

    let route = route_weight(&req, &members, &[fast, slow], FusionPolicy::Balanced).unwrap();
    assert_eq!(route.target_member_id, "a");
    assert_eq!(route.link_kind, Some(LinkKind::Nvlink));
}

#[test]
fn route_fetch_remote_splits_storage_and_compute() {
    let members = vec![
        member("ram0", Arch::X86_64, 0.0, 40.0, 64, 4.0, true, false),
        member("gpu0", Arch::CudaGpu, 120.0, 900.0, 1, 8.0, false, false),
    ];
    let route = route_weight(
        &weight("w0", 2, 1e12, false),
        &members,
        &[],
        FusionPolicy::Balanced,
    )
    .unwrap();

    assert_eq!(route.action, RouteAction::FetchRemote);
    assert_eq!(route.target_member_id, "gpu0");
    assert!(route.reason.contains("ram0"));
}

#[test]
fn route_shard_across_tensor_parallel_members() {
    let members = vec![
        member(
            "igpu-a",
            Arch::IntegratedGpu,
            50.0,
            100.0,
            8,
            1.5,
            true,
            true,
        ),
        member(
            "igpu-b",
            Arch::IntegratedGpu,
            50.0,
            100.0,
            8,
            1.5,
            true,
            true,
        ),
    ];
    let route = route_weight(
        &weight("w0", 12, 1e12, false),
        &members,
        &[],
        FusionPolicy::Balanced,
    )
    .unwrap();

    assert_eq!(route.action, RouteAction::ShardAcross);
    assert_eq!(route.target_member_id, "igpu-a"); // deterministic id tie-break
    assert!(route.reason.contains("tensor-parallel"));
}

#[test]
fn route_replicate_for_reusable_weight_on_cheap_link() {
    let members = vec![
        member("cpu0", Arch::X86_64, 2.0, 40.0, 8, 4.0, true, false),
        member("cpu1", Arch::X86_64, 2.0, 40.0, 8, 4.0, true, false),
    ];
    let links = vec![link(LinkKind::Nvlink, "nv0", 200.0, 1.0)];
    let route = route_weight(
        &weight("w0", 10, 1e12, true),
        &members,
        &links,
        FusionPolicy::Balanced,
    )
    .unwrap();

    assert_eq!(route.action, RouteAction::Replicate);
    assert!(route.reason.contains("reusable"));
    assert_eq!(route.link_kind, Some(LinkKind::Nvlink));
}

#[test]
fn route_stage_in_ram_without_cheap_link() {
    let members = vec![
        member("cpu0", Arch::X86_64, 2.0, 40.0, 8, 4.0, true, false),
        member("cpu1", Arch::X86_64, 2.0, 40.0, 8, 4.0, true, false),
    ];
    let links = vec![link(LinkKind::Ethernet, "eth0", 10.0, 50.0)];
    let route = route_weight(
        &weight("w0", 10, 1e12, true),
        &members,
        &links,
        FusionPolicy::Balanced,
    )
    .unwrap();

    assert_eq!(route.action, RouteAction::StageInRam);
    assert!(route.reason.contains("host RAM"));
}

#[test]
fn route_offload_to_disk_when_no_ram_fits() {
    let members = vec![
        member("cpu0", Arch::X86_64, 2.0, 40.0, 8, 4.0, true, false),
        member("cpu1", Arch::X86_64, 2.0, 40.0, 8, 4.0, true, false),
    ];
    let route = route_weight(
        &weight("w0", 100, 1e12, false),
        &members,
        &[],
        FusionPolicy::Balanced,
    )
    .unwrap();

    assert_eq!(route.action, RouteAction::OffloadToDisk);
    assert!(route.estimated_ms > 0.0);
    assert!(route.reason.contains("offload to disk"));
}

#[test]
fn route_all_is_deterministic() {
    let members = trio();
    let links = vec![
        link(LinkKind::Pcie, "pcie0", 32.0, 5.0),
        link(LinkKind::Pcie, "pcie1", 16.0, 6.0),
        link(LinkKind::Ethernet, "eth0", 25.0, 20.0),
    ];
    let reqs = vec![
        weight("a", 2, 1e12, false),
        weight("b", 40, 1e12, false),
        weight("c", 10, 5e12, true),
    ];

    let first = route_all(&reqs, &members, &links, FusionPolicy::Balanced).unwrap();
    let second = route_all(&reqs, &members, &links, FusionPolicy::Balanced).unwrap();
    assert_eq!(first, second);
    assert_eq!(
        first.iter().map(|r| r.tensor.as_str()).collect::<Vec<_>>(),
        vec!["a", "b", "c"]
    );
}

#[test]
fn session_routing_and_transfer_stats() {
    let mut session = FusionSession::new(trio(), FusionPolicy::Balanced, 128, 2 * GIB).unwrap();
    let reqs = vec![
        weight("small", 2, 1e12, false),
        weight("huge", 100, 1e12, false),
    ];

    {
        let routes = session.route_weights(&reqs, &[]).unwrap();
        assert_eq!(routes.len(), 2);
        assert_eq!(routes[0].action, RouteAction::ComputeLocal);
        assert_eq!(routes[1].action, RouteAction::OffloadToDisk);
    }

    session.note_transfer(reqs[0].bytes);
    session.note_transfer(reqs[1].bytes);
    let stats = session.router_stats();
    assert_eq!(stats.routes, 2);
    assert_eq!(stats.transfers, 102 * GIB);
    assert!(session.plan.describe().contains("weight_routes: 2"));
}
