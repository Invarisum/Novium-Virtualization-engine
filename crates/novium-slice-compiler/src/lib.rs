//! NVE slice compiler.
//!
//! Compiles a plain TOML workload declaration into a costed execution DAG
//! across a heterogeneous [`DeviceMesh`]. The planner uses the core roofline
//! cost model for placement, can split splittable phases into parallel shards,
//! respects per-phase deadlines and a system power budget, and emits migration
//! edges whenever consecutive phases land on different devices.
//!
//! ```
//! use novium_slice_compiler::{compile, autotune_hints, PlacementPolicy, WorkloadDecl};
//! use novium_virt_core::{Arch, DeviceMesh, DeviceSpec};
//!
//! let workload = WorkloadDecl::from_toml(
//!     "[workload.demo]\nphases = [\"encode\"]\n[encode]\nflops = 1e9\nbytes_mib = 8\naffinity = \"max_flops\"\n",
//! ).unwrap();
//! let mesh = DeviceMesh::new(vec![DeviceSpec::with_network(
//!     "gpu0", Arch::CudaGpu, 100.0, 8192, 500_000.0, 4.0, 0, None, 0,
//! )]);
//! let dag = compile(&workload, &mesh, &PlacementPolicy::default()).unwrap();
//! assert_eq!(dag.nodes.len(), 1);
//! assert_eq!(autotune_hints(&dag, &PlacementPolicy::default()).len(), 3);
//! ```

mod autotune;
mod ir;
mod planner;

pub use autotune::{autotune_hints, TuningHint};
pub use ir::{PhaseDecl, PlacementPolicy, WorkloadDecl};
pub use planner::{compile, SliceDag, SliceNode};

/// Convenience re-exports of the core types used by this crate's public API.
pub use novium_virt_core::{Affinity, Arch, DeviceMesh, DeviceSpec};

#[cfg(test)]
mod tests {
    use super::*;

    const EXAMPLE_TOML: &str = include_str!("../../../examples/llm_slice.toml");

    fn mesh() -> DeviceMesh {
        DeviceMesh::new(vec![
            DeviceSpec::with_network(
                "x86-gpu0",
                Arch::CudaGpu,
                120.0,
                24576,
                900_000.0,
                8.0,
                0,
                Some("0000:01:00.0".into()),
                0,
            ),
            DeviceSpec::with_network(
                "edge-npu0",
                Arch::EdgeNpu,
                15.0,
                8192,
                150_000.0,
                0.8,
                0,
                Some("0000:02:00.0".into()),
                0,
            ),
            DeviceSpec::with_network(
                "riscv-asic0",
                Arch::CustomAsic,
                80.0,
                16384,
                600_000.0,
                5.0,
                1,
                Some("0000:03:00.0".into()),
                1,
            ),
        ])
    }

    #[test]
    fn parses_example_toml() {
        let workload = WorkloadDecl::from_toml(EXAMPLE_TOML).unwrap();
        assert_eq!(workload.name, "llm-7b");
        assert_eq!(workload.phases.len(), 2);

        let prefill = &workload.phases[0];
        assert_eq!(prefill.name, "prefill");
        assert_eq!(prefill.flops, 2.5e12);
        assert_eq!(prefill.bytes, 512 * 1024 * 1024);
        assert_eq!(prefill.affinity, "max_flops");
        assert_eq!(prefill.deadline_ms, None);
        assert!(!prefill.splittable);
        assert_eq!(prefill.preferred_arch, "");

        let decode = &workload.phases[1];
        assert_eq!(decode.name, "decode");
        assert_eq!(decode.flops, 5.0e10);
        assert_eq!(decode.bytes, 64 * 1024 * 1024);
        assert_eq!(decode.affinity, "min_latency");
    }

    #[test]
    fn parses_optional_phase_keys() {
        let text = r#"
[workload.demo]
phases = ["embed"]

[phase.embed]
flops = 1e9
bytes = 8388608      # raw bytes instead of bytes_mib
affinity = "max-mem-bw"
deadline_ms = 12.5
splittable = true
preferred_arch = "CudaGpu" # GPUs only
"#;
        let workload = WorkloadDecl::from_toml(text).unwrap();
        assert_eq!(workload.name, "demo");
        let phase = &workload.phases[0];
        assert_eq!(phase.name, "embed");
        assert_eq!(phase.bytes, 8 * 1024 * 1024);
        assert_eq!(phase.deadline_ms, Some(12.5));
        assert!(phase.splittable);
        assert_eq!(phase.arch_filter(), Some(Arch::CudaGpu));
        assert_eq!(phase.affinity_enum(), Affinity::MaxMemBw);
    }

    #[test]
    fn compiles_phase_to_device_mapping_with_migration_edge() {
        let workload = WorkloadDecl::from_toml(EXAMPLE_TOML).unwrap();
        let dag = compile(&workload, &mesh(), &PlacementPolicy::default()).unwrap();

        assert_eq!(dag.nodes.len(), 2);
        assert_eq!(dag.nodes[0].phase, "prefill");
        assert_eq!(dag.nodes[0].device_id, "x86-gpu0");
        assert_eq!(dag.nodes[0].shard, 0);
        assert_eq!(dag.nodes[0].migrate_from, None);

        assert_eq!(dag.nodes[1].phase, "decode");
        assert_eq!(dag.nodes[1].device_id, "edge-npu0");
        assert_eq!(dag.nodes[1].shard, 0);
        assert_eq!(dag.nodes[1].migrate_from, Some(0));

        assert!(dag.edges.contains(&(0, 1)));
    }

    #[test]
    fn splits_splittable_phase_across_devices() {
        let workload = WorkloadDecl {
            name: "bulk".into(),
            phases: vec![PhaseDecl {
                name: "copy".into(),
                flops: 1e10,
                bytes: 4 * 1024 * 1024 * 1024,
                affinity: "any".into(),
                deadline_ms: None,
                splittable: true,
                preferred_arch: String::new(),
            }],
        };
        let policy = PlacementPolicy {
            max_shards: 3,
            ..PlacementPolicy::default()
        };
        let dag = compile(&workload, &mesh(), &policy).unwrap();

        // The slow edge NPU is deliberately left out: only the two fast
        // devices make the split profitable.
        assert_eq!(dag.nodes.len(), 2);
        assert_eq!(dag.nodes[0].phase, "copy");
        assert_eq!(dag.nodes[0].device_id, "x86-gpu0");
        assert_eq!(dag.nodes[1].device_id, "riscv-asic0");
        assert_eq!(dag.nodes[0].shard, 0);
        assert_eq!(dag.nodes[1].shard, 1);
        assert!(dag.nodes.iter().all(|n| n.device_id != "edge-npu0"));
        assert!(
            dag.total_ms() < 4.78,
            "split should beat the unsharded cost"
        );
    }

    #[test]
    fn deadline_override_picks_faster_device() {
        let make = |deadline| WorkloadDecl {
            name: "deadline".into(),
            phases: vec![PhaseDecl {
                name: "prefill".into(),
                flops: 2.5e12,
                bytes: 512 * 1024 * 1024,
                affinity: "min_latency".into(),
                deadline_ms: deadline,
                splittable: false,
                preferred_arch: String::new(),
            }],
        };

        // Min-latency affinity alone would choose the edge NPU (~170 ms) and
        // miss the 50 ms deadline, so the planner falls back to the GPU.
        let dag = compile(&make(Some(50.0)), &mesh(), &PlacementPolicy::default()).unwrap();
        assert_eq!(dag.nodes.len(), 1);
        assert_eq!(dag.nodes[0].device_id, "x86-gpu0");
        assert!(dag.nodes[0].expect_ms <= 50.0);

        let no_deadline = compile(&make(None), &mesh(), &PlacementPolicy::default()).unwrap();
        assert_eq!(no_deadline.nodes[0].device_id, "edge-npu0");
    }

    #[test]
    fn critical_path_sums_sequential_phases() {
        let workload = WorkloadDecl::from_toml(EXAMPLE_TOML).unwrap();
        let dag = compile(&workload, &mesh(), &PlacementPolicy::default()).unwrap();
        let expected = dag.nodes[0].expect_ms + dag.nodes[1].expect_ms;
        assert!((dag.total_ms() - expected).abs() < 1e-9);
    }

    #[test]
    fn autotune_reports_tensor_parallel_kv_and_chunk_hints() {
        let workload = WorkloadDecl::from_toml(EXAMPLE_TOML).unwrap();
        let dag = compile(&workload, &mesh(), &PlacementPolicy::default()).unwrap();
        let hints = autotune_hints(&dag, &PlacementPolicy::default());

        assert_eq!(hints.len(), 3);
        assert_eq!(hints[0].target, "tensor_parallel");
        assert_eq!(hints[0].value, "2");
        assert_eq!(hints[1].target, "kv_quantization");
        assert_eq!(hints[1].value, "fp8"); // decode phase is slow
        assert_eq!(hints[2].target, "chunk_size");
        assert_eq!(hints[2].value, "256"); // one migration edge
        assert!(hints.iter().all(|hint| !hint.reason.is_empty()));
    }
}
