"""Novium Virtualization Engine — Python API (no-rewrite contract).

Developer submits a plain workload; the engine slices it.
Backed by the compiled Rust runtime in production; this module mirrors
the scheduling policy so Python users get identical placement.
"""
from __future__ import annotations
from dataclasses import dataclass, field

@dataclass
class Device:
    id: str; arch: str; tflops: float; mem_bw_mbps: float; latency_us: float

@dataclass
class Phase:
    name: str; flops: float; bytes: int; affinity: str = "any"

@dataclass
class NveWorkload:
    name: str; phases: list[Phase] = field(default_factory=list)

DEMO_MESH = [
    Device("x86-gpu0", "CudaGpu", 120.0, 900_000.0, 8.0),
    Device("x86-cpu0", "X86_64", 3.0, 200_000.0, 2.0),
    Device("edge-npu0", "EdgeNpu", 15.0, 150_000.0, 0.8),
    Device("riscv-asic0", "CustomAsic", 80.0, 600_000.0, 5.0),
]

def cost_ms(d: Device, flops: float, nbytes: int) -> float:
    compute = flops / (d.tflops * 1e12) * 1e3
    mem = nbytes / (d.mem_bw_mbps * 1e6) * 1e3
    return max(compute, mem) + d.latency_us / 1e3

def score(d: Device, flops: float, nbytes: int, affinity: str) -> float:
    compute = flops / (d.tflops * 1e12) * 1e3
    mem = nbytes / (d.mem_bw_mbps * 1e6) * 1e3
    lat = d.latency_us / 1e3
    if affinity == "min_latency":  # decode: latency dominates -> edge NPU
        return (lat * 5000.0 + mem * 0.5 + compute * 0.2) * (0.6 if d.arch == "EdgeNpu" else 1.0)
    if affinity == "max_flops":    # prefill: roofline, favour GPU/ASIC
        c = max(compute, mem) + lat
        return c * (0.6 if d.arch in ("CudaGpu", "RocmGpu", "CustomAsic") else 1.0)
    return max(compute, mem) + lat

import os

# Emulator-backed virtual accelerator (Rust runtime default off).
# Mirror of Runtime::set_virtual_accelerator / NVE_VIRTUAL_ACCELERATOR.
EMU_DEVICE = Device("novium-emu0", "CustomAsic", 25.6, 200_000.0, 0.5)

def virtual_accelerator_enabled(flag: bool | None = None) -> bool:
    if flag is not None:
        return flag
    return os.environ.get("NVE_VIRTUAL_ACCELERATOR", "").lower() in ("1", "true", "on", "yes")

def plan(wl: NveWorkload, mesh=None, virtual_accelerator: bool | None = None):
    mesh = list(mesh) if mesh else list(DEMO_MESH)
    if virtual_accelerator_enabled(virtual_accelerator) and EMU_DEVICE not in mesh:
        mesh.append(EMU_DEVICE)
    out = []
    for p in wl.phases:
        if virtual_accelerator_enabled(virtual_accelerator):
            best = EMU_DEVICE  # all emulation routes to the virtual accelerator
        else:
            best = min(mesh, key=lambda d: score(d, p.flops, p.bytes, p.affinity))
        out.append({"phase": p.name, "device": best.id,
                    "expect_ms": round(cost_ms(best, p.flops, p.bytes), 2),
                    "migrate_mib": p.bytes >> 20})
    return out
