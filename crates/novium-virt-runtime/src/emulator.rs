//! Emulator-backed virtual accelerator bridge.
//!
//! When the virtual-accelerator toggle is on, the Novium Emulator is loaded
//! through its C ABI (`aism_*`) and registered in the device mesh as a virtual
//! accelerator (`novium-emu0`, `Arch::CustomAsic`). Every workload phase is then
//! dispatched to the emulator — real cycle counts, real DMA telemetry — instead
//! of the purely analytical model.
//!
//! Runtime toggle: `Runtime::set_virtual_accelerator(true|false)`, the
//! `NVE_VIRTUAL_ACCELERATOR` env var, or the `--virtual-accelerator` CLI flag.
//! Library override: `NVE_EMU_LIB=/path/to/libaism_emulator(.dll|.so)`.

use anyhow::{anyhow, Context, Result};
use libloading::Library;
use novium_virt_core::{Arch, DeviceSpec};
use std::ffi::c_void;
use std::sync::Mutex;

pub const EMU_DEVICE_ID: &str = "novium-emu0";

// Emulator capability model (4x4 systolic + 16-lane vector, ASIC profile).
const EMU_TFLOPS: f64 = 25.6;
const EMU_VRAM_MB: u64 = 64; // 64 MB virtual SRAM scratchpad
const EMU_MEM_BW_MBPS: f64 = 200_000.0;
const EMU_LATENCY_US: f64 = 0.5;

// AIASM opcodes (include/aiasm/isa.h).
const OP_HALT: u32 = 0x01;
const OP_MOVI: u32 = 0x0B;
const OP_LOAD_VR: u32 = 0x0C;
const OP_STORE_VR: u32 = 0x0D;
const OP_VEC_ADD: u32 = 0x10;
const OP_MATMUL_TILE: u32 = 0x11;
const OP_DMA_LOAD: u32 = 0x12;

const OPCODE_SHIFT: u32 = 26;
const RD_SHIFT: u32 = 21;
const RA_SHIFT: u32 = 16;
const RB_SHIFT: u32 = 11;
const RD_MASK: u32 = 0x1F;
const RA_MASK: u32 = 0x1F;
const RB_MASK: u32 = 0x1F;
const IMM_MASK: u32 = 0xFFFF;
const FUNC_MASK: u32 = 0x7FF;

fn itype(op: u32, rd: u32, ra: u32, imm: u32) -> u32 {
    (op << OPCODE_SHIFT)
        | ((rd & RD_MASK) << RD_SHIFT)
        | ((ra & RA_MASK) << RA_SHIFT)
        | (imm & IMM_MASK)
}

fn rtype(op: u32, rd: u32, ra: u32, rb: u32, func: u32) -> u32 {
    (op << OPCODE_SHIFT)
        | ((rd & RD_MASK) << RD_SHIFT)
        | ((ra & RA_MASK) << RA_SHIFT)
        | ((rb & RB_MASK) << RB_SHIFT)
        | (func & FUNC_MASK)
}

fn movi(rd: u32, imm: u32) -> u32 {
    itype(OP_MOVI, rd, 0, imm)
}

// Representative AIASM kernel for a compute-bound phase (prefill): pulls two
// tiles through DMA, vector-adds them, then runs a 4x4 systolic matmul tile.
// Scratchpad bases sit beyond the loaded .text image (offset 0); the DMA
// loads must not clobber the instruction stream.
const SCRATCH_A: u32 = 0x100;
const SCRATCH_B: u32 = 0x140;

fn prefill_program() -> Vec<u32> {
    vec![
        movi(5, SCRATCH_A), // r5 = scratchpad A base (DMA dest / load_vr base)
        movi(6, SCRATCH_B), // r6 = scratchpad B base
        movi(7, 0),         // r7 = main_ram source A
        rtype(OP_DMA_LOAD, 5, 7, 0, 64), // main_ram[0..64) -> scratchpad[r5 ..]
        movi(8, 64),        // r8 = main_ram source B
        rtype(OP_DMA_LOAD, 6, 8, 0, 64), // main_ram[64..128) -> scratchpad[r6 ..]
        itype(OP_LOAD_VR, 0, 5, 0), // v0 = scratchpad[r5 + 0]
        itype(OP_LOAD_VR, 1, 6, 0), // v1 = scratchpad[r6 + 0]
        rtype(OP_VEC_ADD, 2, 0, 1, 0), // v2 = v0 + v1
        rtype(OP_MATMUL_TILE, 3, 0, 1, 4), // v3 = v0 * v1, N = 4
        itype(OP_STORE_VR, 3, 5, 0), // scratchpad[r5 + 0] = v3
        OP_HALT << OPCODE_SHIFT,
    ]
}

// Latency-bound phase (decode): DMA in, one vector add, store, halt.
fn decode_program() -> Vec<u32> {
    vec![
        movi(5, SCRATCH_A),
        movi(6, SCRATCH_B),
        movi(7, 0),
        rtype(OP_DMA_LOAD, 5, 7, 0, 64),
        movi(8, 64),
        rtype(OP_DMA_LOAD, 6, 8, 0, 64),
        itype(OP_LOAD_VR, 0, 5, 0),
        itype(OP_LOAD_VR, 1, 6, 0),
        rtype(OP_VEC_ADD, 2, 0, 1, 0),
        itype(OP_STORE_VR, 2, 5, 0),
        OP_HALT << OPCODE_SHIFT,
    ]
}

type AismCreate = unsafe extern "C" fn(u32, u32) -> *mut c_void;
type AismDestroy = unsafe extern "C" fn(*mut c_void);
type AismReset = unsafe extern "C" fn(*mut c_void);
type AismLoadProgram = unsafe extern "C" fn(*mut c_void, *const u32, u32) -> i32;
type AismSetAsicTarget = unsafe extern "C" fn(*mut c_void);
type AismSetInstructionBudget = unsafe extern "C" fn(*mut c_void, u64);
type AismSetVerbose = unsafe extern "C" fn(*mut c_void, i32);
type AismRunFast = unsafe extern "C" fn(*mut c_void);
type AismCycleCount = unsafe extern "C" fn(*mut c_void) -> u64;
type AismInstructionCount = unsafe extern "C" fn(*mut c_void) -> u64;
type AismDmaBytes = unsafe extern "C" fn(*mut c_void) -> u64;
type AismHalted = unsafe extern "C" fn(*mut c_void) -> i32;

struct EmuSymbols {
    create: AismCreate,
    destroy: AismDestroy,
    reset: AismReset,
    /// Optional: cheap state reset exported by emulator v1.1+ (aism_reset_light).
    /// Falls back to the 128 MB aism_reset when absent.
    reset_light: Option<AismReset>,
    load_program: AismLoadProgram,
    set_asic_target: AismSetAsicTarget,
    set_instruction_budget: AismSetInstructionBudget,
    set_verbose: AismSetVerbose,
    run_fast: AismRunFast,
    cycle_count: AismCycleCount,
    instruction_count: AismInstructionCount,
    dma_bytes: AismDmaBytes,
    halted: AismHalted,
}

/// Result of dispatching one workload phase through the emulator.
#[derive(Debug, Clone, Copy)]
pub struct EmuDispatch {
    pub cycles: u64,
    pub instructions: u64,
    pub dma_bytes: u64,
    pub halted: bool,
}

/// Loaded Novium Emulator instance acting as the mesh's virtual accelerator.
pub struct VirtualAccelerator {
    #[allow(dead_code)]
    lib: Library, // kept alive: symbols borrow from it
    syms: EmuSymbols,
    emu: Mutex<*mut c_void>,
}

unsafe impl Send for VirtualAccelerator {}
unsafe impl Sync for VirtualAccelerator {}

impl VirtualAccelerator {
    /// Load `libaism_emulator` (`NVE_EMU_LIB`, then platform defaults) and open
    /// a default emulator instance. Fails with a descriptive error if missing.
    pub fn load() -> Result<Self> {
        let path = std::env::var("NVE_EMU_LIB").ok().filter(|s| !s.is_empty());
        let candidates: Vec<String> = match &path {
            Some(p) => vec![p.clone()],
            None => {
                if cfg!(windows) {
                    vec!["libaism_emulator.dll".into(), "aism_emulator.dll".into()]
                } else if cfg!(target_os = "macos") {
                    vec!["libaism_emulator.dylib".into()]
                } else {
                    vec!["libaism_emulator.so".into()]
                }
            }
        };

        let mut last_err: Option<anyhow::Error> = None;
        for candidate in &candidates {
            match unsafe { Library::new(candidate) } {
                Ok(lib) => return Self::from_library(lib),
                Err(e) => last_err = Some(anyhow!("{candidate}: {e}")),
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow!("no emulator library candidates")))
            .context("failed to load Novium Emulator (set NVE_EMU_LIB=/path/to/libaism_emulator)")
    }

    fn from_library(lib: Library) -> Result<Self> {
        macro_rules! sym {
            ($name:literal, $ty:ty) => {
                unsafe {
                    *lib.get::<$ty>($name)
                        .with_context(|| format!("missing symbol {}", stringify!($name)))?
                }
            };
        }
        let syms = EmuSymbols {
            create: sym!(b"aism_create\0", AismCreate),
            destroy: sym!(b"aism_destroy\0", AismDestroy),
            reset: sym!(b"aism_reset\0", AismReset),
            // bindgen-free optional symbol: older emulators lack it.
            reset_light: unsafe { lib.get::<AismReset>(b"aism_reset_light\0").ok().map(|s| *s) },
            load_program: sym!(b"aism_load_program\0", AismLoadProgram),
            set_asic_target: sym!(b"aism_set_target_asic\0", AismSetAsicTarget),
            set_instruction_budget: sym!(
                b"aism_set_instruction_budget\0",
                AismSetInstructionBudget
            ),
            set_verbose: sym!(b"aism_set_verbose\0", AismSetVerbose),
            run_fast: sym!(b"aism_run_fast\0", AismRunFast),
            cycle_count: sym!(b"aism_cycle_count\0", AismCycleCount),
            instruction_count: sym!(b"aism_instruction_count\0", AismInstructionCount),
            dma_bytes: sym!(b"aism_dma_bytes\0", AismDmaBytes),
            halted: sym!(b"aism_halted\0", AismHalted),
        };
        // 64 KB scratchpad / main RAM is enough for the phase kernels and
        // keeps creation ~20 ms cheaper than the 64 MB defaults; the emulator
        // handles any instance size, this only affects capacity.
        let handle = unsafe { (syms.create)(64 * 1024, 64 * 1024) };
        if handle.is_null() {
            anyhow::bail!("aism_create returned null");
        }
        Ok(Self {
            lib,
            syms,
            emu: Mutex::new(handle),
        })
    }

    /// The virtual accelerator device to register in the mesh when the toggle is on.
    pub fn device_spec() -> DeviceSpec {
        DeviceSpec::with_network(
            EMU_DEVICE_ID,
            Arch::CustomAsic,
            EMU_TFLOPS,
            EMU_VRAM_MB,
            EMU_MEM_BW_MBPS,
            EMU_LATENCY_US,
            0,
            Some("virtual:novium-emulator".into()),
            0,
        )
    }

    /// Dispatch one workload phase through the emulator. The phase name picks
    /// the representative kernel (prefill -> matmul-tile, anything else ->
    /// latency-optimized vector pipeline). Instruction budget caps runaway.
    pub fn dispatch_phase(&self, phase: &str) -> Result<EmuDispatch> {
        let program = match phase {
            "prefill" => prefill_program(),
            _ => decode_program(), // decode / embed / custom: latency path
        };
        let emu = self
            .emu
            .lock()
            .map_err(|_| anyhow!("emulator mutex poisoned"))?;
        let handle = *emu;
        unsafe {
            match self.syms.reset_light {
                Some(reset_light) => reset_light(handle), // no 128 MB scratchpad/main_ram memsets
                None => (self.syms.reset)(handle),
            }
            (self.syms.set_asic_target)(handle);
            (self.syms.set_verbose)(handle, 0);
            (self.syms.set_instruction_budget)(handle, 1_000_000);
            let rc = (self.syms.load_program)(handle, program.as_ptr(), program.len() as u32);
            if rc != 0 {
                anyhow::bail!("aism_load_program failed ({rc})");
            }
            (self.syms.run_fast)(handle);
            Ok(EmuDispatch {
                cycles: (self.syms.cycle_count)(handle),
                instructions: (self.syms.instruction_count)(handle),
                dma_bytes: (self.syms.dma_bytes)(handle),
                halted: (self.syms.halted)(handle) != 0,
            })
        }
    }
}

impl Drop for VirtualAccelerator {
    fn drop(&mut self) {
        if let Ok(emu) = self.emu.lock() {
            if !emu.is_null() {
                unsafe { (self.syms.destroy)(*emu) };
            }
        }
    }
}
