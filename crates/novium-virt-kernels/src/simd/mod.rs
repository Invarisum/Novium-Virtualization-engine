//! Native SIMD kernel layer with runtime ISA dispatch.
//!
//! Supports SSE2/SSE3/SSSE3/SSE4.1/SSE4.2, AVX, AVX2, FMA3, BMI1/BMI2, and
//! AVX-512 feature detection. Bitwise logic (AND/OR/NOT/XOR/NAND/NOR and
//! nibble extraction) plus dot products are dispatched at runtime to the
//! widest native implementation available on the host.

pub mod bitwise;
pub mod dequant;
pub mod dispatch;
pub mod features;

pub use bitwise::{
    apply as bitwise_apply, bextr, hi_nibbles, lo_nibbles, pdep, pext, tzcnt, BitOp,
};
pub use dispatch::{active_isa, dot_f16 as dot_f16_native, dot_f32 as dot_f32_native};
pub use features::{features as cpu_features, Isa};
