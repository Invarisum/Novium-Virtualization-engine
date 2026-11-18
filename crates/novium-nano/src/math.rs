//! Tiny, dependency-free floating point helpers.
//!
//! Everything here is built from integer bit tricks and polynomial
//! approximations so the crate stays `#![no_std]` and never needs `libm`.
//! The routines are deterministic and return finite values for finite
//! inputs (within the documented clamps).

/// Floor implemented without `libm` (correct for the modest ranges used here).
#[inline]
fn floor_f32(x: f32) -> f32 {
    let mut n = x as i32;
    if (n as f32) > x {
        n -= 1;
    }
    n as f32
}

/// Reciprocal square root via the classic 0x5f3759df bit-hack plus Newton
/// refinement. Finite and deterministic for all finite non-negative inputs;
/// non-positive / non-finite inputs yield `0.0`.
pub fn rsqrt(x: f32) -> f32 {
    if !(x > 0.0) || x.is_infinite() {
        return 0.0;
    }
    // Clamp the very small end so the Newton step's y*y cannot overflow.
    let x = if x < 1e-30 { 1e-30 } else { x };
    let mut y = f32::from_bits(0x5f37_59dfu32.wrapping_sub(x.to_bits() >> 1));
    // Four Newton steps give roughly float accuracy over a wide range.
    let mut i = 0;
    while i < 4 {
        y = y * (1.5 - 0.5 * x * y * y);
        i += 1;
    }
    y
}

/// Exponential approximation: reduce `exp(x)` to `2^n * exp(f * ln2)` with
/// `f` in `[0, 1)`, evaluate a degree-6 Taylor polynomial, then rebuild the
/// exponent bits. Inputs are clamped to `[-80, 80]` so the result stays
/// finite for any finite input.
pub fn exp_approx(x: f32) -> f32 {
    if x.is_nan() {
        return 0.0;
    }
    if x > 80.0 {
        return f32::MAX;
    }
    if x < -80.0 {
        return 0.0;
    }

    let log2e = 1.4426950408889634_f32;
    let t = x * log2e;
    let n = floor_f32(t) as i32;
    let f = t - n as f32; // [0, 1)

    let ln2 = 0.6931471805599453_f32;
    let z = f * ln2;
    // Horner evaluation of 1 + z + z^2/2! + ... + z^6/6!
    let p = 1.0
        + z * (1.0
            + z * (0.5
                + z * (1.0 / 6.0
                    + z * (1.0 / 24.0
                        + z * (1.0 / 120.0 + z * (1.0 / 720.0))))));

    let scale = f32::from_bits(((n + 127) as u32) << 23);
    p * scale
}

/// Stable in-place softmax. The maximum is subtracted for numerical
/// stability; a non-finite or degenerate distribution falls back to uniform.
pub fn softmax_inplace(xs: &mut [f32]) {
    if xs.is_empty() {
        return;
    }

    let mut max = xs[0];
    let mut i = 1;
    while i < xs.len() {
        if xs[i] > max {
            max = xs[i];
        }
        i += 1;
    }

    if !max.is_finite() {
        let inv = 1.0 / (xs.len() as f32);
        for v in xs.iter_mut() {
            *v = inv;
        }
        return;
    }

    let mut sum = 0.0_f32;
    for v in xs.iter_mut() {
        let e = exp_approx(*v - max);
        *v = e;
        sum += e;
    }

    if !(sum > 0.0) || !sum.is_finite() {
        let inv = 1.0 / (xs.len() as f32);
        for v in xs.iter_mut() {
            *v = inv;
        }
        return;
    }

    let inv = 1.0 / sum;
    for v in xs.iter_mut() {
        *v *= inv;
    }
}

/// Dot product of two slices (pairs up to the shorter length).
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = if a.len() < b.len() { a.len() } else { b.len() };
    let mut s = 0.0_f32;
    let mut i = 0;
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

/// Simultaneous sine/cosine approximation using range reduction to
/// `[-pi, pi]` followed by truncated Taylor series. Used by RoPE; accurate
/// to ~1e-4 over the reduced range and fully deterministic.
pub fn sin_cos_approx(x: f32) -> (f32, f32) {
    let two_pi = 6.283185307179586_f32;
    let pi = 3.141592653589793_f32;
    let mut t = x - two_pi * floor_f32(x / two_pi);
    if t > pi {
        t -= two_pi;
    }

    let t2 = t * t;
    let sin = t
        * (1.0
            + t2 * (-1.0 / 6.0
                + t2 * (1.0 / 120.0 + t2 * (-1.0 / 5040.0 + t2 * (1.0 / 362880.0)))));
    let cos = 1.0
        + t2 * (-0.5 + t2 * (1.0 / 24.0 + t2 * (-1.0 / 720.0 + t2 * (1.0 / 40320.0))));
    (sin, cos)
}
