//! Runtime CPU feature detection with a complete x86 ISA ladder.
//!
//! Unlike the coarse `CpuFeature` enum, this exposes each instruction family
//! so kernels can select the widest available implementation: SSE2 baseline,
//! SSE3/SSSE3/SSE4.1/SSE4.2, AVX, AVX2, FMA3, BMI1, BMI2, and AVX-512.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    Sse2,
    Sse3,
    Ssse3,
    Sse41,
    Sse42,
    Avx,
    Avx2,
    AvxFma3,
    Avx2Fma3,
    Bmi1,
    Bmi2,
    Avx512F,
    Avx512Vnni,
}

impl Isa {
    /// Highest general-purpose SIMD level (excludes BMI/AVX-512 addons).
    pub fn simd_level(self) -> u8 {
        match self {
            Isa::Scalar => 0,
            Isa::Sse2 => 1,
            Isa::Sse3 => 2,
            Isa::Ssse3 => 3,
            Isa::Sse41 => 4,
            Isa::Sse42 => 5,
            Isa::Avx => 6,
            Isa::Avx2 => 7,
            Isa::AvxFma3 | Isa::Bmi1 | Isa::Bmi2 => 8,
            Isa::Avx2Fma3 => 9,
            Isa::Avx512F => 10,
            Isa::Avx512Vnni => 11,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Isa::Scalar => "scalar",
            Isa::Sse2 => "sse2",
            Isa::Sse3 => "sse3",
            Isa::Ssse3 => "ssse3",
            Isa::Sse41 => "sse4.1",
            Isa::Sse42 => "sse4.2",
            Isa::Avx => "avx",
            Isa::Avx2 => "avx2",
            Isa::AvxFma3 => "avx+fma3",
            Isa::Avx2Fma3 => "avx2+fma3",
            Isa::Bmi1 => "bmi1",
            Isa::Bmi2 => "bmi2",
            Isa::Avx512F => "avx512f",
            Isa::Avx512Vnni => "avx512vnni",
        }
    }
}

/// Snapshot of every detected ISA feature.
#[derive(Debug, Clone, Copy)]
pub struct Features {
    pub sse2: bool,
    pub sse3: bool,
    pub ssse3: bool,
    pub sse41: bool,
    pub sse42: bool,
    pub avx: bool,
    pub avx2: bool,
    pub fma3: bool,
    pub bmi1: bool,
    pub bmi2: bool,
    pub avx512f: bool,
    pub avx512vnni: bool,
}

impl Features {
    #[cfg(target_arch = "x86_64")]
    pub fn detect() -> Self {
        Self {
            sse2: is_x86_feature_detected!("sse2"),
            sse3: is_x86_feature_detected!("sse3"),
            ssse3: is_x86_feature_detected!("ssse3"),
            sse41: is_x86_feature_detected!("sse4.1"),
            sse42: is_x86_feature_detected!("sse4.2"),
            avx: is_x86_feature_detected!("avx"),
            avx2: is_x86_feature_detected!("avx2"),
            fma3: is_x86_feature_detected!("fma"),
            bmi1: is_x86_feature_detected!("bmi1"),
            bmi2: is_x86_feature_detected!("bmi2"),
            avx512f: is_x86_feature_detected!("avx512f"),
            avx512vnni: is_x86_feature_detected!("avx512vnni"),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    pub fn detect() -> Self {
        Self {
            sse2: false,
            sse3: false,
            ssse3: false,
            sse41: false,
            sse42: false,
            avx: false,
            avx2: false,
            fma3: false,
            bmi1: false,
            bmi2: false,
            avx512f: false,
            avx512vnni: false,
        }
    }

    /// Best SIMD level available for floating-point dot products.
    pub fn best_dot_isa(&self) -> Isa {
        if self.avx2 && self.fma3 {
            Isa::Avx2Fma3
        } else if self.avx && self.fma3 {
            Isa::AvxFma3
        } else if self.avx2 {
            Isa::Avx2
        } else if self.avx {
            Isa::Avx
        } else if self.sse42 {
            Isa::Sse42
        } else if self.sse41 {
            Isa::Sse41
        } else if self.ssse3 {
            Isa::Ssse3
        } else if self.sse3 {
            Isa::Sse3
        } else if self.sse2 {
            Isa::Sse2
        } else {
            Isa::Scalar
        }
    }
    pub fn has_bmi1(&self) -> bool {
        self.bmi1
    }
    pub fn has_bmi2(&self) -> bool {
        self.bmi2
    }
}

static FEATURES: std::sync::OnceLock<Features> = std::sync::OnceLock::new();
pub fn features() -> &'static Features {
    FEATURES.get_or_init(Features::detect)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ladder_is_monotonic() {
        assert!(Isa::Scalar.simd_level() < Isa::Sse2.simd_level());
        assert!(Isa::Sse2.simd_level() < Isa::Avx.simd_level());
        assert!(Isa::Avx.simd_level() < Isa::Avx2Fma3.simd_level());
        assert!(Isa::Avx2Fma3.simd_level() <= Isa::Avx512F.simd_level());
    }
    #[test]
    fn detect_is_stable() {
        let a = features().best_dot_isa();
        let b = Features::detect().best_dot_isa();
        assert_eq!(a, b);
    }
}
