//! Transformer graph: RMSNorm, RoPE, attention, SwiGLU FFN.

pub mod attention;
pub mod attention_mla;
pub mod super6_fused;
pub mod quant_matvec;

pub use attention::{apply_rope, matvec};

#[derive(Debug, Clone)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

impl Tensor {
    pub fn zeros(shape: &[usize]) -> Self {
        let len = shape.iter().product();
        Self {
            data: vec![0.0; len],
            shape: shape.to_vec(),
        }
    }

    pub fn from_vec(data: Vec<f32>, shape: Vec<usize>) -> Self {
        Self { data, shape }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

pub fn rms_norm(input: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = input.to_vec();
    novium_virt_kernels::rmsnorm_inplace(&mut out, weight, eps);
    out
}

pub fn rope(x: &mut [f32], head_dim: usize, pos: usize, theta: f32) {
    apply_rope(x, head_dim, pos, theta);
}

pub fn silu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v / (1.0 + (-v).exp())).collect()
}

pub fn swiglu(gate: &[f32], up: &[f32], down: &[f32], intermediate_size: usize) -> Vec<f32> {
    let hidden: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    let n = down.len() / intermediate_size;
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let row = &down[i * intermediate_size..(i + 1) * intermediate_size];
        let mut acc = 0.0f32;
        for (j, &h) in hidden.iter().enumerate() {
            acc += h * row[j];
        }
        out[i] = acc;
    }
    out
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let sum: f32 = x.iter().map(|&v| (v - max).exp()).sum();
    for v in x.iter_mut() {
        *v = (*v - max).exp() / sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rms_norm() {
        let input = vec![1.0, 2.0, 3.0, 4.0];
        let weight = vec![1.0, 1.0, 1.0, 1.0];
        let out = rms_norm(&input, &weight, 1e-5);
        assert_eq!(out.len(), 4);
        let sum_sq: f32 = out.iter().map(|&x| x * x).sum();
        assert!((sum_sq / 4.0 - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_silu() {
        let x = vec![0.0, 1.0, -1.0];
        let out = silu(&x);
        assert!(out[0].abs() < 1e-6);
        assert!(out[1] > 0.7);
        assert!(out[2] < 0.0);
    }

    #[test]
    fn test_softmax() {
        let mut x = vec![1.0, 2.0, 3.0];
        softmax(&mut x);
        let sum: f32 = x.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_rope() {
        let mut x = vec![1.0, 0.0, 1.0, 0.0];
        rope(&mut x, 4, 1, 10000.0);
        assert_eq!(x.len(), 4);
    }
}
