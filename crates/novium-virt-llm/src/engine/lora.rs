//! Multi-LoRA: named adapters applied as low-rank weight deltas.

use std::collections::HashMap;

type Result<T> = std::result::Result<T, String>;

/// A single LoRA adapter. `a`/`b` keys are base weight names, e.g.
/// `blk.0.attn_q.weight`. `a` holds [rank, in_dim] and `b` holds
/// [out_dim, rank], both row-major f32.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    pub name: String,
    pub rank: usize,
    pub alpha: f32,
    pub target: Vec<String>,
    pub a: HashMap<String, Vec<f32>>,
    pub b: HashMap<String, Vec<f32>>,
}

impl LoraAdapter {
    /// Compute the low-rank delta `B @ A` for `name` as row-major f32
    /// [out_dim, in_dim], scaled by `alpha / rank`. Returns `None` when the
    /// target is not covered, matrices are absent, or dimensions disagree.
    pub fn delta(&self, name: &str, in_dim: usize, out_dim: usize) -> Option<Vec<f32>> {
        if self.rank == 0 {
            return None;
        }
        if !self.target.is_empty() && !self.target.iter().any(|t| t == name) {
            return None;
        }
        let a = self.a.get(name)?;
        let b = self.b.get(name)?;
        let need_a = self.rank.checked_mul(in_dim)?;
        let need_b = out_dim.checked_mul(self.rank)?;
        let total = out_dim.checked_mul(in_dim)?;
        if a.len() != need_a || b.len() != need_b {
            return None;
        }
        let scale = self.alpha / self.rank as f32;
        if !scale.is_finite() {
            return None;
        }

        let mut out = vec![0.0f32; total];
        for o in 0..out_dim {
            let b_row = &b[o * self.rank..(o + 1) * self.rank];
            let o_row = &mut out[o * in_dim..(o + 1) * in_dim];
            for (r, &bv) in b_row.iter().enumerate() {
                if bv == 0.0 {
                    continue;
                }
                let a_row = &a[r * in_dim..(r + 1) * in_dim];
                for i in 0..in_dim {
                    o_row[i] += bv * a_row[i];
                }
            }
        }
        for v in &mut out {
            *v *= scale;
        }
        Some(out)
    }
}

/// Registry of loaded adapters with a single active adapter selected per request.
#[derive(Debug, Clone, Default)]
pub struct LoraRegistry {
    adapters: HashMap<String, LoraAdapter>,
    active: Option<String>,
}

impl LoraRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, adapter: LoraAdapter) -> Result<()> {
        if adapter.name.is_empty() {
            return Err("lora: adapter name must not be empty".to_string());
        }
        if adapter.rank == 0 {
            return Err(format!("lora: adapter '{}' has rank 0", adapter.name));
        }
        if self.adapters.contains_key(&adapter.name) {
            return Err(format!(
                "lora: adapter '{}' already registered",
                adapter.name
            ));
        }
        self.adapters.insert(adapter.name.clone(), adapter);
        Ok(())
    }

    pub fn set_active(&mut self, name: Option<&str>) -> Result<()> {
        match name {
            Some(n) => {
                if !self.adapters.contains_key(n) {
                    return Err(format!("lora: unknown adapter '{}'", n));
                }
                self.active = Some(n.to_string());
            }
            None => self.active = None,
        }
        Ok(())
    }

    pub fn active_name(&self) -> Option<&str> {
        self.active.as_deref()
    }

    pub fn active_delta(&self, name: &str, in_dim: usize, out_dim: usize) -> Option<Vec<f32>> {
        let active = self.active.as_ref()?;
        self.adapters.get(active)?.delta(name, in_dim, out_dim)
    }

    pub fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.adapters.keys().cloned().collect();
        names.sort();
        names
    }
}

/// Elementwise `base + delta`. When lengths differ, only the overlapping
/// prefix is added and the remaining `base` values are preserved.
pub fn apply_delta(base: &[f32], delta: &[f32]) -> Vec<f32> {
    let mut out = base.to_vec();
    let n = out.len().min(delta.len());
    for i in 0..n {
        out[i] += delta[i];
    }
    out
}

/// Load LoRA tensors by GGUF-style name. For each target weight `T`, the
/// convention is `lora.<name>.<T>.lora_a` (A, [rank, in_dim]) and
/// `lora.<name>.<T>.lora_b` (B, [out_dim, rank]). Example: for target
/// `blk.0.attn_q.weight` the tensors are
/// `lora.code.blk.0.attn_q.weight.lora_a` and `...lora_b`. Missing tensors are
/// skipped; `delta` then returns `None` for that target.
pub fn from_gguf_tensors(
    tensors: &dyn Fn(&str) -> Option<Vec<f32>>,
    name: &str,
    rank: usize,
    alpha: f32,
    targets: &[String],
) -> LoraAdapter {
    let mut a = HashMap::new();
    let mut b = HashMap::new();
    for target in targets {
        if let Some(v) = tensors(&format!("lora.{}.{}.lora_a", name, target)) {
            a.insert(target.clone(), v);
        }
        if let Some(v) = tensors(&format!("lora.{}.{}.lora_b", name, target)) {
            b.insert(target.clone(), v);
        }
    }
    LoraAdapter {
        name: name.to_string(),
        rank,
        alpha,
        target: targets.to_vec(),
        a,
        b,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapter(name: &str, a: Vec<f32>, b: Vec<f32>) -> LoraAdapter {
        let mut am = HashMap::new();
        let mut bm = HashMap::new();
        am.insert("w".to_string(), a);
        bm.insert("w".to_string(), b);
        LoraAdapter {
            name: name.to_string(),
            rank: 1,
            alpha: 1.0,
            target: vec!["w".to_string()],
            a: am,
            b: bm,
        }
    }

    #[test]
    fn rank_one_delta_is_scaled_outer_product() {
        let (in_dim, out_dim, alpha) = (3usize, 2usize, 2.0f32);
        let a = vec![1.0f32, 2.0, 3.0];
        let b = vec![4.0f32, 5.0];
        let mut lora = adapter("t", a.clone(), b.clone());
        lora.alpha = alpha;
        let got = lora.delta("w", in_dim, out_dim).unwrap();
        let scale = alpha;
        let expected: Vec<f32> = b
            .iter()
            .flat_map(|&bv| a.iter().map(move |&av| bv * av * scale))
            .collect();
        assert_eq!(got, expected);
        assert_eq!(lora.delta("other", in_dim, out_dim), None);
    }

    #[test]
    fn registry_active_switching() {
        let mut reg = LoraRegistry::new();
        assert_eq!(reg.active_name(), None);
        reg.add(adapter("one", vec![2.0], vec![3.0])).unwrap();
        reg.add(adapter("two", vec![7.0], vec![2.0])).unwrap();
        assert_eq!(reg.names(), vec!["one".to_string(), "two".to_string()]);

        reg.set_active(Some("one")).unwrap();
        assert_eq!(reg.active_name(), Some("one"));
        assert_eq!(reg.active_delta("w", 1, 1), Some(vec![6.0]));

        reg.set_active(Some("two")).unwrap();
        assert_eq!(reg.active_delta("w", 1, 1), Some(vec![14.0]));

        reg.set_active(None).unwrap();
        assert_eq!(reg.active_name(), None);
        assert_eq!(reg.active_delta("w", 1, 1), None);

        assert!(reg.set_active(Some("missing")).is_err());
        assert!(reg.add(adapter("one", vec![1.0], vec![1.0])).is_err());
    }

    #[test]
    fn apply_delta_length_guard() {
        assert_eq!(
            apply_delta(&[1.0, 2.0, 3.0], &[10.0, 20.0]),
            vec![11.0, 22.0, 3.0]
        );
        assert_eq!(apply_delta(&[1.0], &[5.0, 6.0, 7.0]), vec![6.0]);
        assert_eq!(apply_delta(&[], &[1.0]), Vec::<f32>::new());
    }

    #[test]
    fn from_gguf_tensors_loads_named_tensors() {
        let tensors = |k: &str| -> Option<Vec<f32>> {
            match k {
                "lora.code.blk.0.attn_q.weight.lora_a" => Some(vec![1.0, 2.0]),
                "lora.code.blk.0.attn_q.weight.lora_b" => Some(vec![3.0]),
                _ => None,
            }
        };
        let targets = vec!["blk.0.attn_q.weight".to_string()];
        let lora = from_gguf_tensors(&tensors, "code", 1, 0.5, &targets);
        assert_eq!(
            lora.delta("blk.0.attn_q.weight", 2, 1),
            Some(vec![1.5, 3.0])
        );
        assert!(lora.delta("blk.0.attn_k.weight", 2, 1).is_none());
    }
}
