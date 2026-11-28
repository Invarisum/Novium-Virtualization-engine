//! Full CUDA inference path for dense GGUF models.
//!
//! Unlike `gpu_attention`, which only offloads attention, this engine keeps
//! every transformer op — norms, projections, RoPE, KV cache, attention,
//! SwiGLU, residual adds and the output head — on the NVIDIA GPU. Weights are
//! dequantized once on the host, converted to f16, and uploaded to VRAM.
//! Everything else is f32 and stays resident on the device.

use anyhow::{anyhow, bail, ensure, Result};
use novium_virt_gpu::{ComputeBackend, CudaBackend, DmaBuf};
use std::collections::HashMap;

use super::layer_tensor_names;
use super::ngram::NgramTable;
use crate::model::gguf::GgufTensorType;
use crate::model::quant::{dequantize, f32_to_f16};
use crate::model::{Model, ModelConfig};

/// Default device KV bound: a 2 GB Maxwell card needs room for weights.
/// Override with `NVE_GPU_KV_TOKENS` for long-context cards (e.g. 32768 on a
/// T4 with MLA, whose compressed KV is ~576 f32/token/layer).
const DEFAULT_KV_TOKENS: usize = 1024;
const MAX_KV_TOKENS: usize = 1 << 20;

fn kv_tokens_from_env() -> usize {
    let n = std::env::var("NVE_GPU_KV_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_KV_TOKENS);
    n.clamp(16, MAX_KV_TOKENS)
}

const IQ4NL_CODEBOOK: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Repack one GGUF IQ4_NL tensor into vecopt's planar layout: an fp16 scale
/// plane followed by a flat int8 codebook-value plane (one byte per weight).
/// Done once at load; keeps the hot GEMV loop free of nibble unpack and any
/// codebook memory access. Low nibble maps to values 0..15, high to 16..31.
pub fn repack_iq4nl_planar(raw: &[u8], num_elements: usize) -> Result<Vec<u8>> {
    ensure!(num_elements % 32 == 0, "IQ4_NL tensor not a multiple of 32");
    let blocks = num_elements / 32;
    ensure!(raw.len() >= blocks * 18, "short IQ4_NL tensor");
    let code_off = (blocks * 2 + 3) & !3;
    let mut out = vec![0u8; code_off + num_elements];
    for b in 0..blocks {
        out[b * 2..b * 2 + 2].copy_from_slice(&raw[b * 18..b * 18 + 2]);
        let base = code_off + b * 32;
        for j in 0..16 {
            let q = raw[b * 18 + 2 + j];
            // GGUF layout: byte j holds values j (low nibble) and j+16
            // (high nibble) — NOT consecutive values 2j and 2j+1.
            out[base + j] = IQ4NL_CODEBOOK[(q & 0x0f) as usize] as u8;
            out[base + 16 + j] = IQ4NL_CODEBOOK[(q >> 4) as usize] as u8;
        }
    }
    Ok(out)
}

/// Repack one GGUF Q6K tensor into a decode-friendly planar layout: fp16
/// per-16 sub-block scales followed by flat int8 6-bit code values. Stays
/// quantized (1.125 B/weight) — never expanded to f16 for the decode path.
/// Q6K block: ql[0..128] low nibbles, qh[128..192] high 2-bit planes,
/// sc[192..208] signed sub-block scales, fp16 d at byte 208.
pub fn repack_q6k_planar(raw: &[u8], num_elements: usize) -> Result<Vec<u8>> {
    ensure!(num_elements % 256 == 0, "Q6K tensor not a multiple of 256");
    let blocks = num_elements / 256;
    ensure!(raw.len() >= blocks * 210, "short Q6K tensor");
    let scale_bytes = blocks * 16 * 2;
    let code_off = (scale_bytes + 3) & !3;
    let mut out = vec![0u8; code_off + num_elements];
    for b in 0..blocks {
        let blk = &raw[b * 210..(b + 1) * 210];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        for j in 0..16usize {
            let s = d * (blk[192 + j] as i8) as f32;
            out[b * 32 + j * 2..b * 32 + j * 2 + 2]
                .copy_from_slice(&f32_to_f16(s).to_le_bytes());
        }
        for n in 0..2usize {
            for l in 0..32usize {
                let is = l / 16;
                for g in 0..4usize {
                    let ql = n * 64 + l + if g & 1 == 1 { 32 } else { 0 };
                    let qh = 128 + n * 32 + l;
                    let lo = if g >= 2 { blk[ql] >> 4 } else { blk[ql] & 15 };
                    let hi = (blk[qh] >> (2 * g)) & 3;
                    let code = (lo | (hi << 4)) as i32 - 32;
                    let idx = b * 256 + n * 128 + g * 32 + l;
                    out[code_off + idx] = code as i8 as u8;
                }
            }
        }
    }
    Ok(out)
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut e = 113i32;
            let mut m = frac;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        (sign << 31) | 0x7f80_0000 | (frac << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| f32_to_f16(v).to_le_bytes())
        .collect()
}

/// Pack weights as 32-value blocks: one f16 scale followed by 16 bytes of
/// signed 4-bit values (two per byte, low nibble first). The GEMV kernel
/// dequantizes in registers, so decode reads ~0.56 B/weight instead of 2 B.
fn f32_to_q4(values: &[f32]) -> Vec<u8> {
    let blocks = values.len().div_ceil(32);
    let mut out = Vec::with_capacity(blocks * 20);
    let mut chunk = [0f32; 32];
    for b in 0..blocks {
        let n = (values.len() - b * 32).min(32);
        chunk[..n].copy_from_slice(&values[b * 32..b * 32 + n]);
        chunk[n..].fill(0.0);
        let max_abs = chunk.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = (max_abs / 7.0).max(1e-8);
        out.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
        out.extend_from_slice(&[0u8; 2]); // pad so nibble data is 4-byte aligned
        let mut packed = [0u8; 16];
        for (i, &v) in chunk.iter().enumerate() {
            let q = (v / scale).round().clamp(-7.0, 7.0) as i8;
            let nibble = (q & 0x0f) as u8;
            if i % 2 == 0 {
                packed[i / 2] = nibble;
            } else {
                packed[i / 2] |= nibble << 4;
            }
        }
        out.extend_from_slice(&packed);
    }
    out
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|&v| v.to_le_bytes()).collect()
}

/// A dense transformer executing entirely on a CUDA device.
pub struct GpuInferenceEngine<'a> {
    model: &'a Model,
    cfg: ModelConfig,
    backend: CudaBackend,
    weights: HashMap<String, DmaBuf>,
    /// vecopt planar IQ4_NL weights for decode (f16 copies stay for prefill).
    weights_iq4: HashMap<String, DmaBuf>,
    /// Raw GGUF Q6K weights (tied output head) for the direct head GEMV.
    weights_q6k: HashMap<String, DmaBuf>,
    embed_f16: Vec<u8>,
    kv: Vec<(DmaBuf, DmaBuf)>,
    table: DmaBuf,
    scratch: HashMap<String, DmaBuf>,
    dim: usize,
    q_dim: usize,
    kv_dim: usize,
    kv_tokens: usize,
    head_dim: usize,
    intermediate: usize,
    vocab: usize,
    debug: HashMap<String, Vec<f32>>,
    /// Reusable f32 scratch for one expanded layer weight at a time.
    gemm_scratch: DmaBuf,
    prefill_cublas: bool,
}

impl<'a> GpuInferenceEngine<'a> {
    /// Upload the model to device memory. Fails clearly for unsupported
    /// (MoE / MLA / sparse) models instead of silently using the CPU.
    pub fn new(model: &'a Model) -> Result<Self> {
        let cfg = model.config().clone();
        ensure!(
            cfg.expert_count == 0,
            "GPU inference does not support MoE models"
        );
        ensure!(
            cfg.q_lora_rank == 0 && cfg.kv_lora_rank == 0,
            "GPU inference does not support MLA"
        );
        ensure!(
            cfg.sparse_top_k == 0,
            "GPU inference does not support sparse attention"
        );

        let backend =
            CudaBackend::new(0).map_err(|e| anyhow!("CUDA backend unavailable: {}", e))?;
        // One sync per forward instead of one per kernel launch.
        // NVE_GPU_SYNC_EACH is a profiling aid that restores per-launch syncs.
        backend.set_sync_each(std::env::var_os("NVE_GPU_SYNC_EACH").is_some());
        let kv_tokens = kv_tokens_from_env();
        let dim = cfg.embedding_dim;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let head_dim = cfg.head_dim;
        let intermediate = cfg.intermediate_size;
        let vocab = cfg.vocab_size;
        ensure!(
            dim > 0 && q_dim > 0 && kv_dim > 0 && head_dim > 0 && vocab > 0,
            "invalid model config"
        );

        let mut weights = HashMap::new();
        let mut weights_iq4 = HashMap::new();
        let mut weights_q6k = HashMap::new();
        let mut upload =
            |key: String,
             name: &str,
             weights: &mut HashMap<String, DmaBuf>,
             iq4: &mut HashMap<String, DmaBuf>,
             q6k: &mut HashMap<String, DmaBuf>|
             -> Result<()> {
                // Dequantize one tensor at a time and drop the f32 vector
                // immediately: caching every f32 tensor would need ~2.4 GB of
                // host RAM for a 0.6B model and OOM on modest Linux boxes.
                let info = model
                    .reader()
                    .find_tensor(name)
                    .ok_or_else(|| anyhow!("missing GGUF tensor {}", name))?;
                let raw = model
                    .tensor_owned(name)
                    .ok_or_else(|| anyhow!("missing GGUF tensor bytes {}", name))?;
                if info.tensor_type == GgufTensorType::Q6K {
                    // Keep the tied head quantized for decode (planar int8
                    // derived from Q6K, never f16); the f16 copy below stays
                    // only for prefill's multi-row/cuBLAS paths.
                    let repacked = repack_q6k_planar(&raw, info.num_elements() as usize)?;
                    let rb = backend.alloc(repacked.len())?;
                    backend.copy_h2d(&repacked, &rb)?;
                    q6k.insert(key.clone(), rb);
                }
                if info.tensor_type == GgufTensorType::IQ4Nl {
                    // Single weight set for both phases: decode GEMV reads the
                    // planar codes directly, prefill expands them to f32.
                    let repacked = repack_iq4nl_planar(&raw, info.num_elements() as usize)?;
                    let ib = backend.alloc(repacked.len())?;
                    backend.copy_h2d(&repacked, &ib)?;
                    iq4.insert(key.clone(), ib);
                }
                if info.tensor_type != GgufTensorType::IQ4Nl {
                    let f32 = dequantize(info.tensor_type, &raw, info.num_elements() as usize)?;
                    let bytes = f16_bytes(&f32);
                    drop(f32);
                    let buf = backend.alloc(bytes.len())?;
                    backend.copy_h2d(&bytes, &buf)?;
                    weights.insert(key, buf);
                }
                Ok(())
            };

        // RMSNorm PTX reads f32 weights; matvec PTX reads f16 weights.
        let mut upload_f32 =
            |key: String, name: &str, weights: &mut HashMap<String, DmaBuf>| -> Result<()> {
                let info = model
                    .reader()
                    .find_tensor(name)
                    .ok_or_else(|| anyhow!("missing GGUF tensor {}", name))?;
                let raw = model
                    .tensor_owned(name)
                    .ok_or_else(|| anyhow!("missing GGUF tensor bytes {}", name))?;
                let values = dequantize(info.tensor_type, &raw, info.num_elements() as usize)?;
                let bytes = f32_bytes(&values);
                let buf = backend.alloc(bytes.len())?;
                backend.copy_h2d(&bytes, &buf)?;
                weights.insert(key, buf);
                Ok(())
            };

        for layer in 0..cfg.num_layers {
            let names = layer_tensor_names(model, layer);
            for (suffix, role) in [
                ("attn_norm.weight", "attn_norm"),
                ("ffn_norm.weight", "ffn_norm"),
                ("attn_q.weight", "q"),
                ("attn_k.weight", "k"),
                ("attn_v.weight", "v"),
                ("attn_output.weight", "o"),
                ("ffn_gate.weight", "gate"),
                ("ffn_up.weight", "up"),
                ("ffn_down.weight", "down"),
            ] {
                let name = names
                    .get(suffix)
                    .cloned()
                    .unwrap_or_else(|| format!("blk.{}.{}", layer, suffix));
                let _ = role;
                if suffix.contains("norm") {
                    upload_f32(format!("L{}.{}", layer, suffix), &name, &mut weights)?;
                } else {
                    upload(
                        format!("L{}.{}", layer, suffix),
                        &name,
                        &mut weights,
                        &mut weights_iq4,
                        &mut weights_q6k,
                    )?;
                }
            }
            // Qwen per-head norms use the literal postfix `.weight` (the same
            // names `InferenceEngine::apply_qk_norm` uses), not the registry
            // role resolver.
            for role in ["attn_q_norm", "attn_k_norm"] {
                let name = format!("blk.{}.{}.weight", layer, role);
                if model.reader().find_tensor(&name).is_some() {
                    upload_f32(format!("L{}.{}", layer, role), &name, &mut weights)?;
                }
            }
        }

        let final_norm_name = model.tensor_name(0, "final_norm");
        upload_f32("final_norm".into(), &final_norm_name, &mut weights)?;
        let output_name = {
            let candidate = model.tensor_name(0, "output");
            if model.reader().find_tensor(&candidate).is_some() {
                candidate
            } else {
                model.tensor_name(0, "embed")
            }
        };
        upload(
            "output".into(),
            &output_name,
            &mut weights,
            &mut weights_iq4,
            &mut weights_q6k,
        )?;

        let embed_name = model.tensor_name(0, "embed");
        let embed_info = model
            .reader()
            .find_tensor(&embed_name)
            .ok_or_else(|| anyhow!("missing embedding tensor {}", embed_name))?;
        let embed_raw = model
            .tensor_owned(&embed_name)
            .ok_or_else(|| anyhow!("missing embedding tensor bytes {}", embed_name))?;
        let embed_f32 = dequantize(
            embed_info.tensor_type,
            &embed_raw,
            embed_info.num_elements() as usize,
        )?;
        ensure!(embed_f32.len() >= vocab * dim, "short embedding table");
        let embed_f16 = f16_bytes(&embed_f32);
        drop(embed_f32);

        // Identity page table: one token per block, so the paged-attention
        // kernel indexes a contiguous per-token KV layout.
        let table_bytes: Vec<u8> = (0..kv_tokens as u32)
            .flat_map(|i| i.to_le_bytes())
            .collect();
        let table = backend.alloc(table_bytes.len())?;
        backend.copy_h2d(&table_bytes, &table)?;

        let kv_bytes = kv_tokens * kv_dim * 4;
        let mut kv = Vec::with_capacity(cfg.num_layers);
        for layer in 0..cfg.num_layers {
            let k = backend.alloc(kv_bytes)?;
            let v = backend.alloc(kv_bytes)?;
            let _ = layer;
            kv.push((k, v));
        }

        let mut scratch = HashMap::new();
        let mut make =
            |key: &str, elements: usize, scratch: &mut HashMap<String, DmaBuf>| -> Result<()> {
                let buf = backend.alloc(elements.saturating_mul(4).max(4))?;
                scratch.insert(key.into(), buf);
                Ok(())
            };
        for (key, n) in [
            ("x", dim),
            ("x2", dim),
            ("xn", dim),
            ("proj", dim),
            ("q", q_dim),
            ("k", kv_dim),
            ("v", kv_dim),
            ("attn", q_dim),
            ("gate", intermediate),
            ("up", intermediate),
            ("hidden", intermediate),
            ("logits", vocab),
            ("balllogits", 8 * vocab),
            ("argidx", 64),
            ("argval", 64),
        ] {
            make(key, n, &mut scratch)?;
        }

        let gemm_scratch =
            backend.alloc(intermediate.max(dim).max(q_dim) * dim.max(intermediate) * 4)?;
        eprintln!(
            "PREFILL_GEMM={}",
            if std::env::var("NVE_PREFILL_GEMM").as_deref() == Ok("custom") {
                "custom"
            } else {
                "cublas-sgemm"
            }
        );
        Ok(Self {
            model,
            cfg,
            backend,
            weights,
            weights_iq4,
            weights_q6k,
            embed_f16,
            kv,
            table,
            scratch,
            dim,
            q_dim,
            kv_dim,
            kv_tokens,
            head_dim,
            intermediate,
            vocab,
            debug: HashMap::new(),
            gemm_scratch,

            prefill_cublas: std::env::var("NVE_PREFILL_GEMM").as_deref() != Ok("custom"),
        })
    }

    pub fn device_name(&self) -> &str {
        self.backend.device_name()
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    fn buf(&self, key: &str) -> Result<&DmaBuf> {
        self.scratch
            .get(key)
            .ok_or_else(|| anyhow!("missing scratch buffer {}", key))
    }

    fn w(&self, key: &str) -> Result<&DmaBuf> {
        self.weights
            .get(key)
            .ok_or_else(|| anyhow!("missing device weight {}", key))
    }

    fn matvec(&self, weight: &str, input: &str, output: &str, rows: usize, k: usize) -> Result<()> {
        self.backend.matvec_f16_f32(
            self.w(weight)?,
            self.buf(input)?,
            self.buf(output)?,
            rows,
            k,
        )
    }

    /// Decode matvec: prefer the original vecopt IQ4_NL kernel (fewer bytes),
    /// fall back to f16 for tensors that were not stored as IQ4_NL.
    fn matvec_iq4(
        &self,
        weight: &str,
        input: &str,
        output: &str,
        rows: usize,
        k: usize,
    ) -> Result<()> {
        if let Some(w) = self.weights_q6k.get(weight) {
            self.backend
                .matvec_q6k_planar_f32(w, self.buf(input)?, self.buf(output)?, rows, k)
        } else if let Some(w) = self.weights_iq4.get(weight) {
            self.backend.matvec_iq4nl_f32(w, self.buf(input)?, self.buf(output)?, rows, k)
        } else {
            self.matvec(weight, input, output, rows, k)
        }
    }

    fn norm(&self, weight: &DmaBuf, input: &str, output: &str, len: usize, eps: f32) -> Result<()> {
        self.backend
            .rms_norm_f32(self.buf(input)?, weight, self.buf(output)?, len, eps)
    }

    fn residual(&self, a: &str, b: &str, out: &str, n: usize) -> Result<()> {
        self.backend
            .add_f32(self.buf(a)?, self.buf(b)?, self.buf(out)?, n)
    }

    /// Run the whole transformer for one token at `pos` and return logits.
    pub fn forward(&mut self, token: u32, pos: usize) -> Result<Vec<f32>> {
        self.forward_inner(token, pos, false)
    }

    /// Like `forward`, but computes argmax on device and returns only the
    /// winning token id — avoiding a 608 KB D2H copy of all logits per step.
    pub fn forward_argmax(&mut self, token: u32, pos: usize) -> Result<u32> {
        let v = self.forward_inner(token, pos, true)?;
        Ok(v[0] as u32)
    }

    fn forward_inner(&mut self, token: u32, pos: usize, want_argmax: bool) -> Result<Vec<f32>> {
        ensure!(
            pos < self.kv_tokens,
            "GPU KV cache exhausted ({} >= {})",
            pos,
            self.kv_tokens
        );
        ensure!((token as usize) < self.vocab, "token id out of range");
        let prof = std::env::var_os("NVE_PROFILE").is_some();
        let t_wall = std::time::Instant::now();
        let (mut t_proj, mut t_attn, mut t_other, mut t_host) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let fine = std::env::var_os("NVE_FINE").is_some();
        let gate_timing = std::env::var_os("NVE_GATE_EVENTS").is_some();
        let fwd_events = if std::env::var_os("NVE_FWD_EVENTS").is_some() {
            (self.backend.event_create()?, self.backend.event_create()?)
        } else {
            (0, 0)
        };
        if fwd_events.0 != 0 {
            self.backend.event_record(fwd_events.0)?;
        }
        let mut gate_ms = 0f32;
        let (mut t_qk, mut t_silu, mut t_res, mut t_ffn_norm) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let sec_ev = if std::env::var_os("NVE_SECTION_EVENTS").is_some() {
            (0..6)
                .map(|_| self.backend.event_create())
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        if !sec_ev.is_empty() {
            self.backend.event_record(sec_ev[0])?;
        }
        let mut tk = std::time::Instant::now();

        // Embedding row: f16 host bytes -> f32 -> device (tiny H2D).
        let off = token as usize * self.dim * 2;
        let row_bytes = self
            .embed_f16
            .get(off..off + self.dim * 2)
            .ok_or_else(|| anyhow!("short embedding row"))?;
        let row: Vec<f32> = row_bytes
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        // The matvec reads x as f32, so upload f32 bytes (4 * dim), not the
        // f16 bytes we used for the resident weight table.
        self.backend.copy_h2d(&f32_bytes(&row), self.buf("x")?)?;
        t_host += tk.elapsed().as_secs_f64();
        if !sec_ev.is_empty() { self.backend.event_record(sec_ev[1])?; }

        let eps = self.cfg.rms_norm_eps;
        let theta = self.cfg.rope_theta;
        let half_split = self.cfg.architecture.starts_with("qwen");
        let mut cur = "x".to_string();
        let mut next = "x2".to_string();

        for layer in 0..self.cfg.num_layers {
            let p = |s: &str| format!("L{}.{}", layer, s);

            tk = std::time::Instant::now();
            self.norm(self.w(&p("attn_norm.weight"))?, &cur, "xn", self.dim, eps)?;
            let qk = p("attn_q.weight");
            let kk = p("attn_k.weight");
            let vk = p("attn_v.weight");
            if let (Some(wiq), Some(wik), Some(wiv)) = (
                self.weights_iq4.get(&qk),
                self.weights_iq4.get(&kk),
                self.weights_iq4.get(&vk),
            ) {
                self.backend.matvec_iq4nl_qkv_f32(
                    wiq, wik, wiv,
                    self.buf("xn")?,
                    self.buf("q")?, self.buf("k")?, self.buf("v")?,
                    self.q_dim, self.kv_dim, self.kv_dim, self.dim,
                )?;
            } else {
                self.matvec_iq4(&qk, "xn", "q", self.q_dim, self.dim)?;
                self.matvec_iq4(&kk, "xn", "k", self.kv_dim, self.dim)?;
                self.matvec_iq4(&vk, "xn", "v", self.kv_dim, self.dim)?;
            }
            t_proj += tk.elapsed().as_secs_f64();
            tk = std::time::Instant::now();

            if layer == 0 && std::env::var_os("NVE_CAPTURE").is_some() {
                self.capture(&format!("seq/p{pos}/L0/qraw"), "q")?;
                self.capture(&format!("seq/p{pos}/L0/kraw"), "k")?;
            }
            // Per-head Q/K RMSNorm (Qwen3) directly on the device.
            for (weight, vec) in [("attn_q_norm", "q"), ("attn_k_norm", "k")] {
                let key = p(weight);
                if self.weights.contains_key(&key) {
                    let w = self.w(&key)?;
                    let n = if vec == "q" { self.q_dim } else { self.kv_dim };
                    self.backend
                        .rms_norm_f32(self.buf(vec)?, w, self.buf(vec)?, n, eps)?;
                }
            }

            if fine {
                t_qk += tk.elapsed().as_secs_f64();
            }
            t_other += tk.elapsed().as_secs_f64();
            tk = std::time::Instant::now();
            if layer == 0 && std::env::var_os("NVE_CAPTURE").is_some() {
                self.capture(&format!("seq/p{pos}/L0/qnorm"), "q")?;
                self.capture(&format!("seq/p{pos}/L0/knorm"), "k")?;
            }
            if half_split {
                self.backend.rope_half_split_f32(
                    self.buf("q")?,
                    pos,
                    self.head_dim,
                    self.cfg.num_heads,
                    theta,
                )?;
                self.backend.rope_half_split_f32(
                    self.buf("k")?,
                    pos,
                    self.head_dim,
                    self.cfg.num_kv_heads,
                    theta,
                )?;
            } else {
                bail!("GPU inference currently supports Qwen-style RoPE only");
            }

            if layer == 0 && std::env::var_os("NVE_CAPTURE").is_some() {
                self.capture(&format!("seq/p{pos}/L0/q"), "q")?;
                self.capture(&format!("seq/p{pos}/L0/k"), "k")?;
            }
            // Append K/V to the device KV cache with a device-to-device copy;
            // a host round-trip here forced a sync twice per layer.
            for (vec, cache) in [("k", 0usize), ("v", 1usize)] {
                let (kc, vc) = &self.kv[layer];
                let target = if cache == 0 { kc } else { vc };
                self.backend.copy_d2d_offset(
                    self.buf(vec)?,
                    0,
                    target,
                    pos * self.kv_dim * 4,
                    self.kv_dim * 4,
                )?;
            }

            let (kc, vc) = &self.kv[layer];
            self.backend.paged_attention_f32(
                self.buf("q")?,
                kc,
                vc,
                &self.table,
                self.buf("attn")?,
                1,
                self.kv_dim,
                self.head_dim,
                self.cfg.num_heads,
                self.cfg.num_kv_heads,
                pos,
            )?;

            t_attn += tk.elapsed().as_secs_f64();
            if !sec_ev.is_empty() && layer + 1 == self.cfg.num_layers { self.backend.event_record(sec_ev[2])?; }
            tk = std::time::Instant::now();
            if layer == 0 && std::env::var_os("NVE_CAPTURE").is_some() {
                self.capture(&format!("seq/p{pos}/L0/attn"), "attn")?;
            }
            self.matvec_iq4(
                &p("attn_output.weight"),
                "attn",
                "proj",
                self.dim,
                self.q_dim,
            )?;

            t_proj += tk.elapsed().as_secs_f64();
            tk = std::time::Instant::now();
            self.residual(&cur, "proj", &next, self.dim)?;
            std::mem::swap(&mut cur, &mut next);
            let tf = std::time::Instant::now();
            if layer == 0 && std::env::var_os("NVE_CAPTURE").is_some() {
                self.capture(&format!("seq/p{pos}/L0/proj"), "proj")?;
            }
            self.norm(self.w(&p("ffn_norm.weight"))?, &cur, "xn", self.dim, eps)?;
            if fine {
                t_ffn_norm += tf.elapsed().as_secs_f64();
            }
            let (ga, gb) = if gate_timing {
                (self.backend.event_create()?, self.backend.event_create()?)
            } else {
                (0, 0)
            };
            if gate_timing {
                self.backend.event_record(ga)?;
            }
            let gk = p("ffn_gate.weight");
            let uk = p("ffn_up.weight");
            let fused = match (
                self.weights_iq4.get(&gk),
                self.weights_iq4.get(&uk),
            ) {
                (Some(gw), Some(uw)) => {
                    self.backend.matvec_iq4nl_gateup_f32(
                        gw,
                        uw,
                        self.buf("xn")?,
                        self.buf("hidden")?,
                        self.intermediate,
                        self.dim,
                    )?;
                    true
                }
                _ => false,
            };
            if !fused {
                self.matvec_iq4(&gk, "xn", "gate", self.intermediate, self.dim)?;
                self.matvec_iq4(&uk, "xn", "up", self.intermediate, self.dim)?;
                self.backend.silu_mul_f32(
                    self.buf("gate")?,
                    self.buf("up")?,
                    self.buf("hidden")?,
                    self.intermediate,
                )?;
            }
            if gate_timing {
                self.backend.event_record(gb)?;
                self.backend.synchronize()?;
                gate_ms += self.backend.event_elapsed_ms(ga, gb)?;
                self.backend.event_destroy(ga)?;
                self.backend.event_destroy(gb)?;
            }
            if !sec_ev.is_empty() && layer + 1 == self.cfg.num_layers { self.backend.event_record(sec_ev[3])?; }
            if layer == 0 && std::env::var_os("NVE_CAPTURE").is_some() {
                self.capture(&format!("seq/p{pos}/L0/hidden"), "hidden")?;
            }
            self.matvec_iq4(
                &p("ffn_down.weight"),
                "hidden",
                "proj",
                self.dim,
                self.intermediate,
            )?;
            t_other += tk.elapsed().as_secs_f64();
            let tf = std::time::Instant::now();
            self.residual(&cur, "proj", &next, self.dim)?;
            std::mem::swap(&mut cur, &mut next);
            if fine {
                t_res += tf.elapsed().as_secs_f64();
            }
        }

        tk = std::time::Instant::now();
        self.norm(self.w("final_norm")?, &cur, "xn", self.dim, eps)?;
        self.matvec_iq4("output", "xn", "logits", self.vocab, self.dim)?;
        t_proj += tk.elapsed().as_secs_f64();
        if !sec_ev.is_empty() { self.backend.event_record(sec_ev[4])?; }
        tk = std::time::Instant::now();
        let result = if want_argmax {
            self.backend.argmax_f32(
                self.buf("logits")?, self.buf("argidx")?, self.buf("argval")?, self.vocab)?;
            let mut ib = vec![0u8; 256];
            self.backend.copy_d2h(self.buf("argidx")?, &mut ib)?;
            self.backend.synchronize()?;
            vec![u32::from_le_bytes([ib[0], ib[1], ib[2], ib[3]]) as f32]
        } else {
            let mut logits = vec![0u8; self.vocab * 4];
            self.backend.copy_d2h(self.buf("logits")?, &mut logits)?;
            self.backend.synchronize()?;
            logits
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        t_host += tk.elapsed().as_secs_f64();
        if !sec_ev.is_empty() {
            self.backend.event_record(sec_ev[5])?;
            self.backend.synchronize()?;
            let names = ["embed", "qkv_attn", "ffn", "head", "tail"];
            let mut line = format!("SECTION pos={pos}");
            for i in 0..5 {
                line.push_str(&format!(" {}={:.3}ms", names[i],
                    self.backend.event_elapsed_ms(sec_ev[i], sec_ev[i+1])?));
            }
            eprintln!("{line}");
            for e in &sec_ev { self.backend.event_destroy(*e)?; }
        }
        if gate_timing {
            eprintln!("GATE_EVENT pos={pos} ms={gate_ms:.6}");
        }
        if fwd_events.0 != 0 {
            self.backend.event_record(fwd_events.1)?;
            self.backend.synchronize()?;
            let ms = self.backend.event_elapsed_ms(fwd_events.0, fwd_events.1)?;
            self.backend.event_destroy(fwd_events.0)?;
            self.backend.event_destroy(fwd_events.1)?;
            eprintln!("FWD_EVENT pos={pos} ms={ms:.6}");
        }
        if prof {
            if fine {
                eprintln!("FINE pos={pos} qk={t_qk:.6} silu={t_silu:.6} resid={t_res:.6} ffn_norm={t_ffn_norm:.6}");
            }
            eprintln!("PROFILE pos={pos} proj={t_proj:.6} attn={t_attn:.6} other={t_other:.6} host={t_host:.6} wall={:.6}", t_wall.elapsed().as_secs_f64());
        }
        Ok(result)
    }

    pub fn take_debug(&mut self) -> HashMap<String, Vec<f32>> {
        std::mem::take(&mut self.debug)
    }

    fn capture(&mut self, key: &str, buf: &str) -> Result<()> {
        let n = self.buf(buf)?.len() / 4;
        let mut bytes = vec![0u8; n * 4];
        self.backend.copy_d2h(self.buf(buf)?, &mut bytes)?;
        let values: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        self.debug.insert(key.to_string(), values);
        Ok(())
    }

    fn prefill_gemm(
        &self,
        input: &DmaBuf,
        weight_name: &str,
        out: &DmaBuf,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let dbg = std::env::var_os("NVE_GEMM_TIMING").is_some();
        let te = std::time::Instant::now();
        let mut expand_ms = 0f64;
        let mut sgemm_ms = 0f64;
        let iq4 = self.weights_iq4.get(weight_name);
        // For tiny windows (speculative verification, short prompts) the
        // f16->f32 expansion dominates SGEMM. Read the weights once instead.
        if m <= 8 && std::env::var("NVE_PREFILL_SMALLM").as_deref() != Ok("0") {
            return if let Some(iw) = iq4 {
                self.backend.gemm_iq4_smallm(iw, input, out, m, n, k)
            } else {
                self.backend
                    .gemm_f16_smallm(input, self.w(weight_name)?, out, m, n, k)
            };
        }
        if self.prefill_cublas {
            let elements = n * k;
            let expanded = if let Some(iw) = iq4 {
                let code_off = ((elements / 32 * 2) + 3) & !3;
                self.backend
                    .expand_iq4_f32(iw, &self.gemm_scratch, elements, code_off)
            } else {
                self.backend
                    .expand_f16_f32(self.w(weight_name)?, &self.gemm_scratch, elements)
            };
            let r = expanded
                .and_then(|_| {
                    if dbg {
                        expand_ms += te.elapsed().as_secs_f64();
                    }
                    let ts = std::time::Instant::now();
                    let r = self
                        .backend
                        .gemm_sgemm(input, &self.gemm_scratch, out, m, n, k);
                    if dbg {
                        sgemm_ms += ts.elapsed().as_secs_f64();
                    }
                    r
                });
            if dbg {
                eprintln!("GEMM_TOTAL expand={expand_ms:.3}s sgemm={sgemm_ms:.3}s");
            }
            if r.is_ok() {
                return Ok(());
            }
            if std::env::var_os("NVE_GEMM_DEBUG").is_some() {
                eprintln!("PREFILL_GEMM_FALLBACK {:?}", r.err());
            }
        }
        if let Some(iw) = iq4 {
            let elements = n * k;
            let code_off = ((elements / 32 * 2) + 3) & !3;
            self.backend
                .expand_iq4_f32(iw, &self.gemm_scratch, elements, code_off)?;
            // The custom f32 GEMM reads the expanded scratch.
            return self
                .backend
                .gemm_sgemm(input, &self.gemm_scratch, out, m, n, k);
        }
        self.backend
            .gemm_f16_f32(input, self.w(weight_name)?, out, m, n, k)
    }

    /// Byte offset of a token row in a token-major device buffer.
    /// `as_ptr()` returns `*const u8`, so element strides must be scaled by 4.
    fn view_byte_offset(token: usize, stride_elements: usize) -> usize {
        token * stride_elements * std::mem::size_of::<f32>()
    }

    fn ensure_scratch(&mut self, key: &str, elements: usize) -> Result<()> {
        if !self.scratch.contains_key(key) {
            let buf = self.backend.alloc(elements.saturating_mul(4).max(4))?;
            self.scratch.insert(key.to_string(), buf);
        }
        Ok(())
    }

    /// Batched prefill: process a chunk of prompt tokens through GEMMs, write
    /// Batched prefill; returns only the final token's logits (the common case).
    pub fn prefill(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>> {
        let mut rows = self.prefill_impl(tokens, start_pos, false)?;
        Ok(rows.pop().unwrap_or_default())
    }

    /// Batched prefill returning logits for **every** token in `tokens`.
    ///
    /// Used by speculative verification: one weight-streaming pass produces the
    /// logits needed to check a whole window of drafted tokens. The transformer
    /// body is identical to `prefill`; only the output-head loop differs.
    pub fn prefill_logits_all(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<Vec<f32>>> {
        self.prefill_impl(tokens, start_pos, true)
    }

    fn prefill_impl(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        all_logits: bool,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "empty prefill chunk");
        let m = tokens.len();
        let prof = std::env::var_os("NVE_PREFILL_TIMING").is_some();
        let t_wall = std::time::Instant::now();
        let mut t_gemm = 0.0f64;
        let mut t_rope = 0.0f64;
        let mut t_attn = 0.0f64;
        let (
            mut t_gemm,
            mut t_rope,
            mut t_kv,
            mut t_norm,
            mut t_silu,
            mut t_resid,
            mut t_head,
            mut t_copy,
        ) = (
            0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64,
        );
        ensure!(start_pos + m <= self.kv_tokens, "GPU KV cache exhausted");
        let dim = self.dim;
        let q_dim = self.q_dim;
        let kv_dim = self.kv_dim;
        let intermediate = self.intermediate;
        let eps = self.cfg.rms_norm_eps;
        let theta = self.cfg.rope_theta;
        let half_split = self.cfg.architecture.starts_with("qwen");

        for (key, n) in [
            ("bx", m * dim),
            ("bx2", m * dim),
            ("bxn", m * dim),
            ("bq", m * q_dim),
            ("bk", m * kv_dim),
            ("bv", m * kv_dim),
            ("battn", m * q_dim),
            ("bproj", m * dim),
            ("bgate", m * intermediate),
            ("bup", m * intermediate),
            ("bhidden", m * intermediate),
        ] {
            self.ensure_scratch(key, n)?;
        }

        // Gather embedding rows into the batched input buffer.
        let mut embed_bytes = Vec::with_capacity(m * dim * 4);
        for &token in tokens {
            let off = token as usize * dim * 2;
            let row = self
                .embed_f16
                .get(off..off + dim * 2)
                .ok_or_else(|| anyhow!("short embedding row"))?;
            for c in row.chunks_exact(2) {
                embed_bytes
                    .extend_from_slice(&f16_to_f32(u16::from_le_bytes([c[0], c[1]])).to_le_bytes());
            }
        }
        let __tt_copy = std::time::Instant::now();
        self.backend.copy_h2d(&embed_bytes, self.buf("bx")?)?;
        t_copy += __tt_copy.elapsed().as_secs_f64();

        let mut cur = "bx".to_string();
        let mut next = "bx2".to_string();
        for layer in 0..self.cfg.num_layers {
            let p = |s: &str| format!("L{}.{}", layer, s);
            self.norm(self.w(&p("attn_norm.weight"))?, &cur, "bxn", m * dim, eps)?;
            let __tt_gemm = std::time::Instant::now();
            self.prefill_gemm(
                self.buf("bxn")?,
                &p("attn_q.weight"),
                self.buf("bq")?,
                m,
                q_dim,
                dim,
            )?;
            t_gemm += __tt_gemm.elapsed().as_secs_f64();
            let __tt_gemm = std::time::Instant::now();
            self.prefill_gemm(
                self.buf("bxn")?,
                &p("attn_k.weight"),
                self.buf("bk")?,
                m,
                kv_dim,
                dim,
            )?;
            t_gemm += __tt_gemm.elapsed().as_secs_f64();
            let __tt_gemm = std::time::Instant::now();
            self.prefill_gemm(
                self.buf("bxn")?,
                &p("attn_v.weight"),
                self.buf("bv")?,
                m,
                kv_dim,
                dim,
            )?;
            t_gemm += __tt_gemm.elapsed().as_secs_f64();

            let tk = std::time::Instant::now();
            if layer == 0 && std::env::var_os("NVE_CAPTURE").is_some() {
                self.capture("bat/L0/bqraw", "bq")?;
                self.capture("bat/L0/bkraw", "bk")?;
            }
            for (role, vec) in [("attn_q_norm", "bq"), ("attn_k_norm", "bk")] {
                let key = p(role);
                if self.weights.contains_key(&key) {
                    let n = if vec == "bq" { m * q_dim } else { m * kv_dim };
                    let __tt_norm = std::time::Instant::now();
                    self.backend.rms_norm_f32(
                        self.buf(vec)?,
                        self.w(&key)?,
                        self.buf(vec)?,
                        n,
                        eps,
                    )?;
                    t_norm += __tt_norm.elapsed().as_secs_f64();
                }
            }

            t_gemm += tk.elapsed().as_secs_f64();
            let tk = std::time::Instant::now();
            if layer == 0 && std::env::var_os("NVE_CAPTURE").is_some() {
                self.capture("bat/L0/bqnorm", "bq")?;
                self.capture("bat/L0/bknorm", "bk")?;
            }
            // One batched RoPE launch per tensor/layer instead of one per token.
            ensure!(half_split, "prefill requires Qwen-style half-split RoPE");
            let __tt_rope = std::time::Instant::now();
            let old_rope = std::env::var_os("NVE_ROPE_OLD").is_some();
            for (vec, heads, stride) in [
                ("bq", self.cfg.num_heads, q_dim),
                ("bk", self.cfg.num_kv_heads, kv_dim),
            ] {
                if old_rope {
                    for t in 0..m {
                        let view = std::mem::ManuallyDrop::new(DmaBuf::new(
                            unsafe {
                                self.buf(vec)?
                                    .as_ptr()
                                    .add(Self::view_byte_offset(t, stride))
                                    as *mut u8
                            },
                            stride * 4,
                            0,
                        ));
                        self.backend.rope_half_split_f32(
                            &view,
                            start_pos + t,
                            self.head_dim,
                            heads,
                            theta,
                        )?;
                    }
                    continue;
                }
                self.backend.rope_half_split_batched_f32(
                    self.buf(vec)?,
                    start_pos,
                    self.head_dim,
                    heads,
                    m,
                    stride,
                    theta,
                )?;
            }
            t_rope += __tt_rope.elapsed().as_secs_f64();

            t_rope += tk.elapsed().as_secs_f64();
            let tk = std::time::Instant::now();
            if layer == 0 && std::env::var_os("NVE_CAPTURE").is_some() {
                self.capture("bat/L0/bq", "bq")?;
                self.capture("bat/L0/bk", "bk")?;
            }
            let (kc, vc) = &self.kv[layer];
            let __tt_kv = std::time::Instant::now();
            self.backend.copy_d2d_offset(
                self.buf("bk")?,
                0,
                kc,
                start_pos * kv_dim * 4,
                m * kv_dim * 4,
            )?;
            t_kv += __tt_kv.elapsed().as_secs_f64();
            let __tt_kv = std::time::Instant::now();
            self.backend.copy_d2d_offset(
                self.buf("bv")?,
                0,
                vc,
                start_pos * kv_dim * 4,
                m * kv_dim * 4,
            )?;
            t_kv += __tt_kv.elapsed().as_secs_f64();
            let __tt_attn = std::time::Instant::now();
            self.backend.attention_prefill_f32(
                self.buf("bq")?,
                kc,
                vc,
                &self.table,
                self.buf("battn")?,
                1,
                kv_dim,
                self.head_dim,
                self.cfg.num_heads,
                self.cfg.num_kv_heads,
                start_pos,
                m,
                q_dim,
                q_dim,
                self.kv_tokens,
                self.kv_tokens * kv_dim,
                1.0 / (self.head_dim as f32).sqrt(),
            )?;
            t_attn += __tt_attn.elapsed().as_secs_f64();

            t_attn += tk.elapsed().as_secs_f64();
            if layer == 0 && std::env::var_os("NVE_CAPTURE").is_some() {
                self.capture("bat/L0/battn", "battn")?;
            }
            let __tt_gemm = std::time::Instant::now();
            self.prefill_gemm(
                self.buf("battn")?,
                &p("attn_output.weight"),
                self.buf("bproj")?,
                m,
                dim,
                q_dim,
            )?;
            t_gemm += __tt_gemm.elapsed().as_secs_f64();
            if layer == 0 && std::env::var_os("NVE_CAPTURE").is_some() {
                self.capture("bat/L0/bproj", "bproj")?;
            }
            self.residual(&cur, "bproj", &next, m * dim)?;
            std::mem::swap(&mut cur, &mut next);

            self.norm(self.w(&p("ffn_norm.weight"))?, &cur, "bxn", m * dim, eps)?;
            let __tt_gemm = std::time::Instant::now();
            self.prefill_gemm(
                self.buf("bxn")?,
                &p("ffn_gate.weight"),
                self.buf("bgate")?,
                m,
                intermediate,
                dim,
            )?;
            t_gemm += __tt_gemm.elapsed().as_secs_f64();
            let __tt_gemm = std::time::Instant::now();
            self.prefill_gemm(
                self.buf("bxn")?,
                &p("ffn_up.weight"),
                self.buf("bup")?,
                m,
                intermediate,
                dim,
            )?;
            t_gemm += __tt_gemm.elapsed().as_secs_f64();
            let __tt_silu = std::time::Instant::now();
            if layer == 0 && std::env::var_os("NVE_CAPTURE").is_some() {
                self.capture("bat/L0/bgate", "bgate")?;
            }
            self.backend.silu_mul_f32(
                self.buf("bgate")?,
                self.buf("bup")?,
                self.buf("bhidden")?,
                m * intermediate,
            )?;
            if layer == 0 && std::env::var_os("NVE_CAPTURE").is_some() {
                self.capture("bat/L0/bhidden", "bhidden")?;
            }
            t_silu += __tt_silu.elapsed().as_secs_f64();
            let __tt_gemm = std::time::Instant::now();
            self.prefill_gemm(
                self.buf("bhidden")?,
                &p("ffn_down.weight"),
                self.buf("bproj")?,
                m,
                dim,
                intermediate,
            )?;
            t_gemm += __tt_gemm.elapsed().as_secs_f64();
            self.residual(&cur, "bproj", &next, m * dim)?;
            std::mem::swap(&mut cur, &mut next);
        }

        if prof {
            eprintln!("PREFILL_CAT gemm={t_gemm:.6} rope={t_rope:.6} attn={t_attn:.6} kv={t_kv:.6} norm={t_norm:.6} silu={t_silu:.6} resid={t_resid:.6} head={t_head:.6} copy={t_copy:.6} wall={:.6}", t_wall.elapsed().as_secs_f64());
        }
        // Output head. `cur` holds the m x dim post-residual hidden states.
        // For small windows compute all logits with one f16-weight GEMM so the
        // 311 MB head is streamed once instead of once per drafted token.
        if all_logits && m <= 8 && std::env::var("NVE_PREFILL_SMALLM").as_deref() != Ok("0") {
            self.norm(self.w("final_norm")?, &cur, "bxn", m * dim, eps)?;
            if let Some(qw) = self.weights_q6k.get("output") {
                self.backend.gemm_q6k_smallm(
                    qw,
                    self.buf("bxn")?,
                    self.buf("balllogits")?,
                    m,
                    self.vocab,
                    dim,
                )?;
            } else if let Some(iw) = self.weights_iq4.get("output") {
                self.backend.gemm_iq4_smallm(
                    iw,
                    self.buf("bxn")?,
                    self.buf("balllogits")?,
                    m,
                    self.vocab,
                    dim,
                )?;
            } else {
                self.backend.gemm_f16_smallm(
                    self.buf("bxn")?,
                    self.w("output")?,
                    self.buf("balllogits")?,
                    m,
                    self.vocab,
                    dim,
                )?;
            }
            let mut bytes = vec![0u8; m * self.vocab * 4];
            self.backend.copy_d2h(self.buf("balllogits")?, &mut bytes)?;
            self.backend.synchronize()?;
            let flat: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            return Ok(flat.chunks(self.vocab).map(|c| c.to_vec()).collect());
        }
        let positions: Vec<usize> = if all_logits {
            (0..m).collect()
        } else {
            vec![m - 1]
        };
        let mut rows: Vec<Vec<f32>> = Vec::with_capacity(positions.len());
        for j in positions {
            let __tt_kv = std::time::Instant::now();
            self.backend.copy_d2d_offset(self.buf(&cur)?, j * dim * 4, self.buf("xn")?, 0, dim * 4)?;
            t_kv += __tt_kv.elapsed().as_secs_f64();
            self.norm(self.w("final_norm")?, "xn", "xn", dim, eps)?;
            let __tt_head = std::time::Instant::now();
            // Prefill keeps the f16 head: cuBLAS/multi-row paths expect f16
            // weights, while decode uses the raw Q6K head via vecopt.
            self.backend.matvec_f16_f32(
                self.w("output")?,
                self.buf("xn")?,
                self.buf("logits")?,
                self.vocab,
                dim,
            )?;
            t_head += __tt_head.elapsed().as_secs_f64();
            let mut logits = vec![0u8; self.vocab * 4];
            let __tt_copy = std::time::Instant::now();
            self.backend.copy_d2h(self.buf("logits")?, &mut logits)?;
            t_copy += __tt_copy.elapsed().as_secs_f64();
            rows.push(
                logits
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            );
        }
        self.backend.synchronize()?;
        Ok(rows)
    }

    /// Greedy generation from a prompt, returning generated token ids.
    pub fn generate_greedy(&mut self, prompt: &[u32], max_new: usize) -> Result<Vec<u32>> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let argmax = |logits: &[f32]| -> u32 {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0)
        };
        let timing = std::env::var_os("NVE_GPU_TIMING").is_some();
        let t0 = std::time::Instant::now();
        // Batched prefill: one GEMM per projection instead of one GEMV per token.
        let trace = std::env::var_os("NVE_LOGIT_TRACE").is_some();
        let mut logits = self.prefill(prompt, 0)?;
        if trace {
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
            eprintln!(
                "STEP prefill top5 {:?}",
                idx[..5].iter().map(|&i| (i, logits[i])).collect::<Vec<_>>()
            );
        }
        let mut next = argmax(&logits);
        let t1 = std::time::Instant::now();
        let mut out = Vec::with_capacity(max_new);
        out.push(next);
        for i in 1..max_new {
            let pos = prompt.len() + i - 1;
            if trace {
                logits = self.forward(next, pos)?;
                let mut idx: Vec<usize> = (0..logits.len()).collect();
                idx.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
                eprintln!(
                    "STEP {i} top5 {:?}",
                    idx[..5].iter().map(|&k| (k, logits[k])).collect::<Vec<_>>()
                );
                next = argmax(&logits);
            } else {
                next = self.forward_argmax(next, pos)?;
            }
            out.push(next);
        }
        if timing {
            let prefill = t1.duration_since(t0).as_secs_f64();
            let decode = t1.elapsed().as_secs_f64();
            eprintln!(
                "GPU prefill: {} tok in {:.3}s = {:.1} tok/s | decode: {} tok in {:.3}s = {:.1} tok/s",
                prompt.len(), prefill, prompt.len() as f64 / prefill,
                out.len(), decode, out.len() as f64 / decode
            );
        }
        Ok(out)
    }

    /// Speculative greedy decoding: verify a window of n-gram drafts in ONE
    /// batched prefill pass, so several tokens share a single weight read.
    ///
    /// The emitted sequence is identical to `generate_greedy`: a draft is
    /// accepted only when it equals the argmax of the target's logits at that
    /// position; the first mismatch is replaced by the target's own argmax.
    /// The last committed token's logits are never discarded — when a window
    /// ends, that token is replayed as row 0 of the next window, so rejection
    /// costs no extra decode step.
    pub fn generate_speculative(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        gamma: usize,
    ) -> Result<Vec<u32>> {
        ensure!(!prompt.is_empty(), "empty prompt");
        ensure!(max_new > 0, "max_new must be positive");
        let argmax = |logits: &[f32]| -> u32 {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0)
        };
        // Suffix n-gram backoff: try longer contexts first, fall back to
        // shorter ones so drafting still fires early in a short prompt.
        let mut ngrams: Vec<NgramTable> = (1..=4).map(|o| NgramTable::build(prompt, o)).collect();
        let mut prefix = prompt.to_vec();
        let mut out: Vec<u32> = Vec::with_capacity(max_new);
        // `None` means the last committed token's logits are not computed yet;
        // that token is replayed as the first row of the next prefill window.
        let mut logits: Option<Vec<f32>> = Some(self.prefill(prompt, 0)?);
        let mut pos = prompt.len();
        let g = gamma.max(1);
        // Acceptance-EMA gate (as in the CPU speculative engine): when the
        // n-gram is unreliable, plain decode is cheaper than a verification
        // window. Probe periodically so a drafter can recover.
        let mut ema = 0.0f32;
        let mut since_probe = 64usize;
        let mut proposed = 0usize;
        let mut accepted = 0usize;
        let mut rounds = 0usize;
        let t0 = std::time::Instant::now();

        while out.len() < max_new {
            let probing = ema < 0.2 && since_probe >= 64;
            let use_spec = ema >= 0.2 || probing;
            let want = if probing {
                g.max(4).min(max_new - out.len())
            } else {
                let a = (1.0 + ema * (g.saturating_sub(1)) as f32).round() as usize;
                a.clamp(1, g).min(max_new - out.len())
            };
            let mut drafts = Vec::new();
            if use_spec {
                // Chain one-step n-gram continuations into a run of up to
                // `want` tokens: a suffix table stores what followed a suffix,
                // so extending the suffix after each step drafts a whole run.
                let mut dprefix = prefix.clone();
                for _ in 0..want {
                    let mut next = None;
                    for table in ngrams.iter().rev() {
                        if let Some(&t) = table.propose(&dprefix, 1).first() {
                            next = Some(t);
                            break;
                        }
                    }
                    match next {
                        Some(t) => {
                            drafts.push(t);
                            dprefix.push(t);
                        }
                        None => break,
                    }
                }
            }
            let has_pending = logits.is_none();
            let start = if has_pending { pos - 1 } else { pos };

            if drafts.is_empty() {
                // No window to verify. If a token is pending, run a single
                // decode step to obtain its logits; otherwise reuse the ones
                // we already have. Either way the emitted token becomes the
                // pending token for the next round.
                let l = if has_pending {
                    self.forward(prefix[prefix.len() - 1], start)?
                } else {
                    logits.take().unwrap()
                };
                let tok = argmax(&l);
                for t in &mut ngrams {
                    t.observe(&prefix, tok);
                }
                prefix.push(tok);
                out.push(tok);
                pos += 1;
                logits = None;
                if use_spec {
                    ema = 0.0; // a probe with no usable drafts counts as a miss
                    since_probe = 0;
                } else {
                    since_probe += 1;
                }
                continue;
            }

            rounds += 1;
            proposed += drafts.len();
            // Window = [pending token if any] + drafted tokens.
            let mut window = Vec::with_capacity(drafts.len() + 1);
            if has_pending {
                window.push(prefix[prefix.len() - 1]);
            }
            window.extend_from_slice(&drafts);
            let rows = self.prefill_logits_all(&window, start)?;

            let base = if has_pending { 1 } else { 0 };
            let mut check = if has_pending {
                rows[0].clone()
            } else {
                logits.take().unwrap()
            };
            let mut n = 0usize;
            for (i, &d) in drafts.iter().enumerate() {
                if argmax(&check) == d {
                    n += 1;
                    check = rows[base + i].clone();
                } else {
                    break;
                }
            }
            accepted += n;
            let rate = n as f32 / drafts.len() as f32;
            ema = 0.8 * ema + 0.2 * rate;
            if rate >= 0.8 {
                ema = ema.max(0.8); // a reliable drafter stays enabled
            }
            if probing {
                since_probe = 0;
            }
            for &d in &drafts[..n] {
                for t in &mut ngrams {
                    t.observe(&prefix, d);
                }
                prefix.push(d);
                out.push(d);
                pos += 1;
                if out.len() >= max_new {
                    break;
                }
            }
            if out.len() >= max_new {
                break;
            }
            // First mismatch (or the bonus token after all drafts matched).
            let tok = argmax(&check);
            for t in &mut ngrams {
                t.observe(&prefix, tok);
            }
            prefix.push(tok);
            out.push(tok);
            pos += 1;
            logits = None;
        }
        let elapsed = t0.elapsed().as_secs_f64();
        if std::env::var_os("NVE_GPU_SPEC_STATS").is_some() {
            let rate = if proposed == 0 { 0.0 } else { accepted as f64 / proposed as f64 };
            eprintln!(
                "GPU_SPEC_STATS rounds={rounds} proposed={proposed} accepted={accepted} rate={rate:.3} tokens/round={:.2} decode={:.1} tok/s",
                out.len() as f64 / rounds.max(1) as f64,
                out.len() as f64 / elapsed.max(1e-9),
            );
        }
        Ok(out)
    }

    /// Keep the model borrow alive for callers that need the tokenizer.
    pub fn model(&self) -> &'a Model {
        self.model
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_byte_offsets_are_in_bytes_not_elements() {
        // Qwen3-0.6B: q_dim=2048 elements -> 8192 B/token; kv_dim=1024 -> 4096 B.
        assert_eq!(GpuInferenceEngine::view_byte_offset(1, 2048), 8192);
        assert_eq!(GpuInferenceEngine::view_byte_offset(1, 1024), 4096);
        assert_eq!(GpuInferenceEngine::view_byte_offset(0, 2048), 0);
        assert_eq!(GpuInferenceEngine::view_byte_offset(2, 2048), 16384);
        // The old bug produced these element-count offsets; they must differ.
        assert_ne!(GpuInferenceEngine::view_byte_offset(1, 2048), 2048);
        assert_ne!(GpuInferenceEngine::view_byte_offset(1, 1024), 1024);
    }

    #[test]
    fn iq4_repack_matches_dequantizer() {
        let mut raw = vec![0u8; 18];
        raw[0] = 0x00;
        raw[1] = 0x3c; // fp16 1.0
        for j in 0..16u8 {
            raw[2 + j as usize] = (j << 4) | j; // nibble j low, j high
        }
        let rep = repack_iq4nl_planar(&raw, 32).unwrap();
        let dq = dequantize(GgufTensorType::IQ4Nl, &raw, 32).unwrap();
        let code_off = ((32 / 32 * 2) + 3) & !3;
        for i in 0..32 {
            let d = f16_to_f32(u16::from_le_bytes([rep[(i / 32) * 2], rep[(i / 32) * 2 + 1]]));
            let c = rep[code_off + i] as i8 as f32;
            assert!(
                (d * c - dq[i]).abs() < 1e-3,
                "elem {i}: repack {} vs dequant {}",
                d * c,
                dq[i]
            );
        }
    }

    #[test]
    fn f16_roundtrip_preserves_typical_weights() {
        for v in [0.0f32, 1.0, -1.0, 0.5, -0.125, 3.5, 1024.0] {
            let bytes = f16_bytes(&[v]);
            let h = u16::from_le_bytes([bytes[0], bytes[1]]);
            let back = f16_to_f32(h);
            assert!(
                (back - v).abs() <= f32::EPSILON.max(v.abs() * 1e-3),
                "{} -> {}",
                v,
                back
            );
        }
    }
}
