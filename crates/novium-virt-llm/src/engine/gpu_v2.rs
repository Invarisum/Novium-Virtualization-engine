//! v2 full-device engine: DeepSeek-V2 (MLA + MoE), Qwen3.5/3.6 hybrid
//! Gated-DeltaNet + attention (+ MoE). Kept separate from the validated
//! sm_50 dense-Qwen path in `gpu_inference`. Requires the multi-arch fatbin
//! built by `make -C cxx/cuda` (`--features cuda-fatbin`).
//!
//! Design: heavy non-linear/graph work (MLA absorbed projections, routing,
//! expert accumulation) is orchestrated on the host; all weight-streaming
//! GEMVs and the new fused kernels run on the device. Q4_K weights stay
//! quantized in VRAM and are dequantized on device into one reusable scratch.

use anyhow::{anyhow, bail, ensure, Result};
use novium_virt_gpu::{ComputeBackend, CudaBackend, DmaBuf};
use std::collections::HashMap;

use super::experts::top_k_experts;
use crate::model::gguf::{GgufMetadataValue, GgufTensorInfo, GgufTensorType};
use crate::model::quant::{dequantize, f32_to_f16};
use crate::model::{Model, ModelConfig};

fn meta_num(model: &Model, keys: &[&str]) -> Option<f64> {
    let m = model.reader().metadata();
    for k in keys {
        match m.get(*k) {
            Some(GgufMetadataValue::Float32(v)) => return Some(*v as f64),
            Some(GgufMetadataValue::Uint32(v)) => return Some(*v as f64),
            Some(GgufMetadataValue::Int32(v)) => return Some(*v as f64),
            Some(GgufMetadataValue::Uint64(v)) => return Some(*v as f64),
            _ => {}
        }
    }
    None
}
fn meta_usize(model: &Model, keys: &[&str], default: usize) -> usize {
    meta_num(model, keys).unwrap_or(default as f64) as usize
}
fn f16(v: u16) -> f32 {
    super::gpu_inference::f16_to_f32(v)
}
fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut b = Vec::with_capacity(v.len() * 4);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b
}
fn unpack(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Mla { moe: bool },
    Placeholder,
    Hybrid { recurrent: bool, moe: bool },
}

struct Dev {
    backend: CudaBackend,
    f16: HashMap<String, DmaBuf>,
    f32: HashMap<String, DmaBuf>,
    q4: HashMap<String, DmaBuf>,
    qtype: HashMap<String, GgufTensorType>,
    scratch: HashMap<String, DmaBuf>,
    /// compressed KV cache: [tokens, kv_lora + rope] (MLA) or
    /// [tokens, n_kv * head_dim] (full attention), in f32.
    kv: Vec<(DmaBuf, DmaBuf)>,
    table: Option<DmaBuf>,
    /// GDN recurrent state [H_v * S * S] and conv history [(conv-1)*channels].
    gdn_s: Vec<DmaBuf>,
    gdn_c: Vec<DmaBuf>,
}

impl Dev {
    fn new(backend: CudaBackend) -> Self {
        Self {
            backend,
            f16: HashMap::new(),
            f32: HashMap::new(),
            q4: HashMap::new(),
            qtype: HashMap::new(),
            scratch: HashMap::new(),
            kv: Vec::new(),
            table: None,
            gdn_s: Vec::new(),
            gdn_c: Vec::new(),
        }
    }
    fn ensure(&mut self, key: &str, elements: usize) -> Result<()> {
        let need = elements.saturating_mul(4).max(4);
        if let Some(b) = self.scratch.get(key) {
            if b.len() >= need {
                return Ok(());
            }
        }
        let b = self.backend.alloc(need)?;
        self.scratch.insert(key.to_string(), b);
        Ok(())
    }
    fn buf(&self, key: &str) -> Result<&DmaBuf> {
        self.scratch
            .get(key)
            .ok_or_else(|| anyhow!("missing v2 scratch {key}"))
    }
    fn ensure_f32(&mut self, key: &str, elements: usize) -> Result<()> {
        if !self.f32.contains_key(key) {
            let b = self.backend.alloc(elements.saturating_mul(4).max(4))?;
            self.f32.insert(key.to_string(), b);
        }
        Ok(())
    }
    fn dev_f32(&self, key: &str) -> Result<&DmaBuf> {
        self.f32
            .get(key)
            .ok_or_else(|| anyhow!("missing v2 device f32 {key}"))
    }
    fn to_host(&self, buf: &DmaBuf, elements: usize) -> Result<Vec<f32>> {
        let mut bytes = vec![0u8; elements * 4];
        self.backend.copy_d2h(buf, &mut bytes)?;
        self.backend.synchronize()?;
        Ok(unpack(&bytes))
    }
    fn host_to(&self, buf: &DmaBuf, values: &[f32]) -> Result<()> {
        self.backend.copy_h2d(&f32_bytes(values), buf)
    }
    fn norm(&mut self, w: &str, x: &str, y: &str, len: usize, eps: f32) -> Result<()> {
        let w = self.dev_f32(w)?.clone();
        let x = self.buf(x)?.clone();
        let y = self.buf(y)?.clone();
        self.backend.v2_rms_norm_f32(&x, &w, &y, len as u32, 1 << 30, 1, len as u32, eps)
    }
    fn add(&mut self, a: &str, b: &str, out: &str, n: usize) -> Result<()> {
        let a = self.buf(a)?.clone();
        let b = self.buf(b)?.clone();
        let o = self.buf(out)?.clone();
        self.backend.v2_add_f32(&a, &b, &o, n)
    }
    fn dequant_raw(&self, name: &str, src: &DmaBuf, dst: &DmaBuf, elements: usize) -> Result<()> {
        match self.qtype.get(name) {
            Some(GgufTensorType::Q4K) => self.backend.v2_dequant_q4k_f16(src, dst, elements),
            Some(GgufTensorType::Q8_0) => self.backend.v2_dequant_q8_0_f16(src, dst, elements),
            other => bail!("unsupported resident quant {:?} for {name}", other),
        }
    }

    /// Resolve a weight into an f16 device buffer. Q4_K is dequantized on
    /// device into the shared `w_f16` scratch (one tensor at a time).
    fn w16(&mut self, name: &str, elements: usize) -> Result<DmaBuf> {
        if let Some(b) = self.f16.get(name) {
            return Ok(b.clone());
        }
        if let Some(src) = self.q4.get(name).cloned() {
            self.ensure("w_f16", elements)?;
            let dst = self.buf("w_f16")?.clone();
            self.dequant_raw(name, &src, &dst, elements)?;
            return Ok(dst);
        }
        bail!("missing weight {name}")
    }
    fn matvec(&mut self, name: &str, elements: usize, input: &str, output: &str, rows: usize, k: usize) -> Result<()> {
        let w = self.w16(name, elements)?;
        let x = self.buf(input)?.clone();
        let y = self.buf(output)?.clone();
        self.backend.v2_matvec_f16_f32(&w, &x, &y, rows, k)
    }
    fn copy_to(&self, src: &str, dst: &str, bytes: usize) -> Result<()> {
        let s = self.buf(src)?.clone();
        let d = self.buf(dst)?.clone();
        self.backend.copy_d2d_offset(&s, 0, &d, 0, bytes)
    }
}

pub struct GpuV2Engine<'a> {
    model: &'a Model,
    cfg: ModelConfig,
    devs: Vec<Dev>,
    gpus: usize,
    plans: Vec<Kind>,
    dim: usize,
    q_dim: usize,
    kv_dim: usize,
    head_dim: usize,
    n_heads: usize,
    n_kv: usize,
    inter: usize,
    vocab: usize,
    eps: f32,
    theta: f32,
    kv_tokens: usize,
    experts: usize,
    active: usize,
    shared: bool,
    kv_lora: usize,
    rope_dim: usize,
    nope: usize,
    v_dim: usize,
    ssm: SsmCfg,
    embed_f16: Vec<u8>,
    pos_scale: f32,
    /// Host copies of MLA up-projection weights (W_UK and W_UV), laid out
    /// [head, out_dim, kv_lora] f32.
    wuk: Vec<Vec<f32>>,
    wuv: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, Copy, Default)]
struct SsmCfg {
    conv: usize,
    state: usize,
    group: usize,
    dt_rank: usize,
    inner: usize,
    interval: usize,
}

impl<'a> GpuV2Engine<'a> {
    pub fn new(model: &'a Model, gpus: usize) -> Result<Self> {
        ensure!(gpus == 1 || gpus == 2, "v2 supports 1 or 2 GPUs");
        let cfg = model.config().clone();
        let num_layers = cfg.num_layers;
        let arch = cfg.architecture.clone();
        let arch = arch.as_str();
        let is_ds = arch.starts_with("deepseek");
        let is_q35 = arch.starts_with("qwen35");
        ensure!(is_ds || is_q35, "v2 supports deepseek2/qwen35, got {arch}");
        let prefix = if is_ds { "deepseek2" } else { "qwen35" };
        let key = |s: &str| format!("{prefix}.{s}");

        let dim = cfg.embedding_dim;
        let n_heads = meta_usize(model, &[&key("attention.head_count")], cfg.num_heads);
        let n_kv = meta_usize(model, &[&key("attention.head_count_kv")], cfg.num_kv_heads);
        let head_dim = meta_usize(model, &[&key("attention.key_length")], cfg.head_dim);
        let v_dim = meta_usize(model, &[&key("attention.value_length")], cfg.value_head_dim);
        let q_dim = n_heads * head_dim * if is_q35 { 2 } else { 1 };
        let kv_dim = n_kv * head_dim;
        let inter = cfg.intermediate_size.max(1);
        let vocab = cfg.vocab_size;
        let kv_tokens = std::env::var("NVE_GPU_KV_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024usize)
            .clamp(16, 1 << 20);
        let experts = cfg.expert_count;
        let active = cfg.expert_used_count.max(1);
        let shared = meta_num(model, &[&key("expert_shared_count")]).unwrap_or(0.0) > 0.0;
        let kv_lora = cfg.kv_lora_rank.max(1);
        let rope_dim = if is_ds {
            meta_usize(model, &[&key("rope.dimension_count")], 64)
        } else {
            0
        };
        let nope = if is_ds { head_dim.saturating_sub(rope_dim) } else { 0 };
        let ssm = if is_q35 {
            SsmCfg {
                conv: meta_usize(model, &[&key("ssm.conv_kernel")], 4),
                state: meta_usize(model, &[&key("ssm.state_size")], 128),
                group: meta_usize(model, &[&key("ssm.group_count")], 16),
                dt_rank: meta_usize(model, &[&key("ssm.time_step_rank")], 48),
                inner: meta_usize(model, &[&key("ssm.inner_size")], 6144),
                interval: meta_usize(model, &[&key("full_attention_interval")], 4),
            }
        } else {
            SsmCfg::default()
        };
        let pos_scale = if cfg.rope_scaling_type.eq_ignore_ascii_case("yarn") {
            (1.0 / cfg.rope_scaling_factor.max(1.0)) as f32
        } else {
            1.0
        };
        let plans: Vec<Kind> = (0..cfg.num_layers)
            .map(|l| {
                if is_ds {
                    Kind::Placeholder
                } else {
                    let recurrent = (l + 1) % ssm.interval.max(1) != 0;
                    Kind::Hybrid { recurrent, moe: experts > 0 }
                }
            })
            .collect();

        let mut devs = Vec::with_capacity(gpus);
        for d in 0..gpus {
            let backend = CudaBackend::new(d as i32)
                .map_err(|e| anyhow!("CUDA device {d} unavailable: {e}"))?;
            backend.set_sync_each(false);
            // Force the v2 module to load while VRAM is still empty. On some
            // driver versions cuModuleLoadData fails once the card is full.
            {
                let a = backend.alloc(16)?;
                let b = backend.alloc(16)?;
                backend.v2_silu_f32(&a, &b, 4)?;
            }
            devs.push(Dev::new(backend));
        }
        let mut eng = Self {
            model,
            cfg: cfg.clone(),
            devs,
            gpus,
            plans,
            dim,
            q_dim,
            kv_dim,
            head_dim,
            n_heads,
            n_kv,
            inter,
            vocab,
            eps: cfg.rms_norm_eps,
            theta: cfg.rope_theta,
            kv_tokens,
            experts,
            active,
            shared,
            kv_lora,
            rope_dim,
            nope,
            v_dim,
            ssm,
            embed_f16: Vec::new(),
            pos_scale,
            wuk: vec![Vec::new(); cfg.num_layers],
            wuv: vec![Vec::new(); cfg.num_layers],
        };
        // DeepSeek leading dense layers have no experts.
        if is_ds {
            let leading = meta_usize(model, &[&key("leading_dense_block_count")], 1);
            for l in 0..num_layers {
                eng.plans[l] = Kind::Mla { moe: l >= leading };
            }
        }
        eng.load()?;
        Ok(eng)
    }

    fn dev_for(&self, layer: usize) -> usize {
        let per = self.cfg.num_layers.div_ceil(self.gpus);
        (layer / per).min(self.gpus - 1)
    }

    pub fn device_name(&self) -> &str {
        self.devs[0].backend.device_name()
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    fn has(&self, name: &str) -> bool {
        self.model.reader().find_tensor(name).is_some()
    }
    fn ln(&self, l: usize, suffix: &str) -> String {
        format!("blk.{l}.{suffix}")
    }

    fn load(&mut self) -> Result<()> {
        let ename = self.model.tensor_name(0, "embed");
        let ei = self.model.reader().find_tensor(&ename).ok_or_else(|| anyhow!("embed missing"))?;
        let er = self.model.tensor_owned(&ename).ok_or_else(|| anyhow!("embed bytes"))?;
        let ef = dequantize(ei.tensor_type, &er, ei.num_elements() as usize)?;
        ensure!(ef.len() >= self.vocab * self.dim, "short embed");
        self.embed_f16 = ef
            .chunks_exact(self.dim)
            .flat_map(|r| r.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()))
            .collect();

        for l in 0..self.cfg.num_layers {
            let mut names = vec![self.ln(l, "attn_norm.weight")];
            match self.plans[l] {
                Kind::Mla { moe } => {
                    names.push(self.ln(l, "ffn_norm.weight"));
                    names.extend([
                        self.ln(l, "attn_q.weight"),
                        self.ln(l, "attn_kv_a_mqa.weight"),
                        self.ln(l, "attn_kv_a_norm.weight"),
                        self.ln(l, "attn_kv_b.weight"),
                        self.ln(l, "attn_output.weight"),
                    ]);
                    if moe {
                        names.extend([
                            self.ln(l, "ffn_gate_inp.weight"),
                            self.ln(l, "ffn_gate_exps.weight"),
                            self.ln(l, "ffn_up_exps.weight"),
                            self.ln(l, "ffn_down_exps.weight"),
                        ]);
                        if self.shared {
                            names.extend([
                                self.ln(l, "ffn_gate_shexp.weight"),
                                self.ln(l, "ffn_up_shexp.weight"),
                                self.ln(l, "ffn_down_shexp.weight"),
                            ]);
                        }
                    } else {
                        names.extend([
                            self.ln(l, "ffn_gate.weight"),
                            self.ln(l, "ffn_up.weight"),
                            self.ln(l, "ffn_down.weight"),
                        ]);
                    }
                }
                Kind::Hybrid { recurrent, .. } => {
                    if self.has(&self.ln(l, "post_attention_norm.weight")) {
                        names.push(self.ln(l, "post_attention_norm.weight"));
                    } else {
                        names.push(self.ln(l, "ffn_norm.weight"));
                    }
                    if recurrent {
                        names.extend([
                            self.ln(l, "attn_qkv.weight"),
                            self.ln(l, "attn_gate.weight"),
                            self.ln(l, "ssm_conv1d.weight"),
                            self.ln(l, "ssm_dt.bias"),
                            self.ln(l, "ssm_a"),
                            self.ln(l, "ssm_beta.weight"),
                            self.ln(l, "ssm_alpha.weight"),
                            self.ln(l, "ssm_norm.weight"),
                            self.ln(l, "ssm_out.weight"),
                        ]);
                    } else {
                        names.extend([
                            self.ln(l, "attn_q.weight"),
                            self.ln(l, "attn_k.weight"),
                            self.ln(l, "attn_v.weight"),
                            self.ln(l, "attn_output.weight"),
                            self.ln(l, "attn_q_norm.weight"),
                            self.ln(l, "attn_k_norm.weight"),
                        ]);
                    }
                    if self.experts > 0 {
                        names.extend([
                            self.ln(l, "ffn_gate_inp.weight"),
                            self.ln(l, "ffn_gate_exps.weight"),
                            self.ln(l, "ffn_up_exps.weight"),
                            self.ln(l, "ffn_down_exps.weight"),
                            self.ln(l, "ffn_gate_shexp.weight"),
                            self.ln(l, "ffn_up_shexp.weight"),
                            self.ln(l, "ffn_down_shexp.weight"),
                        ]);
                    } else {
                        names.extend([
                            self.ln(l, "ffn_gate.weight"),
                            self.ln(l, "ffn_up.weight"),
                            self.ln(l, "ffn_down.weight"),
                        ]);
                    }
                }
                Kind::Placeholder => {}
            }
            let present: Vec<String> = names.into_iter().filter(|n| self.has(n)).collect();
            let gi = self.dev_for(l);
            for n in present {
                Self::upload_tensor(self.model, &n, &mut self.devs[gi])?;
            }
        }
        let final_norm = self.model.tensor_name(0, "final_norm");
        for n in ["output_norm.weight", "model.output_norm.weight", &final_norm] {
            if self.has(n) {
                let gi = self.gpus - 1;
                Self::upload_tensor(self.model, n, &mut self.devs[gi])?;
            }
        }
        // Host MLA up-projections.
        if self.plans.iter().any(|k| matches!(k, Kind::Mla { .. })) {
            self.load_mla_up_proj()?;
        }
        Ok(())
    }

    fn load_mla_up_proj(&mut self) -> Result<()> {
        // attn_kv_b: [kv_lora, n_kv_heads * (nope + v_dim)] row-major.
        let head_stride = self.nope + self.v_dim;
        let dims = self.kv_lora * self.n_heads * head_stride;
        self.wuk = vec![vec![0.0; dims]; self.cfg.num_layers];
        self.wuv = vec![vec![0.0; self.kv_lora * self.n_heads * self.v_dim]; self.cfg.num_layers];
        for l in 0..self.cfg.num_layers {
            if !matches!(self.plans[l], Kind::Mla { .. }) {
                continue;
            }
            let name = self.ln(l, "attn_kv_b.weight");
            let info = match self.model.reader().find_tensor(&name) {
                Some(i) => i,
                None => continue,
            };
            let raw = self.model.tensor_owned(&name).ok_or_else(|| anyhow!("kv_b bytes"))?;
            let vals = dequantize(info.tensor_type, &raw, info.num_elements() as usize)?;
            for h in 0..self.n_heads {
                for j in 0..self.nope {
                    for c in 0..self.kv_lora {
                        let src = (h * head_stride + j) * self.kv_lora + c;
                        let dst = h * self.nope * self.kv_lora + j * self.kv_lora + c;
                        if let Some(v) = vals.get(src) {
                            self.wuk[l][dst] = *v;
                        }
                    }
                }
                for j in 0..self.v_dim {
                    for c in 0..self.kv_lora {
                        let src = (h * head_stride + self.nope + j) * self.kv_lora + c;
                        let dst = h * self.v_dim * self.kv_lora + j * self.kv_lora + c;
                        if let Some(v) = vals.get(src) {
                            self.wuv[l][dst] = *v;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn upload_tensor(model: &Model, name: &str, dev: &mut Dev) -> Result<()> {
        let info: GgufTensorInfo = match model.reader().find_tensor(name) {
            Some(i) => i.clone(),
            None => return Ok(()),
        };
        let raw = match model.tensor_owned(name) {
            Some(r) => r,
            None => return Ok(()),
        };
        let elements = info.num_elements() as usize;
        let resident = info.tensor_type == GgufTensorType::Q4K || name.contains("_exps");
        if resident {
            let b = dev.backend.alloc(raw.len().max(4))?;
            dev.backend.copy_h2d(&raw, &b)?;
            dev.q4.insert(name.to_string(), b);
            dev.qtype.insert(name.to_string(), info.tensor_type);
            return Ok(());
        }
        let vals = dequantize(info.tensor_type, &raw, elements)?;
        let bytes = if name.contains("norm") || name.contains("ssm_a") || name.contains("ssm_dt") {
            dev.f32.insert(name.to_string(), {
                let b = dev.backend.alloc(vals.len() * 4)?;
                dev.backend.copy_h2d(&f32_bytes(&vals), &b)?;
                b
            });
            return Ok(());
        } else {
            let mut b = Vec::with_capacity(vals.len() * 2);
            for v in &vals {
                b.extend_from_slice(&f32_to_f16(*v).to_le_bytes());
            }
            b
        };
        let b = dev.backend.alloc(bytes.len().max(4))?;
        dev.backend.copy_h2d(&bytes, &b)?;
        dev.f16.insert(name.to_string(), b);
        Ok(())
    }

    // ------------------------------------------------------------------ state

    fn alloc_state(&mut self, dev: &mut Dev) -> Result<()> {
        let dim = self.dim;
        for (k, n) in [
            ("x", dim), ("x2", dim), ("xn", dim), ("proj", dim),
            ("q", self.q_dim), ("q_attn", self.n_heads * self.head_dim),
            ("gate_attn", self.n_heads * self.head_dim),
            ("k", self.kv_dim), ("v", self.kv_dim),
            ("attn", self.n_heads * self.v_dim), ("gate", self.inter.max(self.ssm.inner)),
            ("up", self.inter.max(self.ssm.inner)), ("hidden", self.inter.max(self.ssm.inner)),
            ("w_f16", 64 * 1024 * 1024),
            ("qabs", self.n_heads * self.kv_lora), ("qrope", self.n_heads * self.rope_dim.max(1)),
            ("kv_a", self.kv_lora + self.rope_dim.max(1)),
            ("lat", self.n_heads * self.kv_lora),
            ("logits", self.vocab), ("argidx", 64), ("argval", 64),
            ("qkv", self.ssm.inner.max(1) * 2), ("z", self.ssm.inner.max(1)),
            ("ssm_beta", self.ssm.dt_rank.max(1)), ("ssm_alpha", self.ssm.dt_rank.max(1)),
            ("ssm_g", self.ssm.dt_rank.max(1)), ("ssm_dt", self.ssm.dt_rank.max(1)),
            ("ssm_a", self.ssm.dt_rank.max(1)), ("ssm_out", self.ssm.inner.max(1)),
            ("conv_in", (self.ssm.conv + 1) * (self.ssm.inner * 2 + self.ssm.group * self.ssm.state * 2).max(1)),
            ("conv_out", self.ssm.inner * 2 + self.ssm.group * self.ssm.state * 2),
            ("q_norm", self.ssm.group * self.ssm.state), ("k_norm", self.ssm.group * self.ssm.state),
            ("gdn_in", self.ssm.inner.max(1)), ("gate_z", self.ssm.inner.max(1)),
        ] {
            dev.ensure(k, n)?;
        }
        dev.ensure("router", self.experts.max(1))?;
        let table: Vec<u8> = (0..self.kv_tokens as u32).flat_map(|i| i.to_le_bytes()).collect();
        let tb = dev.backend.alloc(table.len())?;
        dev.backend.copy_h2d(&table, &tb)?;
        dev.table = Some(tb);
        let layers_here = self.cfg.num_layers.div_ceil(self.gpus);
        for _ in 0..layers_here {
            let kb = if self.kv_lora > 1 { self.kv_lora + self.rope_dim } else { self.kv_dim };
            let k = dev.backend.alloc(self.kv_tokens * kb * 4)?;
            let v = dev.backend.alloc(self.kv_tokens * kb * 4)?;
            dev.kv.push((k, v));
            if self.ssm.inner > 0 {
                let s = dev.backend.alloc(self.ssm.dt_rank * self.ssm.state * self.ssm.state * 4)?;
                let c = dev.backend.alloc((self.ssm.conv - 1) * (self.ssm.inner * 2 + self.ssm.group * self.ssm.state * 2) * 4)?;
                dev.gdn_s.push(s);
                dev.gdn_c.push(c);
            }
        }
        Ok(())
    }

    fn alloc_state_for(&mut self, gi: usize) -> Result<()> {
        let dev = unsafe { &mut *(&mut self.devs[gi] as *mut Dev) };
        self.alloc_state(dev)
    }

    /// Copy a scratch buffer between devices through host memory (no P2P on T4).
    fn transfer_buf(&self, from: usize, to: usize, key: &str) -> Result<()> {
        let a = &self.devs[from];
        let b = &self.devs[to];
        let src = a.buf(key)?;
        let dst = b.buf(key)?;
        let mut bytes = vec![0u8; src.len()];
        a.backend.copy_d2h(src, &mut bytes)?;
        a.backend.synchronize()?;
        b.backend.copy_h2d(&bytes, dst)
    }

    fn transfer_x(&self, from: usize, to: usize) -> Result<()> {
        self.transfer_buf(from, to, "x")
    }

    fn embed(&mut self, out: DmaBuf, token: u32) -> Result<()> {
        let off = token as usize * self.dim * 2;
        let row = self.embed_f16.get(off..off + self.dim * 2).ok_or_else(|| anyhow!("short embed"))?;
        let vals: Vec<f32> = row.chunks_exact(2).map(|c| f16(u16::from_le_bytes([c[0], c[1]]))).collect();
        self.devs[0].host_to(&out, &vals)
    }

    /// Greedy generation. Prefill runs token-by-token through `forward` so
    /// the same graph is used for prompt and decode (no separate prefill path).
    pub fn generate(&mut self, tokens: &[u32], max_new: usize) -> Result<Vec<u32>> {
        ensure!(!tokens.is_empty(), "empty prompt");
        let mut next = 0u32;
        for (pos, &t) in tokens.iter().enumerate() {
            next = self.forward(t, pos)?;
        }
        let mut out = Vec::with_capacity(max_new);
        for i in 0..max_new {
            out.push(next);
            next = self.forward(next, tokens.len() + i)?;
        }
        Ok(out)
    }

    /// Decode one token; returns the greedy token id.
    pub fn forward(&mut self, token: u32, pos: usize) -> Result<u32> {
        for i in 0..self.gpus {
            if self.devs[i].kv.is_empty() {
                self.alloc_state_for(i)?;
            }
        }
        ensure!(pos < self.kv_tokens, "v2 KV cache exhausted ({pos} >= {})", self.kv_tokens);
        let p = (pos as f32 * self.pos_scale) as usize;
        let x0 = self.devs[0].buf("x")?.clone();
        self.embed(x0, token)?;
        let mut cur_gpu = 0usize;
        for l in 0..self.cfg.num_layers {
            let gi = self.dev_for(l);
            if gi != cur_gpu {
                self.transfer_x(cur_gpu, gi)?;
                cur_gpu = gi;
            }
            let d = unsafe { &mut *(&mut self.devs[gi] as *mut Dev) };
            match self.plans[l] {
                Kind::Mla { moe } => self.mla(d, l, moe, p)?,
                Kind::Hybrid { recurrent, moe } => {
                    if recurrent { self.gdn(d, l)?; } else { self.full_attn(d, l, p)?; }
                    if moe { self.moe(d, l)?; } else { self.ffn(d, l)?; }
                }
                Kind::Placeholder => bail!("v2 layer plan not initialised"),
            }
        }
        let norm = if self.has("output_norm.weight") {
            "output_norm.weight".to_string()
        } else {
            self.model.tensor_name(0, "final_norm")
        };
        {
            let d = &mut self.devs[cur_gpu];
            d.norm(&norm, "x", "xn", self.dim, self.eps)?;
        }
        if cur_gpu != self.gpus - 1 {
            self.transfer_buf(cur_gpu, self.gpus - 1, "xn")?;
        }
        let d = unsafe { &mut *(&mut self.devs[self.gpus - 1] as *mut Dev) };
        self.head_in(d)?;
        let ai = d.buf("argidx")?.clone();
        let mut b = [0u8; 4];
        d.backend.copy_d2h(&ai, &mut b)?;
        d.backend.synchronize()?;
        Ok(u32::from_le_bytes(b))
    }

    fn head_in(&mut self, dev: &mut Dev) -> Result<()> {
        let name = {
            let n = self.model.tensor_name(0, "output");
            if self.has(&n) { n } else { self.model.tensor_name(0, "embed") }
        };
        let el = self.vocab * self.dim;
        let w = dev.w16(&name, el)?;
        let x = dev.buf("xn")?.clone();
        let out = dev.buf("logits")?.clone();
        let ai = dev.buf("argidx")?.clone();
        let av = dev.buf("argval")?.clone();
        dev.backend.v2_matvec_f16_f32(&w, &x, &out, self.vocab, self.dim)?;
        dev.backend.v2_argmax_f32(&out, &ai, &av, self.vocab)
    }

    fn swap(&mut self, dev: &mut Dev) -> Result<()> {
        dev.copy_to("x2", "x", self.dim * 4)
    }

    fn ffn(&mut self, dev: &mut Dev, l: usize) -> Result<()> {
        let g = self.ln(l, "ffn_gate.weight");
        let u = self.ln(l, "ffn_up.weight");
        let d = self.ln(l, "ffn_down.weight");
        let ge = self.model.reader().find_tensor(&g).map(|i| i.num_elements() as usize).unwrap_or(self.inter * self.dim);
        let ue = self.model.reader().find_tensor(&u).map(|i| i.num_elements() as usize).unwrap_or(ge);
        let de = self.model.reader().find_tensor(&d).map(|i| i.num_elements() as usize).unwrap_or(ge);
        dev.matvec(&g, ge, "xn", "gate", self.inter, self.dim)?;
        dev.matvec(&u, ue, "xn", "up", self.inter, self.dim)?;
        let gb = dev.buf("gate")?.clone();
        let ub = dev.buf("up")?.clone();
        let hb = dev.buf("hidden")?.clone();
        dev.backend.v2_silu_mul_f32(&gb, &ub, &hb, self.inter)?;
        dev.matvec(&d, de, "hidden", "proj", self.dim, self.inter)?;
        dev.add("x", "proj", "x2", self.dim)?;
        self.swap(dev)
    }

    // -------------------------------------------------------------- DeepSeek

    fn mla(&mut self, dev: &mut Dev, l: usize, moe: bool, pos: usize) -> Result<()> {
        dev.norm(&self.ln(l, "attn_norm.weight"), "x", "xn", self.dim, self.eps)?;
        let qn = self.ln(l, "attn_q.weight");
        let qe = self.model.reader().find_tensor(&qn).map(|i| i.num_elements() as usize).unwrap_or(self.q_dim * self.dim);
        dev.matvec(&qn, qe, "xn", "q", self.q_dim, self.dim)?;
        let stride = (self.nope + self.rope_dim) as u32;
        let qb = dev.buf("q")?.clone();
        dev.backend.v2_rope_tail_f32(&qb, pos as u32, stride, self.rope_dim as u32, self.n_heads as u32, self.theta, 1)?;

        let an = self.ln(l, "attn_kv_a_mqa.weight");
        let ae = (self.kv_lora + self.rope_dim) * self.dim;
        dev.matvec(&an, ae, "xn", "kv_a", self.kv_lora + self.rope_dim, self.dim)?;
        let norm_w = self.ln(l, "attn_kv_a_norm.weight");
        let kw = dev.dev_f32(&norm_w)?.clone();
        let kv = dev.buf("kv_a")?.clone();
        dev.backend.v2_rms_norm_f32(&kv, &kw, &kv, self.kv_lora as u32, 1 << 30, 1, self.kv_lora as u32, self.eps)?;
        dev.backend.v2_rope_tail_f32(&kv, pos as u32, (self.kv_lora + self.rope_dim) as u32, self.rope_dim as u32, 1, self.theta, 1)?;
        let cache = dev.kv[l].0.clone();
        dev.backend.copy_d2d_offset(&kv, 0, &cache, pos * (self.kv_lora + self.rope_dim) * 4, (self.kv_lora + self.rope_dim) * 4)?;

        // Absorbed query and rope query, computed on the host from device data.
        let qh = dev.to_host(dev.buf("q")?, self.q_dim)?;
        let mut qa = vec![0.0f32; self.n_heads * self.kv_lora];
        let mut qr = vec![0.0f32; self.n_heads * self.rope_dim];
        let stride = self.nope + self.rope_dim;
        for h in 0..self.n_heads {
            let base = h * stride;
            let qnope = &qh[base..base + self.nope];
            let wuk = &self.wuk[l][h * self.nope * self.kv_lora..(h + 1) * self.nope * self.kv_lora];
            let acc = &mut qa[h * self.kv_lora..(h + 1) * self.kv_lora];
            for j in 0..self.nope {
                let qv = qnope[j];
                let wo = &wuk[j * self.kv_lora..(j + 1) * self.kv_lora];
                for c in 0..self.kv_lora {
                    acc[c] += wo[c] * qv;
                }
            }
            qr[h * self.rope_dim..(h + 1) * self.rope_dim]
                .copy_from_slice(&qh[base + self.nope..base + stride]);
        }
        dev.host_to(dev.buf("qabs")?, &qa)?;
        dev.host_to(dev.buf("qrope")?, &qr)?;

        // Fused MLA attention -> weighted latent per head.
        let scale = 1.0f32 / ((self.cfg.attention_head_dim.max(1)) as f32).sqrt();
        let qa_b = dev.buf("qabs")?.clone();
        let qr_b = dev.buf("qrope")?.clone();
        let lat_b = dev.buf("lat")?.clone();
        dev.backend.v2_mla_attn_f32(
            &qa_b, &qr_b, &cache, &lat_b,
            dev.buf("sq")?, dev.buf("sr")?,
            dev.buf("spart")?, dev.buf("sacc")?,
            self.n_heads as u32, 1, self.kv_lora as u32, self.rope_dim as u32,
            pos as u32, 1, scale,
        )?;
        let lat = dev.to_host(&lat_b, self.n_heads * self.kv_lora)?;
        let mut av = vec![0.0f32; self.n_heads * self.v_dim];
        for h in 0..self.n_heads {
            let w = &self.wuv[l][h * self.v_dim * self.kv_lora..(h + 1) * self.v_dim * self.kv_lora];
            let c = &lat[h * self.kv_lora..(h + 1) * self.kv_lora];
            for j in 0..self.v_dim {
                let wo = &w[j * self.kv_lora..(j + 1) * self.kv_lora];
                let mut s = 0.0f32;
                for k in 0..self.kv_lora {
                    s += wo[k] * c[k];
                }
                av[h * self.v_dim + j] = s;
            }
        }
        dev.host_to(dev.buf("attn")?, &av)?;
        let on = self.ln(l, "attn_output.weight");
        let oe = self.model.reader().find_tensor(&on).map(|i| i.num_elements() as usize).unwrap_or(self.dim * self.q_dim);
        dev.matvec(&on, oe, "attn", "proj", self.dim, self.q_dim)?;
        dev.add("x", "proj", "x2", self.dim)?;
        self.swap(dev)?;

        dev.norm(&self.ln(l, "ffn_norm.weight"), "x", "xn", self.dim, self.eps)?;
        if moe {
            self.moe_ffn(dev, l)?;
        } else {
            self.ffn(dev, l)?;
        }
        Ok(())
    }

    /// Shared expert + top-k routed experts with Q4_K weights resident.
    fn moe_ffn(&mut self, dev: &mut Dev, l: usize) -> Result<()> {
        let r = self.ln(l, "ffn_gate_inp.weight");
        let re = self.experts * self.dim;
        dev.matvec(&r, re, "xn", "router", self.experts, self.dim)?;
        let logits = dev.to_host(dev.buf("router")?, self.experts)?;
        let chosen = top_k_experts(&logits, self.active);

        // Shared expert (DeepSeek/Qwen3.5-MoE): always active.
        let gs = self.ln(l, "ffn_gate_shexp.weight");
        if self.has(&gs) {
            let ge = self.model.reader().find_tensor(&gs).map(|i| i.num_elements() as usize).unwrap_or(self.inter * self.dim);
            dev.matvec(&gs, ge, "xn", "gate", self.inter, self.dim)?;
            let us = self.ln(l, "ffn_up_shexp.weight");
            dev.matvec(&us, ge, "xn", "up", self.inter, self.dim)?;
            let gb = dev.buf("gate")?.clone();
            let ub = dev.buf("up")?.clone();
            let hb = dev.buf("hidden")?.clone();
            dev.backend.silu_mul_f32(&gb, &ub, &hb, self.inter.min(ge / self.dim.max(1)))?;
            let ds = self.ln(l, "ffn_down_shexp.weight");
            dev.matvec(&ds, ge, "hidden", "proj", self.dim, self.inter)?;
            dev.add("x", "proj", "x2", self.dim)?;
        } else {
            // no shared expert: start from residual
            dev.copy_to("x", "x2", self.dim * 4)?;
        }
        let mut acc = dev.to_host(dev.buf("x2")?, self.dim)?;

        for (e, weight) in chosen {
            let gate = self.expert_tensor(dev, l, "ffn_gate_exps.weight", e)?;
            let up = self.expert_tensor(dev, l, "ffn_up_exps.weight", e)?;
            let down = self.expert_tensor(dev, l, "ffn_down_exps.weight", e)?;
            let inter = gate.1 / self.dim;
            // Expert weights are Q4_K in VRAM; dequantize the selected expert
            // into the shared f16 scratch under unique scratch keys.
            let gb = dev.buf("gate")?.clone();
            let ub = dev.buf("up")?.clone();
            let hb = dev.buf("hidden")?.clone();
            let pb = dev.buf("proj")?.clone();
            let xn = dev.buf("xn")?.clone();
            // The three dequantized matrices cannot coexist in one scratch;
            // run gate, then up, then down, each with its own scratch region.
            dev.ensure("w_gate", gate.1)?;
            dev.ensure("w_up", up.1)?;
            dev.ensure("w_down", down.1)?;
            let wg = dev.buf("w_gate")?.clone();
            let wu = dev.buf("w_up")?.clone();
            let wd = dev.buf("w_down")?.clone();
            dev.backend.v2_dequant_q4k_f16(&gate.0, &wg, gate.1)?;
            dev.backend.v2_dequant_q4k_f16(&up.0, &wu, up.1)?;
            dev.backend.v2_dequant_q4k_f16(&down.0, &wd, down.1)?;
            dev.backend.matvec_f16_f32(&wg, &xn, &gb, inter, self.dim)?;
            dev.backend.matvec_f16_f32(&wu, &xn, &ub, inter, self.dim)?;
            dev.backend.v2_silu_mul_f32(&gb, &ub, &hb, inter)?;
            dev.backend.matvec_f16_f32(&wd, &hb, &pb, self.dim, inter)?;
            let y = dev.to_host(&pb, self.dim)?;
            for i in 0..self.dim {
                acc[i] += weight * y[i];
            }
        }
        dev.host_to(dev.buf("x2")?, &acc)?;
        self.swap(dev)
    }

    /// Q4_K expert tensor for `e`, plus the element count of one expert.
    fn expert_tensor(&self, dev: &Dev, l: usize, suffix: &str, e: usize) -> Result<(DmaBuf, usize)> {
        let name = self.ln(l, suffix);
        let info = self.model.reader().find_tensor(&name).ok_or_else(|| anyhow!("no {name}"))?;
        let total = info.num_elements() as usize;
        let dims = &info.dimensions;
        let experts = *dims.last().unwrap_or(&1) as usize;
        let per = total / experts.max(1);
        let src = dev.q4.get(&name).ok_or_else(|| anyhow!("not resident {name}"))?;
        let block_bytes = per / 256 * 144;
        let view = unsafe {
            std::mem::ManuallyDrop::new(DmaBuf::new(
                src.as_ptr().add(e * block_bytes) as *mut u8,
                block_bytes,
                0,
            ))
        };
        Ok(((*view).clone(), per))
    }

    // --------------------------------------------------------------- Qwen3.5

    fn full_attn(&mut self, dev: &mut Dev, l: usize, pos: usize) -> Result<()> {
        dev.norm(&self.ln(l, "attn_norm.weight"), "x", "xn", self.dim, self.eps)?;
        let qn = self.ln(l, "attn_q.weight");
        let qe = self.model.reader().find_tensor(&qn).map(|i| i.num_elements() as usize).unwrap_or(self.q_dim * self.dim);
        dev.matvec(&qn, qe, "xn", "q", self.q_dim, self.dim)?;
        // qwen35 packs [q | gate] interleaved per head: 2 * head_dim rows/head.
        let hd = self.head_dim;
        let qonly = self.n_heads * hd;
        let qraw = dev.to_host(dev.buf("q")?, qe)?;
        let mut qv = vec![0f32; qonly];
        let mut gv = vec![0f32; qonly];
        for h in 0..self.n_heads {
            let base = h * hd * 2;
            qv[h * hd..(h + 1) * hd].copy_from_slice(&qraw[base..base + hd]);
            gv[h * hd..(h + 1) * hd].copy_from_slice(&qraw[base + hd..base + hd * 2]);
        }
        dev.host_to(dev.buf("q_attn")?, &qv)?;
        dev.host_to(dev.buf("gate_attn")?, &gv)?;
        let kn = self.ln(l, "attn_k.weight");
        let ke = self.model.reader().find_tensor(&kn).map(|i| i.num_elements() as usize).unwrap_or(self.kv_dim * self.dim);
        dev.matvec(&kn, ke, "xn", "k", self.kv_dim, self.dim)?;
        let vn = self.ln(l, "attn_v.weight");
        dev.matvec(&vn, ke, "xn", "v", self.kv_dim, self.dim)?;
        // Per-head Q/K norms (weight length == head_dim, repeated per head).
        for (vec, heads, dim) in [("q_attn", self.n_heads, self.head_dim), ("k", self.n_kv, self.head_dim)] {
            let role = if vec == "q" { "attn_q_norm.weight" } else { "attn_k_norm.weight" };
            let n = self.ln(l, role);
            if self.has(&n) {
                let qh = dev.to_host(dev.buf(vec)?, heads * dim)?;
                let w = dev.dev_f32(&n)?.clone();
                let wv = dev.to_host(&w, dim)?;
                let mut out = vec![0f32; heads * dim];
                for h in 0..heads {
                    let row = &qh[h * dim..(h + 1) * dim];
                    let ss: f32 = row.iter().map(|v| v * v).sum();
                    let inv = 1.0 / (ss / dim as f32 + self.eps).sqrt();
                    for d in 0..dim {
                        out[h * dim + d] = row[d] * inv * wv[d];
                    }
                }
                dev.host_to(dev.buf(vec)?, &out)?;
            }
        }
        let qb = dev.buf("q_attn")?.clone();
        let kb = dev.buf("k")?.clone();
        let rd = self.rope_dim.max(64) as u32;
        dev.backend.v2_rope_head_f32(&qb, 0, self.head_dim as u32, rd, self.n_heads as u32, pos as u32, self.theta, 1)?;
        dev.backend.v2_rope_head_f32(&kb, 0, self.head_dim as u32, rd, self.n_kv as u32, pos as u32, self.theta, 1)?;
        let cache_k = dev.kv[l].0.clone();
        let cache_v = dev.kv[l].1.clone();
        dev.backend.copy_d2d_offset(&kb, 0, &cache_k, pos * self.kv_dim * 4, self.kv_dim * 4)?;
        let vb = dev.buf("v")?.clone();
        dev.backend.copy_d2d_offset(&vb, 0, &cache_v, pos * self.kv_dim * 4, self.kv_dim * 4)?;
        let table = dev.table.clone().ok_or_else(|| anyhow!("no page table"))?;
        dev.backend.paged_attention_f32(
            &qb, &cache_k, &cache_v, &table,
            dev.buf("attn")?, 1, self.kv_dim, self.head_dim, self.n_heads, self.n_kv, pos,
        )?;
        let gb = dev.buf("gate_attn")?.clone();
        dev.backend.v2_sigmoid_f32(&gb, &gb, qonly)?;
        let attn = dev.buf("attn")?.clone();
        dev.backend.v2_mul_f32(&attn, &gb, &attn, qonly)?;
        let on = self.ln(l, "attn_output.weight");
        let oe = self.model.reader().find_tensor(&on).map(|i| i.num_elements() as usize).unwrap_or(self.dim * qonly);
        dev.matvec(&on, oe, "attn", "proj", self.dim, qonly)?;
        dev.add("x", "proj", "x2", self.dim)?;
        self.swap(dev)?;
        Ok(())
    }

    /// Qwen3.5 Gated Delta Net layer (recurrent, every non-4th layer).
    fn gdn(&mut self, dev: &mut Dev, l: usize) -> Result<()> {
        dev.norm(&self.ln(l, "attn_norm.weight"), "x", "xn", self.dim, self.eps)?;
        let qkv = self.ln(l, "attn_qkv.weight");
        let qe = self.model.reader().find_tensor(&qkv).map(|i| i.num_elements() as usize).unwrap_or(self.dim * self.ssm.inner * 2);
        dev.matvec(&qkv, qe, "xn", "qkv", qe / self.dim, self.dim)?;
        let channels = qe / self.dim;

        // depthwise causal conv over (history || current token)
        let hist = dev.gdn_c[l].clone();
        let conv_in = dev.buf("conv_in")?.clone();
        dev.backend.copy_d2d_offset(&hist, 0, &conv_in, 0, (self.ssm.conv - 1) * channels * 4)?;
        let qkv_b = dev.buf("qkv")?.clone();
        dev.backend.copy_d2d_offset(&qkv_b, 0, &conv_in, (self.ssm.conv - 1) * channels * 4, channels * 4)?;
        let cw_name = self.ln(l, "ssm_conv1d.weight");
        let cw = dev.w16(&cw_name, self.ssm.conv * channels)?;
        let conv_out = dev.buf("conv_out")?.clone();
        dev.backend.v2_ssm_conv_f32(&conv_in, &cw, &conv_out, channels as u32, self.ssm.conv as u32, 1)?;
        dev.backend.v2_silu_f32(&conv_out, &conv_out, channels)?;
        // shift history: rows 1..conv of conv_in
        dev.backend.copy_d2d_offset(&conv_in, channels * 4, &hist, 0, (self.ssm.conv - 1) * channels * 4)?;

        let q_channels = self.ssm.group * self.ssm.state;
        let v_channels = self.ssm.dt_rank * self.ssm.state;
        let qv = conv_out.view(0, q_channels * 4).map_err(|e| anyhow!(e))?;
        let kv = conv_out.view(q_channels * 4, q_channels * 4).map_err(|e| anyhow!(e))?;
        let vv = conv_out.view(2 * q_channels * 4, v_channels * 4).map_err(|e| anyhow!(e))?;
        let qn = dev.buf("q_norm")?.clone();
        let kn = dev.buf("k_norm")?.clone();
        dev.backend.v2_l2norm_f32(&qv, &qn, self.ssm.state as u32, self.ssm.group as u32, self.eps)?;
        dev.backend.v2_l2norm_f32(&kv, &kn, self.ssm.state as u32, self.ssm.group as u32, self.eps)?;

        let bn = self.ln(l, "ssm_beta.weight");
        dev.matvec(&bn, self.dim * self.ssm.dt_rank, "xn", "ssm_beta", self.ssm.dt_rank, self.dim)?;
        let bb = dev.buf("ssm_beta")?.clone();
        dev.backend.v2_sigmoid_f32(&bb, &bb, self.ssm.dt_rank)?;
        let an = self.ln(l, "ssm_alpha.weight");
        dev.matvec(&an, self.dim * self.ssm.dt_rank, "xn", "ssm_alpha", self.ssm.dt_rank, self.dim)?;
        let dt = self.ln(l, "ssm_dt.bias");
        let dt_w = dev.dev_f32(&dt)?.clone();
        let dt_v = dev.to_host(&dt_w, self.ssm.dt_rank)?;
        let alpha = dev.to_host(dev.buf("ssm_alpha")?, self.ssm.dt_rank)?;
        let biased: Vec<f32> = alpha.iter().zip(&dt_v).map(|(a, d)| a + d).collect();
        let ab = dev.buf("ssm_alpha")?.clone();
        dev.host_to(&ab, &biased)?;
        dev.backend.v2_softplus_f32(&ab, &ab, self.ssm.dt_rank)?;
        let a_name = self.ln(l, "ssm_a");
        let a_w = dev.dev_f32(&a_name)?.clone();
        let a_v = dev.to_host(&a_w, self.ssm.dt_rank)?;
        let g: Vec<f32> = dev.to_host(&ab, self.ssm.dt_rank)?.iter().zip(&a_v).map(|(x, a)| x * a).collect();
        let gb = dev.buf("ssm_g")?.clone();
        dev.host_to(&gb, &g)?;

        let state = dev.gdn_s[l].clone();
        let out = dev.buf("gdn_in")?.clone();
        dev.backend.v2_gdn_f32(
            &qn, &kn, &vv, &gb, &bb, &state, &out, &state,
            self.ssm.state as u32, self.ssm.group as u32, self.ssm.dt_rank as u32,
            false, 1,
        )?;
        let z = self.ln(l, "attn_gate.weight");
        let ze = self.model.reader().find_tensor(&z).map(|i| i.num_elements() as usize).unwrap_or(self.dim * v_channels);
        dev.matvec(&z, ze, "xn", "z", v_channels, self.dim)?;
        let sn = self.ln(l, "ssm_norm.weight");
        let snw = dev.dev_f32(&sn)?.clone();
        let zb = dev.buf("z")?.clone();
        let gz = dev.buf("gate_z")?.clone();
        dev.backend.v2_norm_gated_heads(&out, &snw, &zb, &gz, self.ssm.state as u32, self.ssm.dt_rank as u32, self.eps)?;
        let so = self.ln(l, "ssm_out.weight");
        let soe = self.model.reader().find_tensor(&so).map(|i| i.num_elements() as usize).unwrap_or(self.dim * v_channels);
        dev.matvec(&so, soe, "gate_z", "proj", self.dim, v_channels)?;
        dev.add("x", "proj", "x2", self.dim)?;
        self.swap(dev)
    }

    /// MoE FFN for qwen35moe (same tensor layout as DeepSeek experts).
    fn moe(&mut self, dev: &mut Dev, l: usize) -> Result<()> {
        self.moe_ffn(dev, l)
    }
}
