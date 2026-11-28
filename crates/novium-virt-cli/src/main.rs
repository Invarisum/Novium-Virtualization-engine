//! `nve` CLI: mesh demo, generation, and HTTP serving.
mod bench;
mod feature_check;
mod overlap;

use anyhow::{anyhow, Result};
use novium_virt_core::edge::EdgeProfile;
use novium_virt_core::{Affinity, Arch, DeviceMesh, DeviceSpec, PhaseSpec, Workload};
use novium_virt_llm::engine::gpu_inference::GpuInferenceEngine;
use novium_virt_llm::engine::speculative::SpeculativeConfig;
use novium_virt_llm::model::gguf::TokenizerSpec;
use novium_virt_llm::model::Model;
use novium_virt_llm::tokenize::Tokenizer;
use novium_virt_llm::{BatchConfig, BatchEngine, InferenceEngine};
use novium_virt_runtime::Runtime;
use std::sync::Arc;

fn demo_mesh() -> DeviceMesh {
    DeviceMesh::new(vec![
        DeviceSpec {
            id: "x86-gpu0".into(),
            arch: Arch::CudaGpu,
            tflops: 120.0,
            vram_mb: 24576,
            mem_bw_mbps: 900_000.0,
            latency_us: 8.0,
            numa_node: 0,
            pcie_addr: Some("0000:01:00.0".into()),
            network_group: 0,
            load_factor: 0.0,
            supports_same_network_comm: true,
        },
        DeviceSpec {
            id: "x86-cpu0".into(),
            arch: Arch::X86_64,
            tflops: 3.0,
            vram_mb: 65536,
            mem_bw_mbps: 200_000.0,
            latency_us: 2.0,
            numa_node: 0,
            pcie_addr: None,
            network_group: 0,
            load_factor: 0.0,
            supports_same_network_comm: true,
        },
        DeviceSpec {
            id: "edge-npu0".into(),
            arch: Arch::EdgeNpu,
            tflops: 15.0,
            vram_mb: 8192,
            mem_bw_mbps: 150_000.0,
            latency_us: 0.8,
            numa_node: 0,
            pcie_addr: Some("0000:02:00.0".into()),
            network_group: 0,
            load_factor: 0.0,
            supports_same_network_comm: true,
        },
        DeviceSpec {
            id: "riscv-asic0".into(),
            arch: Arch::CustomAsic,
            tflops: 80.0,
            vram_mb: 16384,
            mem_bw_mbps: 600_000.0,
            latency_us: 5.0,
            numa_node: 1,
            pcie_addr: Some("0000:03:00.0".into()),
            network_group: 0,
            load_factor: 0.0,
            supports_same_network_comm: true,
        },
    ])
}

fn demo_workload() -> Workload {
    Workload {
        name: "llm-7b".into(),
        phases: vec![
            PhaseSpec {
                name: "prefill".into(),
                flops: 2.5e12,
                bytes: 512 << 20,
                affinity: Affinity::MaxFlops,
            },
            PhaseSpec {
                name: "decode".into(),
                flops: 5.0e10,
                bytes: 64 << 20,
                affinity: Affinity::MinLatency,
            },
        ],
    }
}

fn arg(args: &[String], flag: &str, default: &str) -> String {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| default.to_string())
}

fn optional(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn flag_bool(args: &[String], on: &str, off: &str) -> Option<bool> {
    if args.iter().any(|a| a == on) {
        Some(true)
    } else if args.iter().any(|a| a == off) {
        Some(false)
    } else {
        None
    }
}

fn load_engine(
    path: &str,
    tiered: bool,
    ram_mb: u64,
    edge: Option<EdgeProfile>,
) -> Result<InferenceEngine> {
    let model = if tiered {
        Model::open_tiered(path, ram_mb.saturating_mul(1 << 20), 2)?
    } else {
        Model::load(path)?
    };
    let tokenizer = match TokenizerSpec::from_metadata(model.metadata()) {
        Ok(spec) => Tokenizer::from_spec(&spec)?,
        Err(_) => Tokenizer::new(
            (0..model.config().vocab_size)
                .map(|i| format!("<{}>", i))
                .collect(),
            vec![0.0; model.config().vocab_size],
            0,
            1,
        ),
    };
    let (kv_blocks, kv_block_bytes) = match &edge {
        Some(p) => (p.kv_blocks, p.kv_block_bytes),
        None => (4096, 0),
    };
    let mut engine = InferenceEngine::new(model, tokenizer, kv_blocks, kv_block_bytes);
    if let Some(p) = edge {
        engine.tensor_parallel = p.tensor_parallel;
        engine.set_kv_quantized(p.quantize_kv)?;
    }
    Ok(engine)
}

/// Run the full transformer on an NVIDIA GPU (no CPU fallback).
fn run_gpu_inference(path: &str, prompt: &str, max_tokens: usize, spec: bool, context_tokens: usize) -> Result<()> {
    let model = Model::load(path)?;
    let tokenizer = match TokenizerSpec::from_metadata(model.metadata()) {
        Ok(spec) => Tokenizer::from_spec(&spec)?,
        Err(_) => Tokenizer::new(
            (0..model.config().vocab_size)
                .map(|i| format!("<{}>", i))
                .collect(),
            vec![0.0; model.config().vocab_size],
            0,
            1,
        ),
    };
    // --context-tokens builds the prompt as token IDs with the model's own
    // tokenizer. Repeating text and re-encoding loses tokens to cross-unit
    // merges, so build ids directly and truncate to the exact length.
    let tokens = if context_tokens > 0 {
        let unit = "The capital of France is Paris.\n";
        let unit_ids = tokenizer.encode(unit);
        anyhow::ensure!(!unit_ids.is_empty(), "tokenizer produced no tokens for unit");
        let mut ids = Vec::with_capacity(context_tokens);
        while ids.len() < context_tokens {
            ids.extend_from_slice(&unit_ids);
        }
        ids.truncate(context_tokens);
        println!("prompt_tokens={} (synthesized)", ids.len());
        ids
    } else {
        let ids = tokenizer.encode(prompt);
        println!("prompt_tokens={} prompt_bytes={}", ids.len(), prompt.len());
        ids
    };
    let mut gpu = GpuInferenceEngine::new(&model)?;
    let out = if spec {
        let gamma: usize = std::env::var("NVE_GPU_SPEC_GAMMA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        gpu.generate_speculative(&tokens, max_tokens, gamma)?
    } else {
        gpu.generate_greedy(&tokens, max_tokens)?
    };
    println!("{}", tokenizer.decode(&out));
    Ok(())
}

/// v2 path: DeepSeek MLA/MoE and Qwen3.5 hybrid GDN, optional 2-GPU model
/// parallel. Enabled with `--gpu-v2` on `generate`.
fn run_gpu_v2(path: &str, prompt: &str, max_tokens: usize, context_tokens: usize, gpus: usize) -> Result<()> {
    use novium_virt_llm::engine::gpu_v2::GpuV2Engine;
    let model = Model::load(path)?;
    let tokenizer = match TokenizerSpec::from_metadata(model.metadata()) {
        Ok(spec) => Tokenizer::from_spec(&spec)?,
        Err(_) => Tokenizer::new(
            (0..model.config().vocab_size).map(|i| format!("<{}>", i)).collect(),
            vec![0.0; model.config().vocab_size], 0, 1,
        ),
    };
    let tokens = if context_tokens > 0 {
        let unit_ids = tokenizer.encode("The capital of France is Paris.\n");
        anyhow::ensure!(!unit_ids.is_empty(), "empty tokenizer unit");
        let mut ids = Vec::with_capacity(context_tokens);
        while ids.len() < context_tokens { ids.extend_from_slice(&unit_ids); }
        ids.truncate(context_tokens);
        ids
    } else {
        tokenizer.encode(prompt)
    };
    println!("prompt_tokens={} gpus={gpus}", tokens.len());
    let mut gpu = GpuV2Engine::new(&model, gpus)?;
    println!("v2 device={} layers={}", gpu.device_name(), gpu.config().num_layers);
    let out = gpu.generate(&tokens, max_tokens)?;
    println!("{}", tokenizer.decode(&out));
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    let args: Vec<String> = std::env::args().collect();
    let cmd = args
        .iter()
        .skip(1)
        .find(|a| !a.starts_with('-'))
        .cloned()
        .unwrap_or_else(|| "run".into());

    match cmd.as_str() {
        "mesh" => {
            for d in &demo_mesh().devices {
                println!(
                    "{:12} {:?} {:6.1} TFLOPS {:8.0} MB/s pcie={:?}",
                    d.id, d.arch, d.tflops, d.mem_bw_mbps, d.pcie_addr
                );
            }
            for info in novium_virt_gpu::enumerate_devices() {
                let kind = if novium_virt_gpu::is_integrated(&info.device_name) {
                    "iGPU"
                } else {
                    "GPU"
                };
                println!(
                    "{:<24} {:<4} {:?} mem={} bytes",
                    info.device_name, kind, info.backend_type, info.total_memory
                );
            }
        }
        "dump-logits" => {
            let model_path = arg(&args, "--model", "");
            let text = arg(&args, "--text", "The capital of France is");
            let out = arg(&args, "--out", "ours.f32");
            let mut engine = load_engine(&model_path, false, 2048, None)?;
            let ids = engine.tokenizer.encode(&text);
            let hidden = engine.prefill(&ids)?;
            let logits = engine.logits(&hidden);
            let mut bytes = Vec::with_capacity(logits.len() * 4);
            for v in &logits {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(&out, bytes)?;
            println!("wrote {} logits to {}", logits.len(), out);
        }
        "logits" => {
            let model_path = arg(&args, "--model", "");
            let text = arg(&args, "--text", "The capital of France is");
            let mut engine = load_engine(&model_path, false, 2048, None)?;
            let ids = engine.tokenizer.encode(&text);
            let hidden = engine.prefill(&ids)?;
            let logits = engine.logits(&hidden);
            let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for &(id, score) in top.iter().take(12) {
                println!(
                    "{id:6} {:12.4} {:?}",
                    score,
                    engine.tokenizer.decode(&[id as u32])
                );
            }
            let probe: usize = arg(&args, "--token", "0").parse()?;
            if let Some((rank, (_, score))) =
                top.iter().enumerate().find(|(_, (id, _))| *id == probe)
            {
                println!("probe {probe}: rank {rank} score {score:.4}");
            }
        }
        "hidden" => {
            let model_path = arg(&args, "--model", "");
            let text = arg(&args, "--text", "The");
            let mut engine = load_engine(&model_path, false, 2048, None)?;
            let ids = engine.tokenizer.encode(&text);
            let h = engine.prefill(&ids)?;
            println!("hidden0..8 {:?}", &h[..8.min(h.len())]);
            let out = arg(&args, "--out", "ref/ours_hidden.f32");
            let mut bytes = Vec::with_capacity(h.len() * 4);
            for v in &h {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(out, bytes)?;
        }
        "layers" => {
            let model_path = arg(&args, "--model", "");
            let token: u32 = arg(&args, "--token", "785").parse()?;
            let model = novium_virt_llm::Model::load(&model_path)?;
            let layers = model.config().num_layers;
            let spec =
                novium_virt_llm::model::gguf::TokenizerSpec::from_metadata(model.metadata())?;
            let tok = novium_virt_llm::tokenize::Tokenizer::from_spec(&spec)?;
            let mut engine = novium_virt_llm::InferenceEngine::new(model, tok, 64, 0);
            let mut h = engine.embed(token);
            for l in 0..layers {
                let rid = 100 + l as u64;
                h = engine.forward_range(&h, token, 0, rid, l, l + 1)?;
                println!("{} {:?}", l, &h[..4.min(h.len())]);
                let _ = engine.kv_store.free_request(rid);
            }
        }
        "overlap" => {
            let model_path = arg(&args, "--model", "");
            if model_path.is_empty() {
                return Err(anyhow!("--model <file.gguf> required"));
            }
            let prefill: usize = arg(&args, "--prefill-tokens", "256").parse()?;
            let decode: usize = arg(&args, "--decode-tokens", "8").parse()?;
            overlap::run(&model_path, prefill, decode)?;
        }
        "spec-bench" => {
            let target = arg(&args, "--model", "");
            let draft = arg(&args, "--draft", "");
            if target.is_empty() || draft.is_empty() {
                return Err(anyhow!("spec-bench requires --model and --draft"));
            }
            let prompt = arg(&args, "--prompt", "The capital of France is");
            let decode: usize = arg(&args, "--decode-tokens", "32").parse()?;
            let gamma: usize = arg(&args, "--gamma", "4").parse()?;
            let runs: usize = arg(&args, "--runs", "2").parse()?;
            let batched = !args.iter().any(|a| a == "--sequential");
            let ngram = args.iter().any(|a| a == "--ngram");
            bench::spec_bench(
                &target, &draft, &prompt, decode, gamma, runs, batched, ngram,
            )?;
        }
        "bench" => {
            let model_path = arg(&args, "--model", "");
            if model_path.is_empty() {
                return Err(anyhow!("--model <file.gguf> required"));
            }
            let prompt = arg(&args, "--prompt", "The capital of France is");
            let prefill: usize = arg(&args, "--prefill-tokens", "64").parse()?;
            let decode: usize = arg(&args, "--decode-tokens", "32").parse()?;
            let runs: usize = arg(&args, "--runs", "3").parse()?;
            let compare = args.iter().any(|a| a == "--compare");
            if args.iter().any(|a| a == "--gpu-inference") {
                let context: usize = arg(&args, "--context-tokens", "0").parse()?;
                let context = if context > 0 { context } else { prefill };
                let gpus: usize = arg(&args, "--gpus", "1").parse()?;
                return bench::gpu_run(&model_path, &prompt, context, decode, runs, gpus);
            }
            bench::run(&model_path, &prompt, prefill, decode, runs, compare)?;
        }
        "speed-check" => {
            let model_path = arg(&args, "--model", "Qwen3-0.6B-IQ4_NL.gguf");
            let threads: usize = arg(&args, "--threads", "6").parse()?;
            let runs: usize = arg(&args, "--runs", "5").parse()?;
            bench::speed_check(&model_path, threads, runs, &args)?;
        }
        "control" => {
            let model_path = arg(&args, "--model", "");
            if model_path.is_empty() {
                return Err(anyhow!("--model <file.gguf> required"));
            }
            let mut engine = load_engine(&model_path, false, 2048, None)?;
            let control = novium_virt_serve::EngineControl {
                temperature: optional(&args, "--temperature")
                    .map(|s| s.parse())
                    .transpose()?,
                kv_quantized: flag_bool(&args, "--kv-quant", "--no-kv-quant"),
                fused_qkv: flag_bool(&args, "--fused-qkv", "--no-fused-qkv"),
                fusion_enabled: flag_bool(&args, "--fusion", "--no-fusion"),
                gpu_attention: flag_bool(&args, "--gpu-attention", ""),
                tensor_parallel: optional(&args, "--tensor-parallel")
                    .map(|s| s.parse())
                    .transpose()?,
                cpu_priority: optional(&args, "--cpu-priority")
                    .map(|s| s.parse())
                    .transpose()?,
                max_tokens: optional(&args, "--max-tokens")
                    .map(|s| s.parse())
                    .transpose()?,
                attention_window: optional(&args, "--attn-window")
                    .map(|s| s.parse())
                    .transpose()?,
                compact_budget_tokens: optional(&args, "--compact-budget")
                    .map(|s| s.parse())
                    .transpose()?,
                compact_keep_first: optional(&args, "--compact-keep-first")
                    .map(|s| s.parse())
                    .transpose()?,
                compact_keep_recent: optional(&args, "--compact-keep-recent")
                    .map(|s| s.parse())
                    .transpose()?,
                compact_trigger_ratio: optional(&args, "--compact-trigger-ratio")
                    .map(|s| s.parse())
                    .transpose()?,
                compact_score_decay: optional(&args, "--compact-score-decay")
                    .map(|s| s.parse())
                    .transpose()?,
                speculative: None,
            };
            engine.apply_control(&control)?;
            println!(
                "control: temperature={} kv_quantized={} fused_qkv={} fusion={} tensor_parallel={} cpu_priority={}",
                engine.params.temperature,
                engine.kv_quantized,
                engine.fused_qkv,
                engine.fusion_enabled,
                engine.tensor_parallel,
                engine.cpu_priority,
            );
        }
        "feature-check" => {
            let model_path = arg(&args, "--model", "");
            if model_path.is_empty() {
                return Err(anyhow!("--model <file.gguf> required"));
            }
            let prompt = arg(&args, "--prompt", "The capital of France is");
            let filter = arg(&args, "--filter", "");
            feature_check::run(&model_path, &prompt, &filter)?;
        }
        "batch-check" => {
            let model_path = arg(&args, "--model", "");
            let text = arg(&args, "--text", "The capital of France is");
            let mut engine = load_engine(&model_path, false, 2048, None)?;
            engine.params.temperature = 0.0;
            let ids = engine.tokenizer.encode(&text);
            let hid = engine.prefill(&ids)?;
            let l0 = engine.logits(&hid);
            let t0 = l0
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            let h1 = engine.forward_transformer(t0, ids.len(), engine.req_id)?;
            let l1 = engine.logits(&h1);
            let t1 = l1
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            println!("sequential t0={} t1={}", t0, t1);

            let mut eng2 = load_engine(&model_path, false, 2048, None)?;
            eng2.params.temperature = 0.0;
            let _ = eng2.prefill(&ids)?;
            let mut items = vec![novium_virt_llm::engine::DecodeItem {
                req_id: eng2.req_id,
                token: t0,
                pos: ids.len(),
                history: ids.clone(),
                params: eng2.params.clone(),
                guided: None,
                hidden_out: None,
                hidden_index: 0,
            }];
            let out = eng2.decode_batch(&mut items)?;
            println!("batch     t0={} t1={}", t0, out[0]);

            let w = engine
                .model
                .tensor_f32("blk.0.attn_q.weight")
                .ok_or_else(|| anyhow!("missing blk.0.attn_q.weight"))?
                .into_owned();
            let xv = vec![0.5f32; 1024];
            let a = novium_virt_llm::graph::attention::matvec(&xv, &w, 1024, 2048);
            let mut b = vec![0.0f32; 2048];
            novium_virt_llm::graph::attention::linear_batch(&xv, &w, &mut b, 1, 1024, 2048, 0);
            let md = a
                .iter()
                .zip(&b)
                .map(|(p, q)| (p - q).abs())
                .fold(0.0f32, f32::max);
            println!(
                "linear_batch vs matvec maxdiff={} a0={} b0={}",
                md, a[0], b[0]
            );
        }
        "kv" => {
            let model_path = arg(&args, "--model", "");
            let text = arg(&args, "--text", "The capital");
            let layer: usize = arg(&args, "--layer", "0").parse()?;
            let mut engine = load_engine(&model_path, false, 2048, None)?;
            let ids = engine.tokenizer.encode(&text);
            let cfg = engine.model.config().clone();
            let kv_dim = cfg.num_kv_heads * cfg.head_dim;
            let rid = 77u64;
            for (pos, &token) in ids.iter().enumerate() {
                let h = engine.embed(token);
                let _ = engine.forward_range(&h, token, pos, rid, layer, layer + 1)?;
                if let Some((k, v)) = engine.kv_store.get_kv_f32(rid, layer, pos, kv_dim) {
                    for (name, vals) in [("k", &k), ("v", &v)] {
                        let mut bytes = Vec::with_capacity(vals.len() * 4);
                        for x in vals {
                            bytes.extend_from_slice(&x.to_le_bytes());
                        }
                        let _ =
                            std::fs::write(format!("ref/kv_{}_{}_{}.f32", pos, layer, name), bytes);
                    }
                    println!(
                        "kv pos{} layer{} k0..8 {:?} v0..8 {:?}",
                        pos,
                        layer,
                        &k[..8],
                        &v[..8]
                    );
                }
            }
        }
        "seq" => {
            let model_path = arg(&args, "--model", "");
            let text = arg(&args, "--text", "The capital");
            let layer: usize = arg(&args, "--layer", "0").parse()?;
            let mut engine = load_engine(&model_path, false, 2048, None)?;
            engine.debug_layer = Some(layer);
            let ids = engine.tokenizer.encode(&text);
            let layers = engine.model.config().num_layers;
            let rid = 77u64;
            for (pos, &token) in ids.iter().enumerate() {
                let mut h = engine.embed(token);
                for l in 0..layers {
                    engine.debug_trace.clear();
                    h = engine.forward_range(&h, token, pos, rid, l, l + 1)?;
                    if l == layer {
                        if let Some((_, vals)) =
                            engine.debug_trace.iter().find(|(n, _)| n == "attn")
                        {
                            let mut bytes = Vec::with_capacity(vals.len() * 4);
                            for v in vals {
                                bytes.extend_from_slice(&v.to_le_bytes());
                            }
                            let _ =
                                std::fs::write(format!("ref/seq_attn_{}_{}.f32", pos, l), bytes);
                        }
                        for (name, vals) in &engine.debug_trace {
                            println!(
                                "pos{} layer{} {} 0..8 {:?}",
                                pos,
                                l,
                                name,
                                &vals[..8.min(vals.len())]
                            );
                        }
                        println!("pos{} layer{} out 0..8 {:?}", pos, l, &h[..8.min(h.len())]);
                    }
                }
            }
        }
        "probe" => {
            let model_path = arg(&args, "--model", "");
            let layer: usize = arg(&args, "--layer", "0").parse()?;
            let token: u32 = arg(&args, "--token", "785").parse()?;
            let model = novium_virt_llm::Model::load(&model_path)?;
            let cfg = model.config().clone();
            let dim = cfg.embedding_dim;
            let e = match model.tensor_f32("token_embd.weight") {
                Some(t) => {
                    let start = token as usize * dim;
                    t[start..(start + dim).min(t.len())].to_vec()
                }
                None => vec![0.0; dim],
            };
            let norm = match model.tensor_f32(&format!("blk.{}.attn_norm.weight", layer)) {
                Some(w) => w[..dim.min(w.len())].to_vec(),
                None => vec![1.0; dim],
            };
            let xn = novium_virt_llm::graph::rms_norm(&e, &norm, cfg.rms_norm_eps);
            let w = model
                .tensor_f32(&format!("blk.{}.attn_q.weight", layer))
                .ok_or_else(|| anyhow!("missing q weight for layer {layer}"))?
                .into_owned();
            let out_dim = cfg.num_heads * cfg.head_dim;
            let q = novium_virt_llm::graph::attention::matvec(&xn, &w, dim, out_dim);
            println!("x0..8 {:?}", &xn[..8]);
            println!("q0..8 {:?}", &q[..8]);
            let spec =
                novium_virt_llm::model::gguf::TokenizerSpec::from_metadata(model.metadata())?;
            let tok = novium_virt_llm::tokenize::Tokenizer::from_spec(&spec)?;
            let mut engine = novium_virt_llm::InferenceEngine::new(model, tok, 64, 0);
            engine.debug_layer = Some(layer);
            let h = engine.embed(token);
            let out = engine.forward_range(&h, token, 0, 77, layer, layer + 1)?;
            println!("layer{} out0..8 {:?}", layer, &out[..8.min(out.len())]);
            for (name, vals) in &engine.debug_trace {
                println!("{name} 0..8 {:?}", &vals[..8.min(vals.len())]);
            }
        }
        "model-info" => {
            let model_path = arg(&args, "--model", "");
            let model = novium_virt_llm::Model::open_tiered(&model_path, 0, 0)?;
            println!("{:#?}", model.config());
        }
        "tokens" => {
            let model_path = arg(&args, "--model", "");
            let text = arg(&args, "--text", "The capital of France is");
            let model = novium_virt_llm::Model::open_tiered(&model_path, 0, 0)?;
            let spec =
                novium_virt_llm::model::gguf::TokenizerSpec::from_metadata(model.metadata())?;
            let tok = novium_virt_llm::tokenize::Tokenizer::from_spec(&spec)?;
            let ids_arg = arg(&args, "--ids", "");
            if ids_arg.is_empty() {
                let ids = tok.encode(&text);
                println!("ids: {:?}", ids);
                println!("roundtrip: {:?}", tok.decode(&ids));
            } else {
                let ids: Vec<u32> = ids_arg
                    .split(',')
                    .filter_map(|s| s.trim().parse().ok())
                    .collect();
                println!("decoded: {:?}", tok.decode(&ids));
            }
        }
        "fuse" => {
            let policy = match arg(&args, "--policy", "balanced").to_lowercase().as_str() {
                "latency" => novium_device_fusion::FusionPolicy::Latency,
                "throughput" => novium_device_fusion::FusionPolicy::Throughput,
                "power" => novium_device_fusion::FusionPolicy::Power,
                "memory" => novium_device_fusion::FusionPolicy::Memory,
                "thermal" => novium_device_fusion::FusionPolicy::Thermal,
                _ => novium_device_fusion::FusionPolicy::Balanced,
            };
            let tokens: usize = arg(&args, "--tokens", "4096").parse()?;
            let kv_mib: u64 = arg(&args, "--kv-mib", "1024").parse()?;
            let mut session = novium_device_fusion::fused_from_mesh(
                &demo_mesh(),
                policy,
                tokens,
                kv_mib.saturating_mul(1 << 20),
            )?;
            println!("{}", session.plan.describe());
            for p in &session.plan.placements {
                println!(
                    "  {:10} -> {:12} shards={} offload={} B reason={}",
                    format!("{:?}", p.role),
                    p.member_id,
                    p.shards,
                    p.offload_mem_bytes,
                    p.reason
                );
            }
            println!("stats: {:?}", session.stats());

            let manager = novium_transport::TransportManager::from_env();
            for link in manager.links() {
                println!(
                    "  link {:8} {:24} {:.1} Gbps {:.0} us {}",
                    link.profile.kind,
                    link.profile.name,
                    link.profile.bandwidth_gbps,
                    link.profile.latency_us,
                    link.addr
                );
            }
            let req = novium_device_fusion::WeightRequest {
                tensor_name: "blk.0.attn_q.weight".into(),
                bytes: 64 << 20,
                compute_flops: 2e9,
                quant_bits: 8,
                reusable: true,
            };
            let routes = session.route_weights_transport(&[req], manager.links())?;
            for r in routes {
                println!(
                    "  route {:18} -> {:12} via {:?} {:.2} ms ({})",
                    r.tensor, r.target_member_id, r.link_kind, r.estimated_ms, r.reason
                );
            }
            println!("router: {:?}", session.router_stats());
        }
        "info" => {
            println!("{}", novium_virt_build_info::display());
            println!("{:#?}", novium_virt_build_info::BUILD_INFO);
        }
        "compile" => {
            // NVE-unique: compile a plain workload TOML into a costed slice DAG.
            let path = arg(&args, "--workload", "examples/llm_slice.toml");
            let text = std::fs::read_to_string(&path)?;
            let workload = novium_slice_compiler::WorkloadDecl::from_toml(&text)?;
            let dag = novium_slice_compiler::compile(
                &workload,
                &demo_mesh(),
                &novium_slice_compiler::PlacementPolicy::default(),
            )?;
            println!(
                "workload: {}  critical path: {:.2} ms",
                workload.name,
                dag.total_ms()
            );
            for n in &dag.nodes {
                println!(
                    "  {:10} -> {:12} shard {} {:.2} ms migrate={:?}",
                    n.phase, n.device_id, n.shard, n.expect_ms, n.migrate_from
                );
            }
            for hint in novium_slice_compiler::autotune_hints(
                &dag,
                &novium_slice_compiler::PlacementPolicy::default(),
            ) {
                println!("  hint: {} = {} ({})", hint.target, hint.value, hint.reason);
            }
        }
        "generate" => {
            let model_path = arg(&args, "--model", "");
            if model_path.is_empty() {
                return Err(anyhow!("--model <file.gguf> required"));
            }
            let prompt = arg(&args, "--prompt", "Hello");
            let max_tokens: usize = arg(&args, "--max-tokens", "64").parse()?;
            if args.iter().any(|a| a == "--gpu-inference") {
                let spec = args.iter().any(|a| a == "--gpu-spec")
                    || std::env::var_os("NVE_GPU_SPEC").is_some();
                let context_tokens: usize = arg(&args, "--context-tokens", "0").parse()?;
                if args.iter().any(|a| a == "--gpu-v2") {
                    let gpus: usize = arg(&args, "--gpus", "1").parse()?;
                    return run_gpu_v2(&model_path, &prompt, max_tokens, context_tokens, gpus);
                }
                return run_gpu_inference(&model_path, &prompt, max_tokens, spec, context_tokens);
            }
            let temperature: f32 = arg(&args, "--temperature", "0.8").parse()?;
            let edge = if args.iter().any(|a| a == "--edge") {
                Some(EdgeProfile::default())
            } else {
                None
            };
            let mut engine = load_engine(
                &model_path,
                args.iter().any(|a| a == "--tiered"),
                arg(&args, "--ram-cache-mb", "2048").parse()?,
                edge,
            )?;
            engine.params.temperature = temperature;
            if let Some(budget) = optional(&args, "--compact-budget") {
                let control = novium_virt_serve::EngineControl {
                    compact_budget_tokens: Some(budget.parse()?),
                    compact_keep_first: optional(&args, "--compact-keep-first")
                        .map(|s| s.parse())
                        .transpose()?,
                    compact_keep_recent: optional(&args, "--compact-keep-recent")
                        .map(|s| s.parse())
                        .transpose()?,
                    ..Default::default()
                };
                engine.apply_control(&control)?;
            }
            // Extended samplers (KoboldCpp / Aphrodite-style).
            let dry = arg(&args, "--dry-multiplier", "0")
                .parse::<f32>()
                .unwrap_or(0.0);
            engine.params.dry_multiplier = dry;
            engine.params.dry_penalty_last_n = if dry > 0.0 { 256 } else { 0 };
            engine.params.xtc_probability =
                arg(&args, "--xtc-probability", "0").parse().unwrap_or(0.0);
            engine.params.xtc_threshold =
                arg(&args, "--xtc-threshold", "0.1").parse().unwrap_or(0.1);
            engine.params.mirostat = arg(&args, "--mirostat", "0").parse().unwrap_or(0);
            engine.params.mirostat_tau = arg(&args, "--mirostat-tau", "5").parse().unwrap_or(5.0);
            engine.params.mirostat_eta = arg(&args, "--mirostat-eta", "0.1").parse().unwrap_or(0.1);
            engine.params.top_a = arg(&args, "--top-a", "0").parse().unwrap_or(0.0);
            engine.params.dynatemp_min = arg(&args, "--dynatemp-min", "0").parse().unwrap_or(0.0);
            engine.params.dynatemp_max = arg(&args, "--dynatemp-max", "1").parse().unwrap_or(1.0);
            engine.params.dynatemp_exponent = arg(&args, "--dynatemp-exponent", "1")
                .parse()
                .unwrap_or(1.0);
            let guided_json = arg(&args, "--guided-json", "");
            let guided_regex = arg(&args, "--guided-regex", "");
            let guided_file = arg(&args, "--guided-json-file", "");
            let guided_json = if guided_json.is_empty() && !guided_file.is_empty() {
                std::fs::read_to_string(&guided_file)?
            } else {
                guided_json
            };
            if !guided_json.is_empty() {
                engine.set_guided(Some(&novium_virt_llm::sampling::guided::GuidedMode::Json(
                    guided_json,
                )))?;
            } else if !guided_regex.is_empty() {
                engine.set_guided(Some(&novium_virt_llm::sampling::guided::GuidedMode::Regex(
                    guided_regex,
                )))?;
            } else {
                let guided_ebnf = arg(&args, "--guided-ebnf", "");
                if !guided_ebnf.is_empty() {
                    engine.set_guided(Some(
                        &novium_virt_llm::sampling::guided::GuidedMode::Ebnf(guided_ebnf),
                    ))?;
                }
            }
            if !args.iter().any(|a| a == "--edge") {
                engine.tensor_parallel = arg(&args, "--tensor-parallel", "1").parse()?;
            }
            if args.iter().any(|a| a == "--kv-quant") {
                engine.set_kv_quantized(true)?;
            }
            if args.iter().any(|a| a == "--gpu-attention") {
                engine.enable_gpu_attention();
            }
            if args.iter().any(|a| a == "--fused-qkv") {
                engine.set_fused_qkv(true);
            }
            if args.iter().any(|a| a == "--fusion") {
                engine.set_fusion_enabled(true);
            }
            let draft_path = arg(&args, "--draft", "");
            if draft_path.is_empty() {
                println!("{}", engine.generate(&prompt, max_tokens)?);
            } else {
                let mut draft = load_engine(&draft_path, false, 2048, None)?;
                let tokens = engine.tokenizer.encode(&prompt);
                let mut cfg = SpeculativeConfig {
                    max_tokens,
                    ..SpeculativeConfig::default()
                };
                cfg.entropy_gate = !args.iter().any(|a| a == "--no-entropy-gate");
                cfg.use_ngram = args.iter().any(|a| a == "--ngram-draft");
                if let Ok(order) = arg(&args, "--ngram-order", "3").parse() {
                    cfg.ngram_order = order;
                }
                let out = engine.speculative_decode(&mut draft, &tokens, &cfg)?;
                println!("{}", engine.tokenizer.decode(&out));
            }
            if engine.compactor.enabled() {
                let (len, removed) = engine.compactor.stats(engine.req_id);
                eprintln!("compact: retained={len} removed_logical={removed}");
            }
        }
        "serve" => {
            let model_path = arg(&args, "--model", "");
            if model_path.is_empty() {
                return Err(anyhow!("--model <file.gguf> required"));
            }
            let addr = arg(&args, "--addr", "127.0.0.1:8080");
            let mut max_batch: usize = arg(&args, "--max-batch", "32").parse()?;
            let edge = if args.iter().any(|a| a == "--edge") {
                Some(EdgeProfile::default())
            } else {
                None
            };
            if let Some(p) = &edge {
                max_batch = max_batch.min(p.max_batch);
            }
            let mut engine = load_engine(
                &model_path,
                args.iter().any(|a| a == "--tiered"),
                arg(&args, "--ram-cache-mb", "2048").parse()?,
                edge.clone(),
            )?;
            if edge.is_none() {
                engine.tensor_parallel = arg(&args, "--tensor-parallel", "1").parse()?;
            }
            engine.start_cluster()?;
            if args.iter().any(|a| a == "--kv-quant") {
                engine.set_kv_quantized(true)?;
            }
            if args.iter().any(|a| a == "--gpu-attention") {
                engine.enable_gpu_attention();
            }
            if args.iter().any(|a| a == "--fused-qkv") {
                engine.set_fused_qkv(true);
            }
            if args.iter().any(|a| a == "--fusion") {
                engine.set_fusion_enabled(true);
            }
            let chunk_size = edge.as_ref().map_or(512, |p| p.chunk_size);
            let batch = Arc::new(BatchEngine::new(
                engine,
                BatchConfig {
                    max_batch,
                    chunk_size,
                    max_wait_ms: 4,
                    ..BatchConfig::default()
                },
            ));
            batch.clone().run_loop();
            tracing::info!(%addr, max_batch, "HTTP API listening");
            novium_virt_serve::run_server(batch, &addr).await?;
        }
        _ => {
            let env_toggle = std::env::var("NVE_VIRTUAL_ACCELERATOR")
                .ok()
                .map(|v| matches!(v.as_str(), "1" | "true" | "on" | "yes"));
            let mut virtual_accelerator = env_toggle.unwrap_or(false);
            for a in &args[1..] {
                match a.as_str() {
                    "--virtual-accelerator" | "-va" => virtual_accelerator = true,
                    "--no-virtual-accelerator" => virtual_accelerator = false,
                    _ => {}
                }
                if let Some(p) = a.strip_prefix("--emulator-lib=") {
                    unsafe { std::env::set_var("NVE_EMU_LIB", p) };
                }
            }
            if let Ok(devs) = novium_virt_kernel::enumerate_pcie() {
                eprintln!("[nve] PCIe endpoints visible: {}", devs.len());
            }
            let mut rt = Runtime::new(demo_mesh(), 50_000.0);
            if virtual_accelerator {
                rt.set_virtual_accelerator(true)?;
            }
            let wl = demo_workload();
            let plan = rt.execute(&wl, 1).await?;
            println!("workload: {}", wl.name);
            for s in &plan {
                match s.emu_cycles {
                    Some(c) => println!(
                        "  phase {:8} -> {:12} expect {:8.2} ms migrate {} MiB  emu_cycles {}",
                        s.phase,
                        s.device_id,
                        s.expect_ms,
                        s.migrate_bytes >> 20,
                        c
                    ),
                    None => println!(
                        "  phase {:8} -> {:12} expect {:8.2} ms migrate {} MiB",
                        s.phase,
                        s.device_id,
                        s.expect_ms,
                        s.migrate_bytes >> 20
                    ),
                }
            }
        }
    }
    Ok(())
}
