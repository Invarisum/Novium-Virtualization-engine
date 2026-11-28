//! CPU throughput / latency benchmark for a real GGUF model.
//!
//! nve bench --model <file.gguf> [--prompt TEXT] [--prefill-tokens N]
//!           [--decode-tokens N] [--runs N] [--compare]
//! nve spec-bench --model <target.gguf> --draft <draft.gguf> [--prompt TEXT]
//!           [--decode-tokens N] [--gamma N] [--runs N]

use anyhow::{anyhow, Result};
use novium_virt_llm::sampling::SamplingParams;
use novium_virt_llm::InferenceEngine;
use std::time::Instant;

use crate::load_engine;
use novium_virt_llm::engine::gpu_inference::GpuInferenceEngine;
use novium_virt_llm::model::gguf::TokenizerSpec;
use novium_virt_llm::model::Model;
use novium_virt_llm::tokenize::Tokenizer;

/// Compare plain greedy decoding with speculative decoding using a draft model.
/// Reports wall-clock tok/s for both and the draft acceptance rate.
pub fn spec_bench(
    target_path: &str,
    draft_path: &str,
    prompt: &str,
    max_tokens: usize,
    gamma: usize,
    runs: usize,
    batched: bool,
    ngram: bool,
) -> Result<()> {
    use novium_virt_llm::engine::speculative::{speculative_decode_auto, SpeculativeConfig};

    let mut target = load_engine(target_path, false, 2048, None)?;
    let mut draft = load_engine(draft_path, false, 2048, None)?;
    target.warm_weight_cache()?;
    draft.warm_weight_cache()?;
    let ids = target.tokenizer.encode(prompt);
    println!(
        "spec-bench: target={target_path} draft={draft_path} prompt_tokens={} max_tokens={max_tokens} gamma={gamma} runs={runs}",
        ids.len()
    );

    for run in 0..runs {
        // Plain greedy (target only).
        target.req_id += 1;
        target.params = SamplingParams::deterministic(42);
        let t0 = Instant::now();
        let plain = target.generate(prompt, max_tokens)?;
        let plain_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let plain_tokens = target.tokenizer.encode(&plain).len().max(1);

        // Speculative with adaptive gamma.
        target.req_id += 1;
        draft.req_id += 1;
        let cfg = SpeculativeConfig {
            gamma,
            max_tokens,
            temperature: 0.0,
            use_batched_verify: batched,
            use_ngram: ngram,
            ngram_size: 3,
            ..SpeculativeConfig::default()
        };
        let t1 = Instant::now();
        let (spec, stats) = speculative_decode_auto(&mut target, &mut draft, &ids, &cfg)?;
        let spec_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let plain_tps = plain_tokens as f64 / (plain_ms / 1000.0);
        let spec_tps = spec.len() as f64 / (spec_ms / 1000.0);
        let speedup = spec_tps / plain_tps.max(1e-6);
        println!(
            "  run {}/{}: greedy {:.0}ms ({:.2} tok/s, {plain_tokens} tok) | spec {:.0}ms ({:.2} tok/s, {} tok) | accept {}/{} ({:.0}%) rounds={} speedup={:.2}x",
            run + 1,
            runs,
            plain_ms,
            plain_tps,
            spec_ms,
            spec_tps,
            spec.len(),
            stats.accepted,
            stats.proposed,
            if stats.proposed > 0 {
                100.0 * stats.accepted as f64 / stats.proposed as f64
            } else {
                0.0
            },
            stats.rounds,
            speedup
        );
    }
    Ok(())
}

struct Measurement {
    prefill_ms: f64,
    ttft_ms: f64,
    decode_ms: f64,
    tokens_per_s: f64,
    total_ms: f64,
}

fn prompt_of_length(engine: &InferenceEngine, base: &str, target: usize) -> String {
    let mut text = String::new();
    while engine.tokenizer.encode(&text).len() < target {
        text.push_str(base);
        text.push(' ');
    }
    let ids = engine.tokenizer.encode(&text);
    let keep = ids.len().min(target);
    engine.tokenizer.decode(&ids[..keep])
}

fn measure(engine: &mut InferenceEngine, ids: &[u32], decode_tokens: usize) -> Result<Measurement> {
    let t0 = Instant::now();
    let hidden = engine.prefill(ids)?;
    let prefill = t0.elapsed();

    let mut logits = engine.logits(&hidden);
    novium_virt_llm::graph::softmax(&mut logits);
    let mut last = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .ok_or_else(|| anyhow!("empty logits"))?;
    let ttft = t0.elapsed();

    let t1 = Instant::now();
    let mut count = 0usize;
    let mut layers_ms = 0.0f64;
    let mut head_ms = 0.0f64;
    let profile = std::env::var_os("NVE_BENCH_PROFILE").is_some();
    for pos in ids.len()..ids.len() + decode_tokens {
        let tl = Instant::now();
        let h = engine.forward_transformer(last, pos, engine.req_id)?;
        if profile {
            layers_ms += tl.elapsed().as_secs_f64() * 1000.0;
        }
        let th = Instant::now();
        let mut l = engine.logits(&h);
        if profile {
            head_ms += th.elapsed().as_secs_f64() * 1000.0;
        }
        novium_virt_llm::graph::softmax(&mut l);
        last = l
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .ok_or_else(|| anyhow!("empty logits"))?;
        count += 1;
        if engine.tokenizer.is_special(last) {
            break;
        }
    }
    if profile {
        eprintln!(
            "BENCH PROFILE: layers={:.1}ms head={:.1}ms other={:.1}ms",
            layers_ms,
            head_ms,
            t1.elapsed().as_secs_f64() * 1000.0 - layers_ms - head_ms
        );
    }
    let decode = t1.elapsed();
    let total = t0.elapsed();
    Ok(Measurement {
        prefill_ms: prefill.as_secs_f64() * 1000.0,
        ttft_ms: ttft.as_secs_f64() * 1000.0,
        decode_ms: decode.as_secs_f64() * 1000.0,
        tokens_per_s: if decode.as_secs_f64() > 0.0 {
            count as f64 / decode.as_secs_f64()
        } else {
            0.0
        },
        total_ms: total.as_secs_f64() * 1000.0,
    })
}

fn is_x86_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn is_x86_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn is_x86_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn apply_features(engine: &mut InferenceEngine, features: &[&str]) -> Result<()> {
    for f in features {
        match *f {
            "fusion" => engine.set_fusion_enabled(true),
            "fused-qkv" => engine.set_fused_qkv(true),
            "kv-quant" => engine.set_kv_quantized(true)?,
            "tp2" => engine.tensor_parallel = 2,
            "edge" => {
                engine.tensor_parallel = 1;
                engine.set_kv_quantized(true)?;
            }
            other => return Err(anyhow!("unknown benchmark feature: {other}")),
        }
    }
    Ok(())
}

fn benchmark_config(
    model: &str,
    ids: &[u32],
    decode_tokens: usize,
    runs: usize,
    features: &[&str],
) -> Result<(f64, f64, f64, f64)> {
    let mut engine = load_engine(model, false, 2048, None)?;
    engine.params = SamplingParams::deterministic(42);
    apply_features(&mut engine, features)?;

    // Warm-up: one short pass so caches and code paths are hot.
    let warm_ids = ids[..ids.len().min(8)].to_vec();
    let _ = measure(&mut engine, &warm_ids, 2)?;

    let mut prefills = Vec::new();
    let mut ttfts = Vec::new();
    let mut decodes = Vec::new();
    let mut rates = Vec::new();
    for run in 0..runs {
        engine.req_id += 1;
        let m = measure(&mut engine, ids, decode_tokens)?;
        prefills.push(m.prefill_ms);
        ttfts.push(m.ttft_ms);
        decodes.push(m.decode_ms);
        rates.push(m.tokens_per_s);
        println!(
            "  run {}/{}: prefill={:.1}ms ttft={:.1}ms decode={:.1}ms ({:.2} tok/s)",
            run + 1,
            runs,
            m.prefill_ms,
            m.ttft_ms,
            m.decode_ms,
            m.tokens_per_s
        );
    }
    Ok((
        median(prefills),
        median(ttfts),
        median(decodes),
        median(rates),
    ))
}

/// Reproducible before/after comparison harness (SPEED_ROADMAP step 1).
/// Runs NVE and, if available, llama-bench with identical settings. Warns if
/// the host is loaded, and reports medians over multiple runs.
pub fn speed_check(model: &str, threads: usize, runs: usize, args: &[String]) -> Result<()> {
    use std::process::Command;

    let prefill: usize = crate::arg(args, "--prefill-tokens", "128").parse()?;
    let decode: usize = crate::arg(args, "--decode-tokens", "32").parse()?;
    let prompt = crate::arg(args, "--prompt", "The capital of France is");

    // Host load check via PowerShell on Windows, /proc/loadavg elsewhere.
    #[cfg(windows)]
    let host_load: Option<f64> = Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            "(Get-Counter '\\Processor(_Total)\\% Processor Time').CounterSamples[0].CookedValue",
        ])
        .output()
        .ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok());
    #[cfg(not(windows))]
    let host_load: Option<f64> = std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|v| v.parse().ok()));

    if let Some(load) = host_load {
        println!("speed-check: host_load={load:.1}%");
        if load > 20.0 {
            eprintln!(
                "WARN: host load {load:.1}% > 20% — numbers will be noisy; close other apps."
            );
        }
    }

    println!("speed-check: model={model} threads={threads} prefill={prefill} decode={decode} runs={runs}");
    println!(
        "speed-check: NVE (native quant = {})",
        std::env::var("NVE_NATIVE_QUANT").unwrap_or_else(|_| "default-on".into())
    );

    let mut engine = crate::load_engine(model, false, 2048, None)?;
    engine.warm_weight_cache()?;
    let mut pf = Vec::new();
    let mut dec = Vec::new();
    for i in 0..runs {
        engine.req_id += 1;
        engine.params.temperature = 0.0;
        let ids = engine.tokenizer.encode(&prompt);
        let m = measure(&mut engine, &ids, decode)?;
        pf.push(m.prefill_ms);
        dec.push(m.decode_ms);
        println!(
            "  nve run {}/{}: prefill={:.0}ms ({:.1} tok/s) decode={:.0}ms ({:.2} tok/s)",
            i + 1,
            runs,
            m.prefill_ms,
            prefill as f64 / m.prefill_ms * 1000.0,
            m.decode_ms,
            m.tokens_per_s
        );
    }
    let nve_pf = median(pf.clone());
    let nve_dec = median(dec.clone());
    println!(
        "NVE MEDIAN: prefill={:.1} tok/s  decode={:.2} tok/s",
        prefill as f64 / nve_pf * 1000.0,
        decode as f64 / nve_dec * 1000.0
    );

    // llama.cpp reference if a llama-bench binary is discoverable.
    let llama = args
        .iter()
        .find(|a| a.starts_with("--llama-bench="))
        .and_then(|a| a.strip_prefix("--llama-bench="))
        .map(std::path::PathBuf::from)
        .or_else(|| {
            ["llama-bench", "llama-bench.exe"].iter().find_map(|n| {
                Command::new("where").arg(n).output().ok().and_then(|o| {
                    String::from_utf8_lossy(&o.stdout)
                        .lines()
                        .next()
                        .map(|s| std::path::PathBuf::from(s.trim()))
                })
            })
        });
    if let Some(bin) = llama {
        if bin.exists() {
            println!("speed-check: llama-bench = {}", bin.display());
            let out = Command::new(&bin)
                .args([
                    "-m",
                    model,
                    "-t",
                    &threads.to_string(),
                    "-p",
                    &prefill.to_string(),
                    "-n",
                    &decode.to_string(),
                    "-r",
                    &runs.min(3).to_string(),
                ])
                .output();
            if let Ok(out) = out {
                let text = String::from_utf8_lossy(&out.stdout);
                for line in text
                    .lines()
                    .filter(|l| l.contains("pp") || l.contains("tg"))
                {
                    println!("  llama: {}", line.trim());
                }
            }
        }
    } else {
        println!("speed-check: no llama-bench found; pass --llama-bench=<path> to compare.");
    }
    Ok(())
}

pub fn run(
    model: &str,
    base_prompt: &str,
    prefill_tokens: usize,
    decode_tokens: usize,
    runs: usize,
    compare: bool,
) -> Result<()> {
    if std::env::var_os("NVE_BENCH_MICRO").is_some() {
        // One-time Q6K→f16 dequant cost for the head (amortized over tokens).
        {
            use novium_virt_llm::model::gguf::GgufTensorType;
            use novium_virt_llm::model::quant::dequantize;
            let rows = 151936usize;
            let q6k = vec![0x80u8; rows * 1024 / 256 * 210];
            let t = Instant::now();
            let f32 = dequantize(GgufTensorType::Q6K, &q6k, rows * 1024)?;
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            std::hint::black_box(f32);
            println!("micro: one-time Q6K head dequant ({rows} rows) in {ms:.1}ms");
        }

        // Fused Q6K head kernel vs f16 head matvec.
        {
            use novium_virt_llm::graph::attention::matvec_parallel_f16;
            use novium_virt_llm::graph::super6_fused::super6_fused_matvec;
            use novium_virt_llm::model::quant::f32_to_f16;
            let dim = 1024usize;
            let rows = 151936usize;
            let x: Vec<f32> = (0..dim).map(|i| (i % 17) as f32 * 0.01).collect();
            let q6k = vec![0x80u8; rows * dim / 256 * 210];
            let t = Instant::now();
            let y = super6_fused_matvec(&x, &q6k, dim, rows);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            std::hint::black_box(y);
            println!(
                "micro: fused Q6K head 1024x151936 in {ms:.1}ms ({:.1} GB/s)",
                q6k.len() as f64 / ms / 1e6
            );
            let f16: Vec<u16> = (0..dim * rows)
                .map(|i| f32_to_f16(((i % 13) as f32 - 6.0) * 0.01))
                .collect();
            let t = Instant::now();
            let y = matvec_parallel_f16(&x, &f16, dim, rows, 6, 0);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            std::hint::black_box(y);
            println!(
                "micro: f16 head 1024x151936 in {ms:.1}ms ({:.1} GB/s)",
                f16.len() as f64 * 2.0 / ms / 1e6
            );
        }

        // Native quant kernel throughput: dequant-dot vs f16 dot on real-sized
        // layer and head matrices, using the exact engine code path.
        {
            use novium_virt_llm::graph::quant_matvec::quantized_matvec_parallel;
            use novium_virt_llm::model::gguf::GgufTensorType;
            let x: Vec<f32> = (0..1024).map(|i| (i % 17) as f32 * 0.01).collect();
            // IQ4_NL layer: 1024x3072, 18 bytes/32 values = 1.125 B/value
            let iq4_bytes = 3072 * 1024 / 32 * 18;
            let iq4 = vec![0x33u8; iq4_bytes];
            let t = Instant::now();
            for _ in 0..20 {
                let y =
                    quantized_matvec_parallel(&x, &iq4, GgufTensorType::IQ4Nl, 1024, 3072, 6, 0);
                std::hint::black_box(y);
            }
            let ms = t.elapsed().as_secs_f64() * 1000.0 / 20.0;
            println!(
                "micro: native IQ4_NL 1024x3072 = {ms:.2}ms/call ({:.1} GB/s)",
                iq4_bytes as f64 / ms / 1e6
            );

            // Q6K head: 1024x151936, 210 bytes/256 values
            let q6k_bytes = 151936 * 1024 / 256 * 210;
            let q6k = vec![0x80u8; q6k_bytes];
            let t = Instant::now();
            for _ in 0..3 {
                let y =
                    quantized_matvec_parallel(&x, &q6k, GgufTensorType::Q6K, 1024, 151936, 6, 0);
                std::hint::black_box(y);
            }
            let ms = t.elapsed().as_secs_f64() * 1000.0 / 3.0;
            println!(
                "micro: native Q6K 1024x151936 = {ms:.2}ms/call ({:.1} GB/s)",
                q6k_bytes as f64 / ms / 1e6
            );
        }

        // Streaming vs cached bandwidth: the engine touches ~1.16 GB of distinct
        // weights per token, while the microbench reuses one buffer. Allocate
        // 840 MB of distinct matrices (28 layers × 6 MB) and stream through them.
        {
            use novium_virt_llm::graph::attention::matvec_parallel_f16;
            const LAYERS: usize = 28;
            const ROWS: usize = 1536; // 1024×1536×2 = 3 MB per matrix
            const DIM: usize = 1024;
            let x: Vec<f32> = (0..DIM).map(|i| (i % 17) as f32 * 0.01).collect();
            let mut banks: Vec<Vec<u16>> = Vec::with_capacity(LAYERS);
            for b in 0..LAYERS {
                banks.push(
                    (0..DIM * ROWS)
                        .map(|i| {
                            novium_virt_llm::model::quant::f32_to_f16(
                                ((i % 13) as f32 - 6.0 + b as f32) * 0.01,
                            )
                        })
                        .collect(),
                );
            }
            let total_bytes = (LAYERS * DIM * ROWS * 2) as f64;
            let t = Instant::now();
            for bank in &banks {
                let y = matvec_parallel_f16(&x, bank, DIM, ROWS, 6, 0);
                std::hint::black_box(y);
            }
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            println!(
                "micro: streaming {LAYERS} distinct matrices ({:.0} MB) in {ms:.1}ms = {:.1} GB/s",
                total_bytes / 1e6,
                total_bytes / ms / 1e6
            );
            // Exact engine pattern: 28 layers × 7 matrices of varying sizes,
            // 197 distinct allocations totalling ~880 MB, streamed once.
            {
                let dims: [(usize, usize); 7] = [
                    (2048, 1024),
                    (1024, 1024),
                    (1024, 1024),
                    (1024, 2048),
                    (3072, 1024),
                    (3072, 1024),
                    (1024, 3072),
                ];
                let mut banks: Vec<(Vec<u16>, usize, usize)> = Vec::with_capacity(28 * 7);
                for layer in 0..28 {
                    for (rows, in_dim) in dims {
                        banks.push((
                            (0..rows * in_dim)
                                .map(|i| {
                                    novium_virt_llm::model::quant::f32_to_f16(
                                        ((i % 13) as f32 - 6.0 + layer as f32) * 0.01,
                                    )
                                })
                                .collect(),
                            in_dim,
                            rows,
                        ));
                    }
                }
                let bytes: usize = banks.iter().map(|(w, _, _)| w.len() * 2).sum();
                let t = Instant::now();
                let x: Vec<f32> = (0..1024).map(|i| (i % 17) as f32 * 0.01).collect();
                for (w, ind, rows) in &banks {
                    let y = matvec_parallel_f16(&x, w, *ind, *rows, 6, 0);
                    std::hint::black_box(y);
                }
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                println!(
                    "micro: engine-pattern {} matrices ({:.0} MB) in {ms:.1}ms = {:.1} GB/s",
                    banks.len(),
                    bytes as f64 / 1e6,
                    bytes as f64 / ms / 1e6
                );
            }

            // Same work, one bank reused (L3-resident) for comparison.
            let t = Instant::now();
            for _ in 0..LAYERS {
                let y = matvec_parallel_f16(&x, &banks[0], DIM, ROWS, 6, 0);
                std::hint::black_box(y);
            }
            let ms2 = t.elapsed().as_secs_f64() * 1000.0;
            let cached_bytes = (LAYERS * DIM * ROWS * 2) as f64;
            println!(
                "micro: cached   {LAYERS} reuses of one matrix in {ms2:.1}ms = {:.1} GB/s",
                cached_bytes / ms2 / 1e6
            );
        }

        // Isolate the async scheduler dispatch cost: N parallel_run calls with
        // six no-op jobs each. This is paid ~168× per decoded token.
        {
            let t = Instant::now();
            let n = 3000usize;
            for _ in 0..n {
                novium_virt_kernels::parallel::parallel_run(6, 1, (0..6).map(|_| || {}));
            }
            let per = t.elapsed().as_secs_f64() * 1e6 / n as f64;
            println!("micro: parallel_run(6 noops) = {per:.1} us/call");
        }
        use novium_virt_llm::graph::attention::matvec_parallel_f16;
        let dim = 1024usize;
        let rows = 3072usize;
        let x: Vec<f32> = (0..dim).map(|i| (i % 17) as f32 * 0.01).collect();
        let w: Vec<u16> = (0..dim * rows)
            .map(|i| novium_virt_llm::model::quant::f32_to_f16(((i % 13) as f32 - 6.0) * 0.01))
            .collect();
        let t = Instant::now();
        for _ in 0..200 {
            let y = matvec_parallel_f16(&x, &w, dim, rows, 6, 0);
            std::hint::black_box(y);
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let macs = dim as f64 * rows as f64 * 200.0;
        println!(
            "micro: 200 f16 matvecs in {ms:.1}ms = {:.2} GMAC/s",
            macs / ms / 1e6
        );

        // Layer-size vs head-size f16 matvec: isolate kernel bandwidth from
        // the rest of the layer (RMSNorm/RoPE/KV/attention/SiLU).
        for (label, rows, iters, threads) in [
            ("q   (1024x2048) t1", 2048usize, 200usize, 1usize),
            ("q   (1024x2048) t2", 2048, 200, 2),
            ("q   (1024x2048) t3", 2048, 200, 3),
            ("gate(1024x3072) t1", 3072, 200, 1),
            ("gate(1024x3072)", 3072, 200, 3),
            ("head(1024x151936) t3", 151936, 20, 3),
            ("head(1024x151936) t6", 151936, 20, 6),
            ("head(1024x151936) t2", 151936, 20, 2),
            ("gate(1024x3072)@6", 3072, 200, 6),
        ] {
            let w2: Vec<u16> = (0..dim * rows)
                .map(|i| novium_virt_llm::model::quant::f32_to_f16(((i % 13) as f32 - 6.0) * 0.01))
                .collect();
            let t2 = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(matvec_parallel_f16(&x, &w2, dim, rows, threads, 0));
            }
            let ms = t2.elapsed().as_secs_f64() * 1000.0;
            let bytes = dim as f64 * rows as f64 * 2.0 * iters as f64;
            println!(
                "micro: {label} {iters} iters in {ms:.1}ms = {:.2} GB/s",
                bytes / ms / 1e6
            );
        }

        let (m, n, k) = (256usize, 3072usize, 1024usize);
        let a: Vec<f32> = (0..m * k).map(|i| (i % 17) as f32 * 0.01).collect();
        let b: Vec<f32> = (0..n * k).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
        let mut c = vec![0.0f32; m * n];
        let t = Instant::now();
        for _ in 0..20 {
            novium_virt_kernels::matmul_f32_parallel(&a, &b, &mut c, m, n, k, 6, 0);
            std::hint::black_box(&c);
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let macs = m as f64 * n as f64 * k as f64 * 20.0;
        println!(
            "micro: 20 GEMMs(256x3072x1024) in {ms:.1}ms = {:.2} GMAC/s",
            macs / ms / 1e6
        );
        return Ok(());
    }

    if runs == 0 {
        return Err(anyhow!("--runs must be >= 1"));
    }

    let t_load = Instant::now();
    let probe = load_engine(model, false, 2048, None)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let prompt = prompt_of_length(&probe, base_prompt, prefill_tokens);
    let ids = probe.tokenizer.encode(&prompt);
    println!(
        "cpu: avx2={} fma={} f16c={} cores={} matvec_threads={}",
        is_x86_avx2(),
        is_x86_fma(),
        is_x86_f16c(),
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        std::env::var("NVE_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(3)
                    .min(6)
            })
    );
    println!(
        "model={model}  load={load_ms:.1}ms  prompt_tokens={}  decode_tokens={}  runs={}",
        ids.len(),
        decode_tokens,
        runs
    );
    drop(probe);

    let configs: Vec<(&str, Vec<&str>)> = if compare {
        vec![
            ("baseline", vec![]),
            ("fusion", vec!["fusion"]),
            ("fused-qkv", vec!["fused-qkv"]),
            ("kv-quant", vec!["kv-quant"]),
            ("tp2", vec!["tp2"]),
        ]
    } else {
        vec![("baseline", vec![])]
    };

    println!(
        "\n{:<12} {:>12} {:>12} {:>14} {:>14}",
        "config", "prefill ms", "ttft ms", "decode ms", "decode tok/s"
    );
    println!("{}", "-".repeat(66));
    for (name, features) in &configs {
        let (prefill, ttft, decode, rate) =
            benchmark_config(model, &ids, decode_tokens, runs, features)?;
        println!(
            "{:<12} {:>12.1} {:>12.1} {:>14.1} {:>14.2}",
            name, prefill, ttft, decode, rate
        );
    }
    Ok(())
}

/// GPU benchmark path. `context_tokens` synthesises exact token IDs so a
/// 32k-context run does not have to pass a megabyte-long prompt on the shell.
/// Timings are reported from inside `generate_greedy` (`NVE_GPU_TIMING`).
pub fn gpu_run(
    model_path: &str,
    prompt: &str,
    context_tokens: usize,
    decode_tokens: usize,
    runs: usize,
    gpus: usize,
) -> Result<()> {
    anyhow::ensure!(gpus <= 1, "--gpus > 1 requires the tensor-parallel GPU engine (not wired yet)");
    let model = Model::load(model_path)?;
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
    let unit = "The capital of France is Paris.\n";
    let unit_ids = tokenizer.encode(unit);
    anyhow::ensure!(!unit_ids.is_empty(), "tokenizer produced no tokens");
    let tokens = if context_tokens > 0 {
        let mut ids = Vec::with_capacity(context_tokens);
        while ids.len() < context_tokens {
            ids.extend_from_slice(&unit_ids);
        }
        ids.truncate(context_tokens);
        ids
    } else {
        let mut ids = tokenizer.encode(prompt);
        if ids.len() < context_tokens.max(1) {
            let n = context_tokens.max(1);
            while ids.len() < n {
                ids.extend_from_slice(&unit_ids);
            }
            ids.truncate(n);
        }
        ids
    };
    println!("gpu-bench: model={model_path} prompt_tokens={} decode_tokens={decode_tokens} runs={runs} gpus={gpus}", tokens.len());
    let mut gpu = GpuInferenceEngine::new(&model)?;
    println!("gpu-bench: device={}", gpu.device_name());
    for run in 0..runs {
        let t0 = Instant::now();
        let out = gpu.generate_greedy(&tokens, decode_tokens)?;
        let secs = t0.elapsed().as_secs_f64();
        println!(
            "gpu-bench run={run} generated={} wall={:.3}s e2e_tok_s={:.2}",
            out.len(),
            secs,
            out.len() as f64 / secs.max(1e-9)
        );
    }
    Ok(())
}
