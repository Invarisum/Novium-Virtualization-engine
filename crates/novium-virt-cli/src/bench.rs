//! CPU throughput / latency benchmark for a real GGUF model.
//!
//! nve bench --model <file.gguf> [--prompt TEXT] [--prefill-tokens N]
//!           [--decode-tokens N] [--runs N] [--compare]

use anyhow::{anyhow, Result};
use novium_virt_llm::sampling::SamplingParams;
use novium_virt_llm::InferenceEngine;
use std::time::Instant;

use crate::load_engine;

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
    for pos in ids.len()..ids.len() + decode_tokens {
        let h = engine.forward_transformer(last, pos, engine.req_id)?;
        let mut l = engine.logits(&h);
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

pub fn run(
    model: &str,
    base_prompt: &str,
    prefill_tokens: usize,
    decode_tokens: usize,
    runs: usize,
    compare: bool,
) -> Result<()> {
    if runs == 0 {
        return Err(anyhow!("--runs must be >= 1"));
    }

    let t_load = Instant::now();
    let probe = load_engine(model, false, 2048, None)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let prompt = prompt_of_length(&probe, base_prompt, prefill_tokens);
    let ids = probe.tokenizer.encode(&prompt);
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
