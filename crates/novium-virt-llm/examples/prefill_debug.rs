//! Layer-by-layer comparison of sequential GPU decode vs batched prefill (M=2).
use novium_virt_llm::engine::gpu_inference::GpuInferenceEngine;
use novium_virt_llm::Model;
use std::collections::HashMap;

fn compare(label: &str, a: &[f32], b: &[f32]) {
    let mut max_abs = 0f32;
    let mut max_rel = 0f32;
    let mut first = None;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let d = (x - y).abs();
        max_abs = max_abs.max(d);
        max_rel = max_rel.max(d / (1.0 + y.abs()));
        if d > 2e-3 * (1.0 + y.abs()) && first.is_none() {
            first = Some(i);
        }
    }
    match first {
        Some(i) => println!("{label}: max_abs={max_abs:.3e} max_rel={max_rel:.3e} FIRST mismatch at {i} (head {}) seq={:.4} bat={:.4}", i / 128, a[i], b[i]),
        None => println!("{label}: max_abs={max_abs:.3e} max_rel={max_rel:.3e} OK"),
    }
}

fn main() -> anyhow::Result<()> {
    let model = Model::load("Qwen3-0.6B-IQ4_NL.gguf")?;
    let mut gpu = GpuInferenceEngine::new(&model)?;
    if std::env::var("NVE_LEN").is_ok() {
        let len: usize = std::env::var("NVE_LEN")?.parse()?;
        let base = [785u32, 6722, 315, 9625, 374, 12095, 323, 279, 9104, 374];
        let toks: Vec<u32> = (0..len).map(|i| base[i % base.len()]).collect();
        let start: usize = std::env::var("NVE_START")
            .ok()
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(0);
        let pl = gpu.prefill(&toks, start)?;
        let mut sl = Vec::new();
        for (i, &t) in toks.iter().enumerate() {
            sl = gpu.forward(t, start + i)?;
        }
        let mut e = 0f32;
        for (a, b) in pl.iter().zip(&sl) {
            e = e.max((a - b).abs());
        }
        let pa = pl
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .unwrap()
            .0;
        let sa = sl
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .unwrap()
            .0;
        println!(
            "LEN {len} start {start}: prefill_argmax={pa} seq_argmax={sa} max_logit_diff={e:.3e}"
        );
        return Ok(());
    }
    let tokens = [785u32, 6722];
    for (pos, &t) in tokens.iter().enumerate() {
        gpu.forward(t, pos)?;
    }
    let seq: HashMap<String, Vec<f32>> = gpu.take_debug();
    gpu.prefill(&tokens, 0)?;
    let bat = gpu.take_debug();
    let dim = 1024usize;
    let q_dim = 2048usize;
    let inter = 3072usize;
    for (pos, _) in tokens.iter().enumerate() {
        for (name, width, sk, bk) in [
            ("qraw", q_dim, format!("seq/p{pos}/L0/qraw"), "bat/L0/bqraw"),
            (
                "qnorm",
                q_dim,
                format!("seq/p{pos}/L0/qnorm"),
                "bat/L0/bqnorm",
            ),
            ("q", q_dim, format!("seq/p{pos}/L0/q"), "bat/L0/bq"),
            ("kraw", 1024, format!("seq/p{pos}/L0/kraw"), "bat/L0/bkraw"),
            (
                "knorm",
                1024,
                format!("seq/p{pos}/L0/knorm"),
                "bat/L0/bknorm",
            ),
            ("k", 1024, format!("seq/p{pos}/L0/k"), "bat/L0/bk"),
            ("attn", q_dim, format!("seq/p{pos}/L0/attn"), "bat/L0/battn"),
            ("proj", dim, format!("seq/p{pos}/L0/proj"), "bat/L0/bproj"),
            (
                "hidden",
                inter,
                format!("seq/p{pos}/L0/hidden"),
                "bat/L0/bhidden",
            ),
        ] {
            let a = &seq[&sk];
            let b = &bat[bk];
            let row = &b[pos * width..(pos + 1) * width];
            compare(&format!("token{pos} {name}"), a, row);
        }
    }
    for i in [0usize, 512, 1024] {
        let sq = seq[&format!("seq/p0/L0/qraw")][i];
        let sn = seq[&format!("seq/p0/L0/qnorm")][i];
        let bq = bat["bat/L0/bqraw"][i];
        let bn = bat["bat/L0/bqnorm"][i];
        println!("i={i} seq raw={sq:.6} norm={sn:.6} factor={:.4} | bat raw={bq:.6} norm={bn:.6} factor={:.4}", sn/sq, bn/bq);
    }
    println!(
        "bat qnorm[512]={:.6} bat q[512]={:.6} seq qnorm[512]={:.6} seq q[512]={:.6}",
        bat["bat/L0/bqnorm"][512],
        bat["bat/L0/bq"][512],
        seq[&format!("seq/p0/L0/qnorm")][512],
        seq[&format!("seq/p0/L0/q")][512]
    );
    for row in [0usize, 4, 8] {
        let i0 = row * 128;
        let sq: f64 = seq[&format!("seq/p0/L0/qraw")][i0..i0 + 128]
            .iter()
            .map(|v| (*v as f64) * (*v as f64))
            .sum();
        let bq: f64 = bat["bat/L0/bqraw"][i0..i0 + 128]
            .iter()
            .map(|v| (*v as f64) * (*v as f64))
            .sum();
        println!(
            "row {row} seq_sum={sq:.6} bat_sum={bq:.6} seq_inv={:.4} bat_inv={:.4}",
            (1.0 / (sq / 128.0 + 1e-5)).sqrt(),
            (1.0 / (bq / 128.0 + 1e-5)).sqrt()
        );
    }
    if let Ok(len_s) = std::env::var("NVE_LEN") {
        let len: usize = len_s.parse()?;
        let base = [785u32, 6722, 315, 9625, 374, 12095, 323, 279, 9104, 374];
        let toks: Vec<u32> = (0..len).map(|i| base[i % base.len()]).collect();
        let start: usize = std::env::var("NVE_START")
            .ok()
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(0);
        let pl = gpu.prefill(&toks, start)?;
        let mut sl = Vec::new();
        for (i, &t) in toks.iter().enumerate() {
            sl = gpu.forward(t, start + i)?;
        }
        let mut e = 0f32;
        for (a, b) in pl.iter().zip(&sl) {
            e = e.max((a - b).abs());
        }
        let pa = pl
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .unwrap()
            .0;
        let sa = sl
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .unwrap()
            .0;
        println!(
            "LEN {len} start {start}: prefill_argmax={pa} seq_argmax={sa} max_logit_diff={e:.3e}"
        );
    }
    Ok(())
}
