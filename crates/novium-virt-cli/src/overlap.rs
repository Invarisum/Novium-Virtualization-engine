//! Demonstrate async prefill/decode overlap with the continuous-batching engine.
//!
//! nve overlap --model <gguf> [--prefill-tokens N] [--decode-tokens N]

use anyhow::{anyhow, Result};
use novium_virt_core::edge::EdgeProfile;
use novium_virt_llm::engine::batch::{OverlapConfig, Priority, RequestOptions};
use novium_virt_llm::sampling::SamplingParams;
use novium_virt_llm::{BatchConfig, BatchEngine};
use std::time::Instant;

use crate::load_engine;

pub fn run(model: &str, prefill_tokens: usize, decode_tokens: usize) -> Result<()> {
    let mut engine = load_engine(model, false, 2048, None)?;
    let warm_start = Instant::now();
    engine.warm_weight_cache()?;
    let warm_ms = warm_start.elapsed().as_secs_f64() * 1000.0;
    let profile = EdgeProfile::default();
    let short_prompt = "The capital of France is";
    let short_ids = engine.tokenizer.encode(short_prompt);
    let mut long_text = String::new();
    while engine.tokenizer.encode(&long_text).len() < prefill_tokens {
        long_text.push_str("The capital of France is the city of light and ");
    }
    let long_ids = engine.tokenizer.encode(&long_text);

    let batch = BatchEngine::new(
        engine,
        BatchConfig {
            max_batch: 4,
            chunk_size: 64,
            overlap: OverlapConfig {
                decode_micro_batch: 2,
                prefill_chunk_min: 8,
                prefill_chunk_max: 32,
                ..OverlapConfig::default()
            },
            ..BatchConfig::default()
        },
    );

    // Short request is admitted first and marked Critical so decode slots are
    // reserved for it while the long request is prefilled in chunks.
    let (_short_id, mut short_rx) = batch.submit_with_options(
        short_ids,
        SamplingParams::deterministic(7),
        RequestOptions {
            priority: Priority::Critical,
            max_tokens: decode_tokens,
            ..RequestOptions::default()
        },
    );
    let (_long_id, mut long_rx) = batch.submit_with_options(
        long_ids.clone(),
        SamplingParams::deterministic(11),
        RequestOptions {
            priority: Priority::Normal,
            max_tokens: 4,
            ..RequestOptions::default()
        },
    );

    println!("warm cache: {warm_ms:.0} ms");
    println!(
        "model={model} short_prompt={} tokens, long_prompt={} tokens, decode={decode_tokens}, edge_kv={}",
        batch.model_name,
        long_ids.len(),
        profile.kv_blocks
    );
    println!("tick | short token (t) | long token (t) | note");

    let started = Instant::now();
    let mut short_first = None;
    let mut long_first = None;
    let mut short_finished = false;
    let mut long_finished = false;
    let mut ticks = 0usize;
    while ticks < 5000 && !(short_finished && long_finished) {
        batch.tick()?;
        ticks += 1;
        let now = started.elapsed();
        while let Ok(ev) = short_rx.try_recv() {
            if !ev.text.is_empty() {
                if short_first.is_none() {
                    short_first = Some(now);
                }
                println!(
                    "{ticks:4} | {:>14} |                | short decode",
                    format!("{:?}", now)
                );
            }
            if ev.finish {
                short_finished = true;
            }
        }
        while let Ok(ev) = long_rx.try_recv() {
            if !ev.text.is_empty() {
                if long_first.is_none() {
                    long_first = Some(now);
                }
                println!(
                    "{ticks:4} |                | {:>14} | long first token",
                    format!("{:?}", now)
                );
            }
            if ev.finish {
                long_finished = true;
            }
        }
    }

    if !short_finished || !long_finished {
        return Err(anyhow!(
            "overlap run did not finish both requests (short={short_finished}, long={long_finished})"
        ));
    }

    println!("\noverlap summary:");
    println!("  short first token: {:?}", short_first.unwrap_or_default());
    println!("  long first token : {:?}", long_first.unwrap_or_default());
    println!("  ticks to finish  : {ticks}");
    if let (Some(s), Some(l)) = (short_first, long_first) {
        if s <= l {
            println!("  decode started before long prefill finished -> overlapped");
        }
    }
    Ok(())
}
