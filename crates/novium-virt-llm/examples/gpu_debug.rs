//! Print top-5 CUDA logits for a prompt (diagnostic tool; GPU engine only).
use anyhow::Result;
use novium_virt_llm::engine::gpu_inference::GpuInferenceEngine;
use novium_virt_llm::model::gguf::TokenizerSpec;
use novium_virt_llm::tokenize::Tokenizer;
use novium_virt_llm::Model;

fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "Qwen3-0.6B-IQ4_NL.gguf".into());
    let prompt = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "The capital of France is".into());
    let model = Model::load(&path)?;
    let tok = match TokenizerSpec::from_metadata(model.metadata()) {
        Ok(s) => Tokenizer::from_spec(&s)?,
        Err(_) => Tokenizer::new(
            (0..model.config().vocab_size)
                .map(|i| format!("<{}>", i))
                .collect(),
            vec![0.0; model.config().vocab_size],
            0,
            1,
        ),
    };
    let tokens = tok.encode(&prompt);
    println!("prompt tokens: {:?}", tokens);
    let mut gpu = GpuInferenceEngine::new(&model)?;
    if std::env::var_os("NVE_GEN_TOKENS").is_some() {
        let toks = gpu.generate_greedy(&tokens, 10)?;
        println!("GEN_TOKENS {:?}", toks);
        return Ok(());
    }
    if std::env::var_os("NVE_WARMUP").is_some() {
        let n: usize = std::env::var("NVE_WARMUP_N")
            .ok()
            .map(|v| v.parse())
            .transpose()?
            .unwrap_or(32);
        for i in 0..n {
            let _ = gpu.forward(0, i % 1024)?;
        }
    }
    let logits = gpu.prefill(&tokens, 0)?;
    println!("PREFILL top5:");
    {
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
        for &i in idx.iter().take(5) {
            println!("  {} {:.4} {:?}", i, logits[i], tok.decode(&[i as u32]));
        }
    }
    let mut logits = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        logits = gpu.forward(t, pos)?;
    }
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    println!("GPU top5:");
    for &i in idx.iter().take(5) {
        println!("  {} {:.4} {:?}", i, logits[i], tok.decode(&[i as u32]));
    }
    Ok(())
}
