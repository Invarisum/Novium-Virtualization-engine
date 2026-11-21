//! End-to-end test: write a tiny F32 GGUF, load it, generate, and serve a batch.

use novium_virt_llm::engine::speculative::SpeculativeConfig;
use novium_virt_llm::model::gguf::TokenizerSpec;
use novium_virt_llm::model::Model;
use novium_virt_llm::tokenize::Tokenizer;
use novium_virt_llm::{BatchConfig, BatchEngine, InferenceEngine};
use std::path::PathBuf;

fn s(buf: &mut Vec<u8>, v: &str) {
    buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
    buf.extend_from_slice(v.as_bytes());
}
fn u32v(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn u64v(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn f32v(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn metadata(buf: &mut Vec<u8>) -> usize {
    let mut n = 0;
    let mut kv = |key: &str, typ: u32, write: &dyn Fn(&mut Vec<u8>)| {
        s(buf, key);
        u32v(buf, typ);
        write(buf);
        n += 1;
    };
    kv("general.architecture", 8, &|b| s(b, "llama"));
    kv("general.name", 8, &|b| s(b, "tiny-test"));
    kv("general.alignment", 4, &|b| u32v(b, 32));
    kv("tokenizer.ggml.tokens", 9, &|b| {
        u32v(b, 8);
        u64v(b, 4);
        for t in ["<s>", "</s>", "a", "b"] {
            s(b, t);
        }
    });
    kv("tokenizer.ggml.scores", 9, &|b| {
        u32v(b, 6);
        u64v(b, 4);
        for _ in 0..4 {
            f32v(b, 0.0);
        }
    });
    kv("tokenizer.ggml.merges", 9, &|b| {
        u32v(b, 8);
        u64v(b, 0);
    });
    kv("tokenizer.ggml.bos_token_id", 4, &|b| u32v(b, 0));
    kv("tokenizer.ggml.eos_token_id", 4, &|b| u32v(b, 1));
    kv("tokenizer.ggml.add_bos_token", 7, &|b| b.push(1));
    kv("tokenizer.ggml.add_eos_token", 7, &|b| b.push(0));
    let mut num = |b: &mut Vec<u8>, k: &str, v: u32| {
        s(b, k);
        u32v(b, 4);
        u32v(b, v);
        n += 1;
    };
    num(buf, "llama.embedding_length", 4);
    num(buf, "llama.block_count", 1);
    num(buf, "llama.attention.head_count", 1);
    num(buf, "llama.attention.head_count_kv", 1);
    num(buf, "llama.attention.key_length", 4);
    num(buf, "llama.feed_forward_length", 8);
    num(buf, "llama.context_length", 32);
    s(buf, "llama.attention.layer_norm_rms_epsilon");
    u32v(buf, 6);
    f32v(buf, 1e-5);
    n += 1;
    s(buf, "llama.rope.freq_base");
    u32v(buf, 6);
    f32v(buf, 10000.0);
    n += 1;
    n
}

fn write_tiny_gguf(path: &PathBuf) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    u32v(&mut buf, 3);
    let tensors: Vec<(&str, Vec<u64>)> = vec![
        ("token_embd.weight", vec![4, 4]),
        ("blk.0.attn_norm.weight", vec![4]),
        ("blk.0.attn_q.weight", vec![4, 4]),
        ("blk.0.attn_k.weight", vec![4, 4]),
        ("blk.0.attn_v.weight", vec![4, 4]),
        ("blk.0.attn_output.weight", vec![4, 4]),
        ("blk.0.ffn_norm.weight", vec![4]),
        ("blk.0.ffn_gate.weight", vec![8, 4]),
        ("blk.0.ffn_up.weight", vec![8, 4]),
        ("blk.0.ffn_down.weight", vec![4, 8]),
        ("output_norm.weight", vec![4]),
        ("output.weight", vec![4, 4]),
    ];
    u64v(&mut buf, tensors.len() as u64);
    let meta_pos = buf.len();
    u64v(&mut buf, 0);
    let n_meta = metadata(&mut buf);
    buf[meta_pos..meta_pos + 8].copy_from_slice(&(n_meta as u64).to_le_bytes());

    let mut data = Vec::new();
    let mut offsets = Vec::new();
    for (_, dims) in &tensors {
        let len: usize = dims.iter().map(|d| *d as usize).product();
        while data.len() % 4 != 0 {
            data.push(0);
        }
        offsets.push(data.len() as u64);
        for i in 0..len {
            f32v(&mut data, 0.01 + (i % 7) as f32 * 0.01);
        }
    }
    for (i, (name, dims)) in tensors.iter().enumerate() {
        s(&mut buf, name);
        u32v(&mut buf, dims.len() as u32);
        for d in dims {
            u64v(&mut buf, *d);
        }
        u32v(&mut buf, 0); // F32
        u64v(&mut buf, offsets[i]);
    }
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    buf.extend_from_slice(&data);
    std::fs::write(path, buf).unwrap();
}

#[test]
fn tiny_gguf_load_generate_and_batch() {
    let path = std::env::temp_dir().join(format!("nve-tiny-{}-{}.gguf", std::process::id(), 42));
    write_tiny_gguf(&path);

    let model = Model::load(&path).unwrap();
    assert_eq!(model.config().embedding_dim, 4);
    assert_eq!(model.config().vocab_size, 4);
    assert_eq!(model.config().num_layers, 1);
    let spec = TokenizerSpec::from_metadata(model.metadata()).unwrap();
    let tokenizer = Tokenizer::from_spec(&spec).unwrap();
    let mut engine = InferenceEngine::new(model, tokenizer, 256, 0);
    let out = engine.generate("a", 3).unwrap();
    assert!(!out.is_empty());

    // Tiered (SSD + system RAM) path: header in RAM, tensors fetched on demand.
    let tiered = Model::open_tiered(&path, 1 << 20, 1).unwrap();
    let spec2 = TokenizerSpec::from_metadata(tiered.metadata()).unwrap();
    let tok2 = Tokenizer::from_spec(&spec2).unwrap();
    let mut tiered_engine = InferenceEngine::new(tiered, tok2, 256, 0);
    let tiered_out = tiered_engine.generate("a", 2).unwrap();
    assert!(!tiered_out.is_empty());
    assert!(
        tiered_engine
            .model
            .tiered
            .as_ref()
            .unwrap()
            .stats()
            .ssd_reads
            > 0
    );

    let draft_model = Model::load(&path).unwrap();
    let draft_tok = Tokenizer::from_spec(&spec).unwrap();
    let mut draft = InferenceEngine::new(draft_model, draft_tok, 256, 0);
    let prompt_tokens = engine.tokenizer.encode("a");
    let spec_out = engine
        .speculative_decode(
            &mut draft,
            &prompt_tokens,
            &SpeculativeConfig {
                gamma: 2,
                max_tokens: 3,
                temperature: 0.0,
                ..SpeculativeConfig::default()
            },
        )
        .unwrap();
    assert!(spec_out.len() <= 4);
    engine.kv_store.free_request(1).unwrap();

    let tokens = vec![0u32, 2];
    let mut engine = engine;
    engine.tensor_parallel = 2; // exercise sharded GEMM + reduce in batched decode
    let batch = BatchEngine::new(
        engine,
        BatchConfig {
            max_batch: 4,
            chunk_size: 8,
            max_wait_ms: 1,
            ..BatchConfig::default()
        },
    );
    let (_id, mut rx) = batch.submit(tokens.clone(), Default::default(), 4);
    let (_id2, mut rx2) = batch.submit(tokens, Default::default(), 4);
    let mut finished = 0;
    for _ in 0..200 {
        batch.tick().unwrap();
        while let Ok(ev) = rx.try_recv() {
            if ev.finish {
                finished += 1;
            }
        }
        while let Ok(ev) = rx2.try_recv() {
            if ev.finish {
                finished += 1;
            }
        }
        if finished == 2 {
            break;
        }
    }
    assert_eq!(finished, 2, "both requests must finish");
    let _ = std::fs::remove_file(&path);
}
