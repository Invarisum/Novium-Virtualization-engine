# Feature roadmap

All requested features are implemented on `nve-cpu-perf`. Validation: full CI
aggregate passes, 36/36 real-model feature audit passes.

| # | Feature | Status | Where |
|---|---|---|---|
| 1 | Custom KV cache compressor | done | `novium-virt-compress`: `KvCompressor` trait + `compressor_by_name` registry; built-ins None/FP16/FP8/Int8/Int4/NVFP4. Warm snapshots use Q8_0 via `WarmCodec`. |
| 2 | Warm KV cacher | done | `novium-virt-kvcache/src/warm.rs`: portable `NVEWARM1` snapshots, `WarmFilter` (All/FirstN/LastN/FirstLast), `WarmCodec` (RawF32/Q8_0), `archive`/`inject`/`save_to_path`/`load_from_path`. |
| 3 | KV cache up to 2M tokens | done | `LongContextConfig` (max 2,097,152 via `NVE_MAX_TOKENS`), bounded attention window via `NVE_ATTN_WINDOW`, `bounded_kv_bytes()` budget helper, SlidingWindow helpers in `engine/sliding.rs`. |
| 4 | RAG dataset injection | done | `novium-virt-llm/src/rag.rs`: `RagStore` prefills documents once, archives Q8_0 KV, lexical retrieval, injects KV directly into live requests. |
| 5 | Model layer looping | done | `ModelConfig.layer_loop` from GGUF `nve.layer_loop = "from:to:repeats"`; `LayerLoop::schedule` wired into `run_layers`, `prefill_chunk`, `decode_batch`. |
| 6 | System RAM caching | done | `Model::open_tiered(ram_budget, prefetch_depth)` + CLI `--tiered --ram-cache-mb` (AirLLM-style weight tiering: header in RAM, tensor data on SSD, LRU RAM cache). |
| 7 | Integer MAC improvements | done | `dot_i16` / `dot_i16_avx2` (`_mm256_madd_epi16`) + `quantize_i16` in `novium-virt-kernels`. Exact i32 accumulation is associative → bitwise batch invariance without single-thread fallback. |
| 8 | Unified engine control | done | `EngineControl` (CLI `nve control`, HTTP `POST /v1/engine/control`), `InferenceEngine::apply_control`: temperature, KV quant, fused QKV, fusion, GPU attention, tensor parallel, CPU priority, max tokens, attention window. |
| 9 | Hybrid n-gram + draft speculation | done | `NgramDrafter`, `ngram_speculative_decode_with_stats`, `speculative_decode_auto`; `SpeculativeConfig.use_ngram` / `ngram_size`. N-gram proposals are free (hash lookup) vs draft-model 150k-vocab head. |

## Notes / honest limitations

- **2M tokens**: the engine can address 2,097,152 positions and bounds per-step
  attention work with the window. Full *dense* attention over 2M tokens on this
  host would need ~450 GB of KV even at f32, or ~225 GB at Q8_0. The practical
  path is `NVE_ATTN_WINDOW` (bounded window) plus warm KV snapshots on disk.
  The window uses relative positions for attention masking; RoPE still uses
  absolute positions, so it is correctness-preserving.
- **Looped layers reuse the same KV slots** (last pass wins), matching the
  weight-reuse semantics of recurrent layers. Per-pass KV would need virtual
  layer indices.
- **Integer MAC** is a foundation kernel: the existing f32 FMA projection path
  is unchanged, so real-model logits are untouched. Wiring `dot_i16` into the
  projection path is a separate opt-in optimization.
- **RAG retrieval** is lexical token overlap (deterministic, no service). A
  dense retriever can replace `RagStore::score` without changing injection.
