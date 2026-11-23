# Feature roadmap

All requested features are implemented on `nve-cpu-perf`. Validation: full CI
aggregate passes, 36/36 real-model feature audit passes.

| # | Feature | Status | Where |
|---|---|---|---|
| 1 | Custom KV cache compressor | done | `novium-virt-compress`: `KvCompressor` trait + `compressor_by_name` registry; built-ins None/FP16/FP8/Int8/Int4/NVFP4. Warm snapshots use Q8_0 via `WarmCodec`. |
| 2 | Warm KV cacher | done | `novium-virt-kvcache/src/warm.rs`: portable `NVEWARM1` snapshots, `WarmFilter` (All/FirstN/LastN/FirstLast), `WarmCodec` (RawF32/Q8_0), `archive`/`inject`/`save_to_path`/`load_from_path`. |
| 3 | KV cache up to 2M tokens | done | `LongContextConfig` (max 2,097,152 via `NVE_MAX_TOKENS`), bounded attention window, **attention-guided compaction** (`engine/compact.rs`) with Q8_0 repacking → ~52K retained tokens in 3 GB, session save/load. See [KV_COMPACTION.md](KV_COMPACTION.md). |
| 4 | RAG dataset injection | done | `novium-virt-llm/src/rag.rs`: `RagStore` prefills documents once, archives Q8_0 KV, lexical retrieval, injects KV directly into live requests. |
| 5 | Model layer looping | done | `ModelConfig.layer_loop` from GGUF `nve.layer_loop = "from:to:repeats"`; `LayerLoop::schedule` wired into `run_layers`, `prefill_chunk`, `decode_batch`. |
| 6 | System RAM caching | done | `Model::open_tiered(ram_budget, prefetch_depth)` + CLI `--tiered --ram-cache-mb` (AirLLM-style weight tiering: header in RAM, tensor data on SSD, LRU RAM cache). |
| 7 | Integer MAC improvements | done | `dot_i16` with AVX2 `_mm256_madd_epi16` **and AVX-512 VNNI `_mm512_dpwssd_epi32`** paths, `matvec_i16_parallel`, wired into batch-invariant mode → byte-identical output at 2 and 6 threads (no 1-thread fallback). See [BENCHMARK.md](BENCHMARK.md) A/B ledger. |
| 10 | Native SIMD ISA layer | done | `novium-virt-kernels/src/simd/`: full x86 ISA detection (SSE2→SSE4.2, AVX, AVX2, FMA3, BMI1/2, AVX-512), native bitwise ops (AND/OR/NOT/XOR/NAND/NOR) with SSE2/AVX2, nibble shifts with SSSE3/AVX2, BMI PEXT/PDEP/BEXTR/TZCNT, runtime-dispatched f32/f16 dot. Wired into `dot_f32` and the f16 decode matvec. |
| 8 | Unified engine control | done | `EngineControl` (CLI `nve control`, HTTP `POST /v1/engine/control`), `InferenceEngine::apply_control`: temperature, KV quant, fused QKV, fusion, GPU attention, tensor parallel, CPU priority, max tokens, attention window. |
| 9 | Hybrid n-gram + draft speculation | done | `NgramDrafter`, `ngram_speculative_decode_with_stats`, `speculative_decode_auto`; `SpeculativeConfig.use_ngram` / `ngram_size`. N-gram proposals are free (hash lookup) vs draft-model 150k-vocab head. |

## Notes / honest limitations

- **2M tokens in 3 GB**: achieved by keeping only ~2.6% of KV slots (52K tokens
  at Q8_0) chosen by accumulated attention mass, then repacking them to
  contiguous slots. Logical positions keep advancing on the RoPE clock. This is
  lossy for distant low-attention tokens by design — see
  [KV_COMPACTION.md](KV_COMPACTION.md) for the exact math and limitations.
- **Looped layers reuse the same KV slots** (last pass wins), matching the
  weight-reuse semantics of recurrent layers. Per-pass KV would need virtual
  layer indices.
- **Integer MAC** is now wired into batch-invariant mode (`NVE_BATCH_INVARIANT=1`)
  via a cached i16 projection, giving byte-identical output at any thread count.
  Default (non-invariant) logits are untouched.
- **Native quantized decode, row padding, and fusion** were all implemented and
  A/B measured — none beat the f16+6-thread baseline on this host. They remain
  opt-in (`NVE_NATIVE_QUANT`, `NVE_WEIGHT_PAD`, `--fusion`) for other hardware.
  See the A/B ledger in [BENCHMARK.md](BENCHMARK.md).
- **RAG retrieval** is lexical token overlap (deterministic, no service). A
  dense retriever can replace `RagStore::score` without changing injection.
