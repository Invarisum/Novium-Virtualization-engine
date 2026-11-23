# Inference optimization roadmap

Status of the techniques in the NVE inference stack. "Existing" means the code
is in this worktree; "future" means it is not implemented here. Hardware notes
refer to the validated target: GTX 960M (Maxwell, sm_50, 2 GB, ~80 GB/s peak).

## Prefill (compute-bound)

| Technique | Status |
|---|---|
| FlashAttention / tiled online softmax | Existing: CPU `kernels::flash_attention_*`; GPU warp-level online-softmax attention in `cxx/cuda/attn_variants.cu` (not tensor-core FlashAttention) |
| Chunked prefill + continuous batching | Existing: `engine/batch.rs`, `InferenceEngine::prefill_chunk` |
| Prefix caching / KV reuse | Existing: hash + COW in `novium-virt-kvcache`; **future**: LRU eviction of prefix entries |
| Prompt compression / token pruning | Future |
| Linear / hybrid attention, sliding-window, GQA, MLA | Existing: `engine/graph/attention_mla.rs`, `engine/sliding.rs`, registry attention styles; **future**: automatic MLA GGUF tensor dispatch |
| Hardware matrix units / FP8/FP4/INT8 | Future: sm_50 has no tensor cores or DP4A. Prefill currently uses GPU-expanded f32 scratch + cuBLAS SGEMM (`cxx/cuda/expand.cu`, `gemm_kernel.cu`) |

Measured: 105-token prefill ~0.31 s (~342 tok/s) after the cuBLAS SGEMM split.

## Decode (bandwidth-bound)

| Technique | Status |
|---|---|
| Weight quantization Q4/IQ4/FP4/mixed | Formats and CPU dequant exist; **research**: GPU dequant kernels were slower than f16 on sm_50 (`cxx/cuda/gate_up_bench.cu`) |
| KV compression (FP8/INT8/Q4) | Q8_0 exists in the CPU KV cache; **future**: FP8/INT8 GPU KV |
| KV eviction / sparse attention | CSA/CSA2 top-k selection exists on CPU; **future**: attention-score eviction and GPU sparse decode |
| MoE routing | Existing: `engine/experts.rs`, `engine/expert_parallel.rs`; **future**: fused expert GEMM in the forward path |
| Layer skipping / early exit | Future (only stop-string early-stop exists) |
| Speculative decoding | Existing: draft model, adaptive gamma EMA, batched verify; **added**: entropy-gated gamma and suffix n-gram draft (`engine/ngram.rs`) |
| Multi-token prediction / diffusion decode | Future |
| Batch across requests | Existing: continuous batching (`engine/batch.rs`) |
| Prefill/decode disaggregation + overlap | Existing: `engine/disaggregated.rs`, CPU priority lanes; **future**: true GPU-stream compute overlap |
| Host/device pipelining, async prefetch | Partial: async kernel launches, D2D KV writes, one sync per forward |

Measured decode: ~35–37 tok/s; 1.192 GB f16 weights per token at ~42.6 GB/s
effective is near this card's practical ceiling.

## Research directions (not implemented)

- XQuant (arXiv:2508.10395) — KV rematerialization when compute is cheaper than memory reads.
- Quasar (arXiv:2603.01399) — quantized self-speculation.
- PRISM (arXiv:2603.21576) — optical block selection; requires photonic hardware.
- FusionCIM (arXiv:2604.25317) — compute-in-memory hybrid dataflow; requires CIM hardware.
- Bit-sliced / register-resident hot weights, compressed-KV rematerialization,
  n-gram + micro-draft cascade, asymmetric quantization by phase: experiments
  listed for future work. Phase asymmetry is partially present (f16 streaming
  for decode, f32 SGEMM from f16 for prefill).
