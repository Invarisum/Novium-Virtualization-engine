# GPU Kernel Spec — what NVE's engine needs

This document is the handoff spec for the GPU-kernel worktree. It lists every
kernel NVE's inference engine can offload, the exact interfaces it expects, the
data layouts, the numerics that must match the CPU reference, and known bugs in
the existing device-source stubs. Statuses reflect this worktree
(`nve-cpu-perf`).

## 0. The one GPU path that exists today

`InferenceEngine::attention_step` → `GpuAttentionBridge::attention` →
`CudaBackend::paged_attention_f32` (embedded PTX, JIT-loaded) → host fallback on
any error. Everything else runs on CPU. `GpuAttentionBridge` hardcodes
`CudaBackend` + device 0 (`engine/gpu_attention.rs:15`); ROCm/Metal/oneAPI/ASIC
backends implement `ComputeBackend` but expose **no** attention kernel and
cannot be used by the bridge. `paged_attention_f32` is an inherent method on
`CudaBackend`, **not** part of the `ComputeBackend` trait
(`novium-virt-gpu/src/backend.rs:24–59`).

CLI trigger: `--gpu-attention` on `generate`/`serve`
(`novium-virt-cli/src/main.rs:616,667`); the returned bool from
`enable_gpu_attention()` is ignored.

---

## 1. KERNELS NEEDED — priority ordered

### P0 — Decode projection GEMV (highest payoff)

**Why:** every decode token reads ~1.15 GB of f16 weights (840 MB layers +
311 MB output head). This is memory-bandwidth-bound; the CPU reaches only ~7
GB/s on layers vs ~25 GB/s on the head. GPU HBM would be a step change.

| Kernel | CPU reference | Signature / contract |
|---|---|---|
| `matvec_f16` batched | `graph/attention.rs:326` `matvec_parallel_f16(input: &[f32], weight: &[u16], in_dim, out_dim, threads, priority) -> Vec<f32>` | `out[i] = Σ_j input[j] * f16_to_f32(weight[i*in_dim+j])`. Weight layout `[out_dim, in_dim]` row-major f16 (GGUF rows = output channels). One output row per CTA, no cross-CTA reduction. |
| `matvec` f32 | `graph/attention.rs:271` `matvec(input, weight: &[f32], in_dim, out_dim)` | same layout, f32 weights. Used for `out_dim < 1024`. |
| `quantized_matvec` | `graph/quant_matvec.rs:37` `quantized_matvec(input, packed: &[u8], typ: GgufTensorType, in_dim, out_dim) -> Vec<f32>` | Dequantize-and-accumulate over GGUF packed blocks. `dequant_block` at `:283` has exact block formats for F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1/Q4K/Q5K/Q6K/MXFP4/NVFP4/F8E4M3/Q1_0/Q2_0/TQ1_0/TQ2_0/IQ4Nl`. `row_bytes=(in_dim/bs)*bb`. GPU should keep weights packed and dequant in registers/shared. |
| **Output head** | `engine/mod.rs:853` `logits()` → `matvec_named(output_name, &x, hidden.len(), vocab)` | Largest single matvec: `dim × vocab` (e.g. 1024×151936). Uses tied embedding table when `output.weight` absent. This alone is ~311 MB f16; prioritize a fused GEMV + softmax + top-k sampler kernel. |

**Integration seam:** `InferenceEngine.matvec_named` (`engine/mod.rs:430–479`)
is the single dispatch point for all decode projections — a GPU
`matvec_*` would be selected there behind a `gpu_weights` flag, analogous to
`gpu_attention`. The f16 weight cache (`f16_cache: HashMap<String, Vec<u16>>`,
mod.rs:60) is the upload source; `warm_weight_cache()` (mod.rs:500) is the place
to stage weights to device once.

**Batched decode:** `decode_batch` (`engine/mod.rs:1264`) uses `parallel_linear`
→ `linear_batch` → `matmul_f32_parallel` with **f32** weights, not f16 — a GPU
path needs to cover batched GEMM too (P1 below) or batched decode stays on CPU.

### P0 — Paged attention decode (fix + extend the existing kernel)

**Current contract** (`engine/gpu_attention.rs:25`, mirrored by PTX at
`cuda.rs:277–487`):

```
attention(q, k_pages, v_pages, page_table, tpb, kv_dim, head_dim,
          num_heads, num_kv_heads, pos) -> Result<Vec<f32>>
```

Inputs (all f32 LE row-major unless noted):
- `q`: `[num_heads, head_dim]`, already QK-normed + RoPE'd by the engine.
- `k_pages`/`v_pages`: dense `[tokens=pos+1, kv_dim]`; within a token, KV head
  `h` occupies `[h*head_dim .. (h+1)*head_dim]`.
- `page_table`: length `tokens/tpb + 1`, currently **identity** (the engine
  gathers dense KV first). Narrowed to **u32 LE** by the bridge.
- `tpb=8`, `kv_dim = num_kv_heads*head_dim`, `pos` inclusive.
- **No `scale` arg** — device derives `1/sqrt(head_dim)` (cuda.rs:811).
- Output: `[num_heads, head_dim]` f32.

Addressing: `base = (block_table[t/tpb]*tpb + t%tpb)*kv_dim + kv_head*head_dim`;
read K/V at `base..base+head_dim`; skip when `end > kv_len` or table index past
`table_len`.

**GQA mapping (critical):** `kv_head = h / max(num_heads/num_kv_heads, 1)` —
contiguous groups, **not** `h % num_kv_heads`. The CPU bug was fixed
(`kv_head_for_query`, kernels/lib.rs:1689); PTX already uses `div` by `kv_mul`
(cuda.rs:323–326) — verify HIP (`rocm.rs:98`) and Metal/oneAPI equivalents.

**Numerics that must match exactly** (tolerance 1e-4/1e-5 in tests):
online-stable softmax with running `m`, `l`, `acc`:
```
m_new = max(m, score); alpha = exp(m - m_new); p = exp(score - m_new)
if alpha != 1 && l > 0: acc *= alpha
acc += p * V; l = l*alpha + p; m = m_new
final: acc / l if l > 0 else zeros
```
score = FMA(q,k) then `* scale`; non-finite scores skipped. Use
`ex2.approx.f32(x*log2e)` for exp on NVIDIA.

**Launch:** one thread per query head, grid `(num_heads,1,1)`, block `(1,1,1)`;
accumulator lives in the output buffer `out[h*head_dim+d]`. Kernel must return
`Err` on any JIT/launch/sync failure so the host fallback runs.

**Gaps to close:**
1. **Sparse CSA:** CPU fallback honors `sparse_top_k > 0` via
   `sparse::sparse_attention_decode`; the bridge has no sparse parameter and
   always runs dense — enabling GPU silently disables sparse selection. Add a
   `sparse_top_k` parameter + device block/token top-k kernels (§ below).
2. **Prefill:** `prefill_chunk` does NOT go through this bridge; it uses
   `flash_attention_masked_offset` per head with `causal_offset=start_pos` on
   `[n, head_dim]` packed buffers. Need a second entry point matching
   `paged_attention_prefill` semantics (below).
3. **Real block tables:** the engine currently passes an identity table over a
   dense gather, so KV blocks are copied unnecessarily. A zero-copy path that
   consumes the paged KV store's real physical block IDs would remove the
   gather entirely.

### P0 — Known BUG in existing device RoPE sources (must fix)

The PTX/HIP/MSL RoPE kernels use `angle = pos * theta^(-i/head_dim)` with
**one thread per pair over the whole vector**, i.e. only the first head is
rotated. The CPU had this exact bug (fixed in
`kernels/lib.rs:1329–1346`: iterate `x.chunks_exact_mut(head_dim)`). Search
`rocm.rs:98` `powf(theta, -(float)i/(float)head_dim)`, `cuda.rs:148` PTX,
`metal.rs`, `intel.rs` and fix to apply rotation independently per head. Also
need a **half-split** variant for Qwen3 (`apply_rope_half_split`,
graph/attention.rs:454: pair `i` with `i+head_dim/2`,
`freq = theta^(-2i/head_dim)`). A single RoPE kernel without the half-split
flag will silently corrupt Qwen3 attention at positions > 0.

### P1 — Prefill GEMM (tensor-core)

| Kernel | CPU reference | Contract |
|---|---|---|
| `matmul_f32` / `matmul_f32_parallel` | `kernels/lib.rs:877,894` | `C[m,n] = A[m,k] * Bᵀ[n,k]`; B stored row-major `[n,k]` (GGUF layout). `m`=batch tokens, `n`=out_dim, `k`=in_dim. CPU uses output-column-major tiling + fused `dot8/dot4` AVX kernels; GPU should tile M×N with shared-memory B tiles and tensor cores. |
| `linear_batch` | `graph/attention.rs:179` | Wrapper that calls the above; Y `[batch,out_dim]`. |
| `add_bias` | `kernels/lib.rs:1003` | `c[i*n+j] += bias[j]`. |

Used by `parallel_linear` (`engine/mod.rs:1054`) for Q/K/V/O/gate/up/down and
the batched output head in `decode_batch`. This is the dominant prefill cost.

### P1 — FlashAttention (prefill + varlen)

| Kernel | CPU reference | Contract |
|---|---|---|
| `flash_attention_masked_offset` | `kernels/lib.rs:1102` | `q [q_len,head_dim]`, `k/v [kv_len,head_dim]` → `[q_len,head_dim]`. Causal: key `t` visible to query `i` iff `t <= i + causal_offset`. Online softmax, Q_TILE=64/K_TILE=128 tiles. |
| `flash_attention_masked` | `kernels/lib.rs:1116` | same with boolean causal. |
| `flash_attention` (split qk/output) | `kernels/lib.rs:1015,1057,1089` | `flash_attention_qk` produces `[q_len,kv_len]` scores; `flash_attention_output` applies V. Useful for debugging a fused kernel. |
| `flash_attention_varlen` | `sparse.rs:564` | packed `[total_rows,head_dim]`, `q_lens/kv_lens` per sequence. |
| `paged_attention_prefill` | `kernels/lib.rs:1844` | `q [q_len,num_heads,head_dim]`, offset `(i*num_heads+h)*head_dim`; causal to `start_pos+i`. This is the clean multi-token prefill analogue of the decode bridge. |

### P1 — Sparse / CSA attention

| Kernel | CPU reference | Contract |
|---|---|---|
| `block_scores` | `sparse.rs:92` | block score = `max_head dot(q_head, mean_key_of_block) * scale` → `Vec<(usize,f32)>`. |
| `select_top_k_blocks` | `sparse.rs:183` | highest score first, ties → lower index. |
| `select_top_k_tokens` | `sparse.rs:216` | fine token top-k within candidate blocks, output ascending. |
| `sparse_attention_decode` (CSA) | `sparse.rs:426` | coarse block select + exact attention over selected tokens. |
| `sparse_attention_decode_v2` (CSA2) | `sparse.rs:489` | + fine token-level top-k. |

Needed to close the sparse-bypass gap in the GPU bridge. Triggered by GGUF
metadata `attention.sparse_top_k > 0`.

### P2 — Per-layer elementwise / normalization (best fused into surrounding kernels)

| Kernel | CPU reference | Semantics |
|---|---|---|
| `rmsnorm_inplace` | `kernels/lib.rs:1260` | `x[i] = x[i]/sqrt(mean(x²)+eps) * weight[i]`; in-place f32; short weight defaults 1.0. |
| `rope_inplace` | `kernels/lib.rs:1329` | adjacent-pair, **per head**, `angle=pos·theta^(-i/head_dim)`. |
| `rope_half_split` | `graph/attention.rs:454` | Qwen3 half-split, per head. |
| `silu_mul_into` | `kernels/lib.rs:1409` | `out[i] = silu(gate[i])*up[i]`, `silu(z)=z/(1+exp(-z))`; overflow guard at \|z\|>20. |
| QK per-head norm | `engine/mod.rs:907` `apply_qk_norm` | per-head RMSNorm on Q and K using `attn_q_norm.weight`/`attn_k_norm.weight`; auto-activated when tensors exist (Qwen3). Must be applied **before** RoPE. |

Existing PTX for `rms_norm_f32`, `rope_f32`, `silu_mul_f32` is in `cuda.rs:38,148,215` but is not wired into the LLM engine and has the RoPE first-head bug above.

### P2 — Low-bit GEMM family (dequant-and-accumulate)

`kernels/lib.rs`: `gemm_scalar:325`, `gemm:524` → `gemm_avx512:536`,
`gemm_avx2:604`, `gemm_neon:673`, `gemm_rvv:683`. `GemmParams{m,n,k,format,scale:f32}`
(`:50`), `QuantFormat` 22 variants (`:16–39`). A is always packed INT4 (2
values/byte); B packing is format-dependent; `dequant_b_byte` (`:290`) is the
central per-element decode. Also `gemm_deep::{gemm_fp8_blockwise, gemm_mxfp4}`
and `ternary_dot` (`:388`) for BitNet/TQ1/TQ2. Maps naturally to GPU
dequant→tensor-core pipelines; one uniform f32 scale per call.

### P3 — Sampling / logits post-processing

Not currently a GPU path but the largest single-vector op after the head GEMV:
fused `softmax` + top-k/top-p/min-p + seeded draw over `vocab=151936`
(`sampling/mod.rs:220`). A device kernel would remove a ~600 KB/logit D2H copy
per token.

---

## 1b. Existing device kernels and their bugs (per backend)

The GPU crate already embeds device source for **three fused ops** on four
backends — all real JIT-compiled device kernels with host fallbacks, but with
two confirmed correctness bugs you must fix:

| Op | CUDA (PTX) | ROCm (HIP) | Metal (MSL) | oneAPI (OpenCL) | Custom ASIC |
|---|---|---|---|---|---|
| `rms_norm_f32` | `cuda.rs:38` | `rocm.rs:40` | `metal.rs:34` | `intel.rs:49` | host only |
| `rope_f32` | `cuda.rs:148` | `rocm.rs:86` | `metal.rs:69` | `intel.rs:86` | host only |
| `silu_mul_f32` | `cuda.rs:215` | `rocm.rs:112` | `metal.rs:95` | `intel.rs:110` | host only |
| `paged_attention_f32` | `cuda.rs:277` | **none** | **none** | **none** | **none** |

**BUG 1 — first-head-only RoPE (CONFIRMED, all four backends).**
`try_rope_*_device` computes `pairs = head_dim.min(x_len)/2` (cuda.rs:715,
rocm.rs:383, metal.rs:673, intel.rs:771), but `x` is a concatenated
`[num_heads, head_dim]` Q/K projection. Only head 0 is rotated; every other
head is untouched → wrong attention at any position > 0. Fix: total pairs
should be `x_len/2` (cover all heads), with the **frequency index modulo
`head_dim`** (`i = (pair*2) % head_dim`) while the data index is the global
`pair*2`. The CPU reference that documents this is
`novium-virt-kernels/lib.rs:1329–1346`. No existing test catches it: all
backend tests use a single 2-element pair.

**BUG 2 — no half-split RoPE style.** All device kernels (and
`novium_virt_kernels::rope_inplace`) do Llama-style adjacent-pair
(`freq=theta^(-i/head_dim)`, pair `(i,i+1)`). Qwen3 needs half-split
(`graph/attention.rs:454`, pair `i` with `i+head_dim/2`, `freq=theta^(-2i/head_dim)`).
The `ComputeBackend::rope_f32` API has no style flag — add one or a separate kernel.

**BUG 3 — unclamped `len` in CUDA/ROCm rms_norm device paths.**
`cuda.rs:681`, `rocm.rs:352` pass `total=len` without clamping to
`input.len()`; oneAPI clamps (intel.rs:716), Metal clamps to `ibytes/4`
(metal.rs:604). Oversized `len` → OOB read/write on device.

**Policy:** do not change CPU numerics to match a device kernel; the CPU path
is the correctness oracle. Keep every device-first wrapper falling back on any
error (`tracing::warn!` + host implementation) — none should silently no-op.

**Numerical divergence note:** PTX uses `.approx` instructions
(`rsqrt.approx`, `rcp.approx`, `ex2.approx`, `cos.approx`, `sin.approx`);
HIP/MSL/OpenCL use libm (`rsqrtf`, `powf`, `cosf`); host fallback uses Rust
`powf`/`cos`/`sin`. Expect small differences, especially RoPE at large `pos`
— keep within 1e-4 logit tolerance vs llama.cpp.

**Doc inconsistency:** `cuda.rs:985` documents K/V offset as
`... + h * head_dim + d`, but PTX (`cuda.rs:326,374`) and host use
`kv_head * head_dim`. The kernel comment at `cuda.rs:268–271` is correct.

## 2. Existing backend API — what a new backend must implement

`ComputeBackend` trait (`novium-virt-gpu/src/backend.rs:24–59`) — 10 methods:
`backend_type()`, `device_name()`, `alloc(bytes)`, `copy_h2d`, `copy_d2h`,
`gemm_f32`, `rms_norm_f32`, `rope_f32`, `silu_mul_f32`, `synchronize()`.
`BackendType` (backend.rs:8): `Cuda | Rocm | Metal | OneApi | CustomAsic | Cpu`.
`paged_attention_f32` is **not** in the trait — it is an inherent
`CudaBackend` method (`cuda.rs:989`). To support ROCm/Metal/oneAPI/NPU:
1. Add a `paged_attention_f32` (and the P0/P1 kernels above) to the trait (or a
   new `AttentionBackend` trait), with a uniform signature.
2. Generalize `GpuAttentionBridge` to hold `Arc<dyn AttentionBackend>` instead
   of `CudaBackend`, and select by `ComputeBackend` enum / env.
3. Keep host fallback: any `Err` from a device kernel must be caught in
   `attention_step` and routed to `attention_from_pages` (`mod.rs:994`).

---

## 3. Correctness checklist (must pass before enabling a path)

1. **Logit parity:** all four Qwen3-0.6B GGUFs vs llama.cpp b12359 dumps —
   cosine ≥ 0.9986, argmax `12095` (`" Paris"`) for `"The capital of France is"`.
   Dumps are in `llama-ref/` (gitignored, copy from main worktree).
2. **RoPE at pos>0:** verify layer outputs against `scripts/ref_layers.py` for
   token 785 and multi-token prefix; adjacent-pair vs half-split both correct.
3. **GQA:** verify `kv_head = h / kv_mul`; a modulo mapping passed single-token
   tests but corrupted multi-token attention.
4. **Online-softmax numerics:** 1e-4 tolerance vs
   `novium_virt_kernels::paged_attention_decode`.
5. **Run the full audit:** `nve feature-check --model Qwen3-0.6B-IQ4_NL.gguf`
   — 36 checks, including `prefill_chunk_equivalence`, `decode_batch_equivalence`,
   `speculative_equivalence`, and `cluster_collectives_loopback`.
6. **Fallback integrity:** force each device call to fail (bad JIT, missing
   device) and confirm `cargo test --workspace` stays green and generation
   still produces `" Paris. The capital of…"`.

## 4. What is explicitly out of scope for this worktree

CUDA/HIP/Metal/oneAPI/NPU device code is built in the other worktree. This
worktree keeps the CPU reference (`novium-virt-kernels`) as the correctness
oracle; do not change CPU numerics to match a device kernel — fix the device
kernel. The host fallbacks in `cuda.rs` must be kept correct.
