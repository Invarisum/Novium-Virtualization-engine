use criterion::{black_box, criterion_group, criterion_main, Criterion};
use novium_virt_kernels::gemm_deep::{
    dequant_e4m3, gemm_fp8_blockwise, quantize_fp8_matrix,
};
use novium_virt_kernels::sparse::{flash_attention_varlen, sparse_attention_decode};
use novium_virt_kernels::{matmul_f32, paged_attention_decode};

fn pseudo(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / (1u32 << 23) as f32) * 2.0 - 1.0
        })
        .collect()
}

// ---------------------------------------------------------------------------
// FP8 blockwise GEMM vs scalar matmul
// ---------------------------------------------------------------------------

/// Naive scalar blockwise-dequant GEMM used as the baseline.
fn scalar_fp8_gemm(
    a: &[u8],
    b: &[u8],
    a_s: &[f32],
    b_s: &[f32],
    m: usize,
    n: usize,
    k: usize,
    bk: usize,
) -> Vec<f32> {
    let num_kb = (k + bk - 1) / bk;
    let mut out = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mb = i / bk;
            let nb = j / bk;
            let mut acc = 0.0f32;
            for kk in 0..k {
                let kb = kk / bk;
                let av = dequant_e4m3(a[i * k + kk]) * a_s[mb * num_kb + kb];
                let bv = dequant_e4m3(b[j * k + kk]) * b_s[nb * num_kb + kb];
                acc += av * bv;
            }
            out[i * n + j] = acc;
        }
    }
    out
}

fn bench_fp8_gemm(c: &mut Criterion) {
    let (m, n, k, bk) = (64usize, 64usize, 128usize, 64usize);
    let a_f = pseudo(m * k, 1);
    let b_f = pseudo(n * k, 2);
    let (a_q, a_s) = quantize_fp8_matrix(&a_f, m, k, bk);
    let (b_q, b_s) = quantize_fp8_matrix(&b_f, n, k, bk);

    // Also dequantize once to f32 for the plain matmul_f32 baseline.
    let num_kb = (k + bk - 1) / bk;
    let a_deq: Vec<f32> = (0..m * k)
        .map(|idx| {
            let i = idx / k;
            let kk = idx % k;
            dequant_e4m3(a_q[idx]) * a_s[(i / bk) * num_kb + kk / bk]
        })
        .collect();
    let b_deq: Vec<f32> = (0..n * k)
        .map(|idx| {
            let j = idx / k;
            let kk = idx % k;
            dequant_e4m3(b_q[idx]) * b_s[(j / bk) * num_kb + kk / bk]
        })
        .collect();
    let mut c_out = vec![0.0f32; m * n];

    c.bench_function("gemm_fp8_blockwise_64x64x128", |bench| {
        bench.iter(|| {
            black_box(gemm_fp8_blockwise(
                black_box(&a_q),
                black_box(&b_q),
                black_box(&a_s),
                black_box(&b_s),
                m,
                n,
                k,
                bk,
            ));
        });
    });

    c.bench_function("gemm_fp8_scalar_64x64x128", |bench| {
        bench.iter(|| {
            black_box(scalar_fp8_gemm(
                black_box(&a_q),
                black_box(&b_q),
                black_box(&a_s),
                black_box(&b_s),
                m,
                n,
                k,
                bk,
            ));
        });
    });

    c.bench_function("matmul_f32_dequant_64x64x128", |bench| {
        bench.iter(|| {
            matmul_f32(
                black_box(&a_deq),
                black_box(&b_deq),
                black_box(&mut c_out),
                m,
                n,
                k,
            );
        });
    });
}

// ---------------------------------------------------------------------------
// Sparse attention vs dense paged attention
// ---------------------------------------------------------------------------

fn bench_sparse_attention(c: &mut Criterion) {
    let tpb = 16usize;
    let blocks = 8usize;
    let head_dim = 64usize;
    let nh = 8usize;
    let nkv = 2usize;
    let kv_dim = nkv * head_dim;
    let pos = blocks * tpb - 1; // attend the whole KV cache
    let q = pseudo(nh * head_dim, 3);
    let per_block = tpb * kv_dim;
    let k = pseudo(blocks * per_block, 4);
    let v = pseudo(blocks * per_block, 5);
    let table: Vec<usize> = (0..blocks).rev().collect();
    let scale = 1.0 / (head_dim as f32).sqrt();
    let top_k_blocks = 4usize;

    c.bench_function("sparse_attention_decode_csa_top4", |bench| {
        bench.iter(|| {
            black_box(sparse_attention_decode(
                black_box(&q),
                black_box(&k),
                black_box(&v),
                black_box(&table),
                tpb,
                kv_dim,
                head_dim,
                nh,
                nkv,
                pos,
                top_k_blocks,
                scale,
            ));
        });
    });

    c.bench_function("paged_attention_decode_dense", |bench| {
        bench.iter(|| {
            black_box(paged_attention_decode(
                black_box(&q),
                black_box(&k),
                black_box(&v),
                black_box(&table),
                tpb,
                kv_dim,
                head_dim,
                nh,
                nkv,
                pos,
                scale,
            ));
        });
    });
}

// ---------------------------------------------------------------------------
// Varlen flash vs naive per-sequence attention
// ---------------------------------------------------------------------------

fn naive_varlen(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_lens: &[usize],
    kv_lens: &[usize],
    d: usize,
    scale: f32,
) -> Vec<f32> {
    let mut out = Vec::new();
    let (mut qo, mut ko) = (0usize, 0usize);
    for (&ql, &kvl) in q_lens.iter().zip(kv_lens.iter()) {
        // Naive materialized-softmax reference via the split flash helpers.
        let scores = novium_virt_kernels::flash_attention_qk(
            &q[qo * d..(qo + ql) * d],
            &k[ko * d..(ko + kvl) * d],
            d,
            scale,
        );
        let piece = novium_virt_kernels::flash_attention_output(
            &v[ko * d..(ko + kvl) * d],
            &scores,
            d,
            ql,
        );
        out.extend_from_slice(&piece);
        qo += ql;
        ko += kvl;
    }
    out
}

fn bench_varlen_flash(c: &mut Criterion) {
    let d = 32usize;
    let q_lens = [32usize, 16, 8, 24];
    let kv_lens = [64usize, 32, 16, 48];
    let total_q: usize = q_lens.iter().sum();
    let total_kv: usize = kv_lens.iter().sum();
    let q = pseudo(total_q * d, 6);
    let k = pseudo(total_kv * d, 7);
    let v = pseudo(total_kv * d, 8);
    let scale = 1.0 / (d as f32).sqrt();

    c.bench_function("flash_attention_varlen_packed", |bench| {
        bench.iter(|| {
            black_box(flash_attention_varlen(
                black_box(&q),
                black_box(&k),
                black_box(&v),
                black_box(&q_lens),
                black_box(&kv_lens),
                d,
                scale,
            ));
        });
    });

    c.bench_function("flash_attention_varlen_naive", |bench| {
        bench.iter(|| {
            black_box(naive_varlen(
                black_box(&q),
                black_box(&k),
                black_box(&v),
                black_box(&q_lens),
                black_box(&kv_lens),
                d,
                scale,
            ));
        });
    });
}

criterion_group!(benches, bench_fp8_gemm, bench_sparse_attention, bench_varlen_flash);
criterion_main!(benches);
