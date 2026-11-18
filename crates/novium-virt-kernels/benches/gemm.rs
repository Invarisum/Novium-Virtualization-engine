use criterion::{black_box, criterion_group, criterion_main, Criterion};
use novium_virt_kernels::{gemm, GemmParams, QuantFormat};

fn bench_gemm_int4_256(c: &mut Criterion) {
    let m = 64;
    let n = 64;
    let k = 256;
    let k_packed = k / 2;
    let n_packed = (n + 1) / 2;
    let a: Vec<u8> = (0..m * k_packed).map(|i| (i % 256) as u8).collect();
    let b: Vec<u8> = (0..k * n_packed).map(|i| ((i * 7) % 256) as u8).collect();
    let mut out = vec![0.0f32; m * n];
    let params = GemmParams::new(m, n, k, QuantFormat::Int4);

    c.bench_function("gemm_int4_64x64x256", |bench| {
        bench.iter(|| {
            gemm(
                black_box(&a),
                black_box(&b),
                black_box(&mut out),
                black_box(&params),
            );
        });
    });
}

fn bench_gemm_int4_1024(c: &mut Criterion) {
    let m = 128;
    let n = 128;
    let k = 1024;
    let k_packed = k / 2;
    let n_packed = (n + 1) / 2;
    let a: Vec<u8> = (0..m * k_packed).map(|i| (i % 256) as u8).collect();
    let b: Vec<u8> = (0..k * n_packed).map(|i| ((i * 7) % 256) as u8).collect();
    let mut out = vec![0.0f32; m * n];
    let params = GemmParams::new(m, n, k, QuantFormat::Int4);

    c.bench_function("gemm_int4_128x128x1024", |bench| {
        bench.iter(|| {
            gemm(
                black_box(&a),
                black_box(&b),
                black_box(&mut out),
                black_box(&params),
            );
        });
    });
}

criterion_group!(benches, bench_gemm_int4_256, bench_gemm_int4_1024);
criterion_main!(benches);
