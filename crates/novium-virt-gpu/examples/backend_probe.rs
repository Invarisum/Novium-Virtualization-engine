//! Step-by-step probe of the real CudaBackend on a T4. Each step prints,
//! so the first call that returns CUDA error 700 is unambiguous.
use novium_virt_gpu::{ComputeBackend, CudaBackend};

fn main() {
    let steps: Vec<String> = std::env::var("NVE_PROBE_STEPS")
        .unwrap_or_else(|_| "7".to_string())
        .split(',')
        .map(|s| s.to_string())
        .collect();
    let max: usize = steps[0].parse().unwrap_or(7);

    let b = match CudaBackend::new(0) {
        Ok(b) => b,
        Err(e) => {
            println!("STEP 0 new FAILED: {e}");
            return;
        }
    };
    println!("STEP 0 new OK: {}", b.device_name());
    if max < 1 { return; }

    let a = match b.alloc(16) {
        Ok(v) => v,
        Err(e) => { println!("STEP 1 alloc FAILED: {e}"); return; }
    };
    println!("STEP 1 alloc OK");
    if max < 2 { return; }

    if let Err(e) = b.copy_h2d(&[1u8; 16], &a) {
        println!("STEP 2 copy_h2d FAILED: {e}");
        return;
    }
    println!("STEP 2 copy_h2d OK");
    if max < 3 { return; }

    let out = match b.alloc(16) {
        Ok(v) => v,
        Err(e) => { println!("STEP 3 alloc2 FAILED: {e}"); return; }
    };
    println!("STEP 3 alloc2 OK");
    if max < 4 { return; }

    let kernel = std::env::var("NVE_PROBE_KERNEL").unwrap_or_else(|_| "v2".to_string());
    let step4 = if kernel == "matvec" {
        b.matvec_f16_f32(&a, &a, &out, 1, 4)
    } else {
        b.v2_silu_f32(&a, &out, 4)
    };
    if let Err(e) = step4 {
        println!("STEP 4 {kernel} FAILED: {e}");
        return;
    }
    println!("STEP 4 {kernel} OK");
    if max < 5 { return; }

    if let Err(e) = b.copy_h2d(&[2u8; 16], &a) {
        println!("STEP 5 copy_h2d after kernel FAILED: {e}");
        return;
    }
    println!("STEP 5 copy_h2d after kernel OK");
    if max < 6 { return; }

    let a2 = match b.alloc(16) {
        Ok(v) => v,
        Err(e) => { println!("STEP 6 alloc after kernel FAILED: {e}"); return; }
    };
    println!("STEP 6 alloc after kernel OK");
    if max < 7 { return; }

    if let Err(e) = b.v2_silu_f32(&a2, &out, 4) {
        println!("STEP 7 second kernel FAILED: {e}");
        return;
    }
    println!("STEP 7 second kernel OK");
    println!("PROBE COMPLETE");
}
