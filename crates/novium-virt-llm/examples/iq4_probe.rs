use anyhow::Result;
use novium_virt_gpu::{ComputeBackend, CudaBackend};
use novium_virt_llm::model::gguf::GgufTensorType;

const KQ: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

fn main() -> Result<()> {
    let b = CudaBackend::new(0)?;
    let rows = 4usize;
    let k = 128usize;
    let blocks = k / 32;
    let code_off = (rows * blocks * 2 + 3) & !3;
    let mut rep = vec![0u8; code_off + rows * k];
    let mut x = vec![0f32; k];
    for i in 0..k {
        x[i] = (i as f32) / 100.0 - 0.5;
    }
    for r in 0..rows {
        for bl in 0..blocks {
            let s: u16 = 0x3c00; // fp16 1.0
            rep[r * blocks * 2 + bl * 2] = s as u8;
            rep[r * blocks * 2 + bl * 2 + 1] = (s >> 8) as u8;
            for j in 0..32 {
                let q = ((r + bl + j) % 16) as u8;
                rep[code_off + r * k + bl * 32 + j] = KQ[q as usize] as u8;
            }
        }
    }
    let wb = b.alloc(rep.len())?;
    b.copy_h2d(&rep, &wb)?;
    let xb = b.alloc(k * 4)?;
    let xbytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    b.copy_h2d(&xbytes, &xb)?;
    let yb = b.alloc(rows * 4)?;
    b.matvec_iq4nl_f32(&wb, &xb, &yb, rows, k)?;
    let mut yout = vec![0u8; rows * 4];
    b.copy_d2h(&yb, &mut yout)?;
    b.synchronize()?;
    let y: Vec<f32> = yout
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut expected = vec![0f32; rows];
    for r in 0..rows {
        for i in 0..k {
            let q = ((r + (i / 32) + i % 32) % 16) as usize;
            expected[r] += KQ[q] as f32 * x[i];
        }
    }
    println!("GPU {:?}", y);
    println!("EXP {:?}", expected);

    // Probe expansion + small-M GEMM against the same reference.
    let eb = b.alloc(rep.len())?;
    b.copy_h2d(&rep, &eb)?;
    let ob = b.alloc(rows * k * 4)?;
    b.expand_iq4_f32(&eb, &ob, rows * k, code_off)?;
    let mut eout = vec![0u8; rows * k * 4];
    b.copy_d2h(&ob, &mut eout)?;
    b.synchronize()?;
    let ef: Vec<f32> = eout
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut exp_flat = vec![0f32; rows * k];
    for r in 0..rows {
        for i in 0..k {
            let q = ((r + (i / 32) + i % 32) % 16) as usize;
            exp_flat[r * k + i] = KQ[q] as f32;
        }
    }
    let maxe = ef
        .iter()
        .zip(&exp_flat)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    println!("EXPAND max_err={maxe} first={:?} vs {:?}", &ef[..4], &exp_flat[..4]);

    // Probe small-M GEMM: C[m,n] = A[m,k] * W[n,k]^T.
    let m = 2usize;
    let av = vec![0.5f32; m * k];
    let abytes: Vec<u8> = av.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ab = b.alloc(abytes.len())?;
    b.copy_h2d(&abytes, &ab)?;
    let cb = b.alloc(m * rows * 4)?;
    b.gemm_iq4_smallm(&eb, &ab, &cb, m, rows, k)?;
    let mut cout = vec![0u8; m * rows * 4];
    b.copy_d2h(&cb, &mut cout)?;
    b.synchronize()?;
    let cv: Vec<f32> = cout
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut ce = vec![0f32; m * rows];
    for r in 0..rows {
        for mi in 0..m {
            for i in 0..k {
                let q = ((r + (i / 32) + i % 32) % 16) as usize;
                ce[mi * rows + r] += KQ[q] as f32 * av[mi * k + i];
            }
        }
    }
    println!("GEMM m0 {:?} vs {:?}", &cv[..rows], &ce[..rows]);
    println!("GEMM m1 {:?} vs {:?}", &cv[rows..2*rows], &ce[rows..2*rows]);

    // Real model tensor: compare repack-expanded values with the reference
    // dequantizer on the first few blocks.
    let model = novium_virt_llm::model::Model::load("Qwen3-0.6B-IQ4_NL.gguf")?;
    let name = model.tensor_name(0, "attn_q.weight");
    let info = model.reader().find_tensor(&name).unwrap();
    let raw = model.tensor_owned(&name).unwrap();
    let n = 64usize * 32;
    let rep = novium_virt_llm::engine::gpu_inference::repack_iq4nl_planar(&raw, info.num_elements() as usize)?;
    let dq = novium_virt_llm::model::quant::dequantize(info.tensor_type, &raw[..n * 18], n)?;
    let code_off = ((info.num_elements() as usize / 32 * 2) + 3) & !3;
    let mut maxe = 0f32;
    for i in 0..n {
        let s = u16::from_le_bytes([rep[(i / 32) * 2], rep[(i / 32) * 2 + 1]]);
        let d = novium_virt_llm::engine::gpu_inference::f16_to_f32(s);
        let v = d * (rep[code_off + i] as i8) as f32;
        maxe = maxe.max((v - dq[i]).abs());
    }
    println!("REAL repack max_err={maxe} sample rep={:?} dq={:?}",
        (0..4).map(|i| rep[code_off+i] as i8 as f32).collect::<Vec<_>>(), &dq[..4]);

    // Q6K planar head probe against the CPU dequantizer on real bytes.
    let hname = model.tensor_name(0, "embed");
    let hraw = model.tensor_owned(&hname).unwrap();
    let hrows = 4usize;
    let hk = 1024usize;
    let hbytes = hrows * (hk / 256) * 210;
    let rep = novium_virt_llm::engine::gpu_inference::repack_q6k_planar(&hraw[..hbytes], hrows*hk)?;
    let hb = b.alloc(rep.len())?;
    b.copy_h2d(&rep, &hb)?;
    let hx = vec![0.25f32; hk];
    let hxb: Vec<u8> = hx.iter().flat_map(|v| v.to_le_bytes()).collect();
    let hxb_dev = b.alloc(hxb.len())?;
    b.copy_h2d(&hxb, &hxb_dev)?;
    let hyb = b.alloc(hrows * 4)?;
    b.matvec_q6k_planar_f32(&hb, &hxb_dev, &hyb, hrows, hk)?;
    let mut hyout = vec![0u8; hrows * 4];
    b.copy_d2h(&hyb, &mut hyout)?;
    b.synchronize()?;
    let hy: Vec<f32> = hyout.chunks_exact(4).map(|c| f32::from_le_bytes([c[0],c[1],c[2],c[3]])).collect();
    let hdq = novium_virt_llm::model::quant::dequantize(GgufTensorType::Q6K, &hraw[..hbytes], hrows*hk)?;
    let hco = 512usize;
    let mut qerr = 0f32;
    for i in 0..16 {
        let sc = u16::from_le_bytes([rep[(i/16)*2], rep[(i/16)*2+1]]);
        let d = novium_virt_llm::engine::gpu_inference::f16_to_f32(sc);
        let v = d * (rep[hco+i] as i8) as f32;
        qerr = qerr.max((v - hdq[i]).abs());
    }

    let mut hexp = vec![0f32; hrows];
    for r in 0..hrows { for i in 0..hk { hexp[r] += hdq[r*hk+i]*hx[i]; } }
    println!("Q6K repack err={qerr} rep_codes={:?} dq={:?}", (0..4).map(|i| rep[hco+i] as i8).collect::<Vec<_>>(), &hdq[..4]);
    println!("Q6K planar GPU {:?} EXP {:?}", &hy[..4], &hexp[..4]);
    Ok(())
}
