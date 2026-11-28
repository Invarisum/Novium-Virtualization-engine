//! Thin Rust launchers for the v2 CUDA kernels in `cxx/cuda/v2_kernels.cu`.
//! All of them require `--features cuda-fatbin` at runtime (the kernels are
//! compiled into `cxx/cuda/kernels.fatbin`).

use anyhow::Result;
use std::ffi::c_void;

use crate::{CudaBackend, DmaBuf};

fn p(b: &DmaBuf) -> *const c_void {
    b.as_ptr() as *const c_void
}
fn vp(x: *const c_void) -> *const c_void {
    &x as *const *const c_void as *const c_void
}
fn vu(x: &u32) -> *const c_void {
    x as *const u32 as *const c_void
}
fn vf(x: &f32) -> *const c_void {
    x as *const f32 as *const c_void
}
fn grid(n: usize, block: u32) -> (u32, u32, u32) {
    (((n as u32) + block - 1) / block, 1, 1)
}
const BLK: u32 = 256;

impl CudaBackend {
    /// f16 GEMV, one thread per output row (fatbin-resident).
    pub fn v2_matvec_f16_f32(
        &self, w: &DmaBuf, x: &DmaBuf, y: &DmaBuf, rows: usize, k: usize,
    ) -> Result<()> {
        if rows == 0 || k == 0 { return Ok(()); }
        let wp = p(w);
        let xp = p(x);
        let yp = p(y);
        let r = rows as u32;
        let kk = k as u32;
        unsafe {
            self.launch_v2_kernel(
                "v2_matvec_f16_f32",
                (((rows as u32 + 127) / 128), 1, 1),
                (128, 1, 1),
                &[vp(wp), vp(xp), vp(yp), vu(&r), vu(&kk)],
                0,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn v2_rms_norm_f32(
        &self, x: &DmaBuf, w: &DmaBuf, y: &DmaBuf, n: u32, weight_len: u32,
        rows: u32, total: u32, eps: f32,
    ) -> Result<()> {
        let xp = p(x);
        let wp = p(w);
        let yp = p(y);
        unsafe {
            self.launch_v2_kernel(
                "rms_norm_f32",
                (((rows + 127) / 128), 1, 1), (128, 1, 1),
                &[
                    vp(xp), vp(wp), vp(yp), vu(&n), vu(&weight_len),
                    vu(&rows), vu(&total), vf(&eps),
                ], 0,
            )
        }
    }

    pub fn v2_silu_mul_f32(
        &self, g: &DmaBuf, u: &DmaBuf, y: &DmaBuf, n: usize,
    ) -> Result<()> {
        let gp = p(g);
        let up = p(u);
        let yp = p(y);
        let n = n as u32;
        unsafe {
            self.launch_v2_kernel(
                "silu_mul_f32", grid(n as usize, BLK), (BLK, 1, 1),
                &[vp(gp), vp(up), vp(yp), vu(&n)], 0,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn v2_paged_attention_f32(
        &self, q: &DmaBuf, k: &DmaBuf, v: &DmaBuf, table: &DmaBuf, out: &DmaBuf,
        tpb: u32, kv_dim: u32, head_dim: u32, heads: u32, kv_heads: u32, pos: u32,
    ) -> Result<()> {
        let qp = p(q);
        let kp = p(k);
        let vp2 = p(v);
        let tp = p(table);
        let op = p(out);
        unsafe {
            self.launch_v2_kernel(
                "paged_attention_f32", (heads, 1, 1), (32, 1, 1),
                &[
                    vp(qp), vp(kp), vp(vp2), vp(tp), vp(op), vu(&tpb),
                    vu(&kv_dim), vu(&head_dim), vu(&heads), vu(&kv_heads), vu(&pos),
                ], 0,
            )
        }
    }

    pub fn v2_add_f32(&self, a: &DmaBuf, b: &DmaBuf, y: &DmaBuf, n: usize) -> Result<()> {
        let ap = p(a);
        let bp = p(b);
        let yp = p(y);
        let n = n as u32;
        unsafe {
            self.launch_v2_kernel(
                "v2_add_f32", grid(n as usize, BLK), (BLK, 1, 1),
                &[vp(ap), vp(bp), vp(yp), vu(&n)], 0,
            )
        }
    }

    pub fn v2_argmax_f32(&self, x: &DmaBuf, idx: &DmaBuf, val: &DmaBuf, n: usize) -> Result<()> {
        let xp = p(x);
        let ip = p(idx);
        let vp2 = p(val);
        let n = n as u32;
        unsafe {
            self.launch_v2_kernel(
                "v2_argmax_f32", grid(n as usize, BLK), (BLK, 1, 1),
                &[vp(xp), vp(ip), vp(vp2), vu(&n)], 0,
            )
        }
    }

    /// Q4_K bytes -> f16 (256 weights per 144-byte block).
    pub fn v2_dequant_q4k_f16(&self, src: &DmaBuf, dst: &DmaBuf, elements: usize) -> Result<()> {
        if elements == 0 {
            return Ok(());
        }
        let blocks = elements / 256;
        let sp = p(src);
        let dp = p(dst);
        let nb = blocks as u32;
        unsafe {
            self.launch_v2_kernel(
                "v2_dequant_q4k_f16",
                grid(blocks, BLK),
                (BLK, 1, 1),
                &[vp(sp), vp(dp), vu(&nb)],
                0,
            )
        }
    }

    /// Q8_0 bytes -> f16 (32 weights per 34-byte block).
    pub fn v2_dequant_q8_0_f16(&self, src: &DmaBuf, dst: &DmaBuf, elements: usize) -> Result<()> {
        if elements == 0 { return Ok(()); }
        let blocks = elements / 32;
        let sp = p(src);
        let dp = p(dst);
        let nb = blocks as u32;
        unsafe {
            self.launch_v2_kernel(
                "v2_dequant_q8_0_f16",
                grid(blocks, BLK),
                (BLK, 1, 1),
                &[vp(sp), vp(dp), vu(&nb)],
                0,
            )
        }
    }

    /// NeoX RoPE on the tail `rope` dims of every head, for `rows` token rows.
    pub fn v2_rope_tail_f32(
        &self,
        x: &DmaBuf,
        pos: u32,
        stride: u32,
        rope: u32,
        heads: u32,
        theta: f32,
        rows: u32,
    ) -> Result<()> {
        let xp = p(x);
        unsafe {
            self.launch_v2_kernel(
                "v2_rope_tail_f32",
                ((heads + 31) / 32, rows, 1),
                (32, rope / 2, 1),
                &[
                    vp(xp),
                    vu(&stride),
                    vu(&rope),
                    vu(&heads),
                    vu(&pos),
                    vf(&theta),
                    vu(&rows),
                ],
                0,
            )
        }
    }

    pub fn v2_rope_head_f32(
        &self, x: &DmaBuf, off: u32, stride: u32, rope: u32, heads: u32,
        pos: u32, theta: f32, rows: u32,
    ) -> Result<()> {
        let xp = p(x);
        unsafe {
            self.launch_v2_kernel(
                "v2_rope_head_f32",
                ((heads + 31) / 32, rows, 1),
                (32, rope / 2, 1),
                &[
                    vp(xp), vu(&off), vu(&stride), vu(&rope),
                    vu(&heads), vu(&pos), vf(&theta), vu(&rows),
                ],
                0,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn v2_mla_attn_f32(
        &self,
        q_abs: &DmaBuf,
        q_rope: &DmaBuf,
        latent: &DmaBuf,
        out: &DmaBuf,
        sq: &DmaBuf,
        sr: &DmaBuf,
        spart: &DmaBuf,
        sacc: &DmaBuf,
        heads: u32,
        kv_heads: u32,
        qlora: u32,
        rope: u32,
        pos0: u32,
        rows: u32,
        scale: f32,
    ) -> Result<()> {
        let qap = p(q_abs);
        let qrp = p(q_rope);
        let lp = p(latent);
        let op = p(out);
        let sqp = p(sq);
        let srp = p(sr);
        let spp = p(spart);
        let sap = p(sacc);
        unsafe {
            self.launch_v2_kernel(
                "v2_mla_attn_f32",
                (heads, rows, 1),
                (BLK, 1, 1),
                &[
                    vp(qap), vp(qrp), vp(lp), vp(op),
                    vp(sqp), vp(srp), vp(spp), vp(sap),
                    vu(&heads), vu(&kv_heads), vu(&qlora),
                    vu(&rope), vu(&pos0), vu(&rows), vf(&scale),
                ],
                0,
            )
        }
    }

    pub fn v2_ssm_conv_f32(
        &self,
        x: &DmaBuf,
        w: &DmaBuf,
        y: &DmaBuf,
        channels: u32,
        d_conv: u32,
        rows: u32,
    ) -> Result<()> {
        let xp = p(x);
        let wp = p(w);
        let yp = p(y);
        unsafe {
            self.launch_v2_kernel(
                "v2_ssm_conv_f32",
                grid(channels as usize, BLK),
                (BLK, 1, 1),
                &[
                    vp(xp), vp(wp), vp(yp),
                    vu(&channels), vu(&d_conv), vu(&rows),
                ],
                0,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn v2_gdn_f32(
        &self,
        q: &DmaBuf,
        k: &DmaBuf,
        v: &DmaBuf,
        g: &DmaBuf,
        b: &DmaBuf,
        s: &DmaBuf,
        out: &DmaBuf,
        s_out: &DmaBuf,
        s_dim: u32,
        h_k: u32,
        h_v: u32,
        kda: bool,
        rows: u32,
    ) -> Result<()> {
        let qp = p(q);
        let kp = p(k);
        let vptr = p(v);
        let gp = p(g);
        let bp = p(b);
        let sp = p(s);
        let op = p(out);
        let sop = p(s_out);
        let kda = kda as u32;
        unsafe {
            self.launch_v2_kernel(
                "v2_gdn_f32",
                (h_v, 1, 1),
                (256, 1, 1),
                &[
                    vp(qp), vp(kp), vp(vptr), vp(gp),
                    vp(bp), vp(sp), vp(op), vp(sop),
                    vu(&s_dim), vu(&h_k), vu(&h_v), vu(&kda),
                    vu(&rows),
                ],
                0,
            )
        }
    }

    pub fn v2_sigmoid_f32(&self, x: &DmaBuf, y: &DmaBuf, n: usize) -> Result<()> {
        let xp = p(x);
        let yp = p(y);
        let n = n as u32;
        unsafe {
            self.launch_v2_kernel(
                "v2_sigmoid_f32",
                grid(n as usize, BLK),
                (BLK, 1, 1),
                &[vp(xp), vp(yp), vu(&n)],
                0,
            )
        }
    }

    pub fn v2_l2norm_f32(
        &self,
        x: &DmaBuf,
        y: &DmaBuf,
        head_dim: u32,
        heads: u32,
        eps: f32,
    ) -> Result<()> {
        let xp = p(x);
        let yp = p(y);
        unsafe {
            self.launch_v2_kernel(
                "v2_l2norm_f32",
                ((heads + BLK - 1) / BLK, 1, 1),
                (BLK, 1, 1),
                &[
                    vp(xp), vp(yp), vu(&head_dim),
                    vu(&heads), vf(&eps),
                ],
                0,
            )
        }
    }

    pub fn v2_mul_f32(&self, a: &DmaBuf, b: &DmaBuf, y: &DmaBuf, n: usize) -> Result<()> {
        let ap = p(a);
        let bp = p(b);
        let yp = p(y);
        let n = n as u32;
        unsafe {
            self.launch_v2_kernel(
                "v2_mul_f32",
                grid(n as usize, BLK),
                (BLK, 1, 1),
                &[vp(ap), vp(bp), vp(yp), vu(&n)],
                0,
            )
        }
    }

    pub fn v2_silu_f32(&self, x: &DmaBuf, y: &DmaBuf, n: usize) -> Result<()> {
        let xp = p(x);
        let yp = p(y);
        let n = n as u32;
        unsafe {
            self.launch_v2_kernel(
                "v2_silu_f32",
                grid(n as usize, BLK),
                (BLK, 1, 1),
                &[vp(xp), vp(yp), vu(&n)],
                0,
            )
        }
    }

    pub fn v2_softplus_f32(&self, x: &DmaBuf, y: &DmaBuf, n: usize) -> Result<()> {
        let xp = p(x);
        let yp = p(y);
        let n = n as u32;
        unsafe {
            self.launch_v2_kernel(
                "v2_softplus_f32",
                grid(n as usize, BLK),
                (BLK, 1, 1),
                &[vp(xp), vp(yp), vu(&n)],
                0,
            )
        }
    }

    pub fn v2_rms_norm_heads(
        &self, x: &DmaBuf, w: &DmaBuf, y: &DmaBuf, dim: u32, heads: u32, eps: f32,
    ) -> Result<()> {
        let xp = p(x);
        let wp = p(w);
        let yp = p(y);
        unsafe {
            self.launch_v2_kernel(
                "v2_rms_norm_heads",
                ((heads + BLK - 1) / BLK, 1, 1),
                (BLK, 1, 1),
                &[vp(xp), vp(wp), vp(yp), vu(&dim), vu(&heads), vf(&eps)],
                0,
            )
        }
    }

    pub fn v2_norm_gated_heads(
        &self, x: &DmaBuf, w: &DmaBuf, gate: &DmaBuf, y: &DmaBuf,
        dim: u32, heads: u32, eps: f32,
    ) -> Result<()> {
        let xp = p(x);
        let wp = p(w);
        let gp = p(gate);
        let yp = p(y);
        unsafe {
            self.launch_v2_kernel(
                "v2_norm_gated_heads",
                ((heads + BLK - 1) / BLK, 1, 1),
                (BLK, 1, 1),
                &[
                    vp(xp), vp(wp), vp(gp), vp(yp), vu(&dim), vu(&heads), vf(&eps),
                ],
                0,
            )
        }
    }
}
