//! Fixed-context decode profiling sweep for the CUDA path.
//! NVE_PROFILE=1 enables per-step category timings; NVE_GPU_SYNC_EACH=1
//! serializes launches so the categories are attributable.
use novium_virt_llm::engine::gpu_inference::GpuInferenceEngine;
use novium_virt_llm::Model;

fn main() -> anyhow::Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "Qwen3-0.6B-IQ4_NL.gguf".into());
    let model = Model::load(&path)?;
    let mut gpu = GpuInferenceEngine::new(&model)?;
    let base = [785u32, 6722, 315, 9625, 374];
    for &len in &[1usize, 32, 64, 105, 128] {
        let prompt: Vec<u32> = (0..len).map(|i| base[i % base.len()]).collect();
        for (pos, &t) in prompt.iter().enumerate() {
            gpu.forward(t, pos)?;
        }
        for i in 0..2 {
            gpu.forward(0, len + i)?;
        }
        eprintln!("CTX {len} START");
        for i in 0..16 {
            gpu.forward(0, len + 2 + i)?;
        }
        eprintln!("CTX {len} DONE");
    }
    Ok(())
}
