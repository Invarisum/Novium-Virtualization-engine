use novium_virt_llm::model::gguf::GgufReader;

fn main() -> anyhow::Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "Qwen3-0.6B-IQ4_NL.gguf".into());
    let r = GgufReader::open(&path)?;
    for name in [
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "output.weight",
    ] {
        if let Some(t) = r.find_tensor(name) {
            println!(
                "{name}: type={:?} dims={:?} bytes={}",
                t.tensor_type,
                t.dimensions,
                t.byte_size()
            );
        } else {
            println!("{name}: NOT FOUND");
        }
    }
    Ok(())
}
