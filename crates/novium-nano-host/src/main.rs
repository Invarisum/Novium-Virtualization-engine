//! Tiny CLI for the nano engine. No tokenizer is bundled: generated token ids
//! are printed verbatim.
//!
//! Usage: `nve-nano <model.gguf> [max_tokens]`

use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let model = PathBuf::from(
        args.next()
            .ok_or_else(|| anyhow::anyhow!("usage: nve-nano <model.gguf> [max_tokens]"))?,
    );
    let max_tokens: usize = match args.next() {
        Some(raw) => raw
            .to_string_lossy()
            .parse()
            .map_err(|e| anyhow::anyhow!("invalid max_tokens: {e}"))?,
        None => 64,
    };
    if args.next().is_some() {
        anyhow::bail!("usage: nve-nano <model.gguf> [max_tokens]");
    }

    let mut engine = novium_nano_host::load_file(&model)?;
    // No tokenizer dependency: start from an empty prompt and print raw ids.
    let prompt: [u32; 0] = [];
    let tokens = novium_nano_host::generate(&mut engine, &prompt, max_tokens)?;

    for (i, token) in tokens.iter().enumerate() {
        if i != 0 {
            print!(" ");
        }
        print!("{token}");
    }
    println!();

    Ok(())
}
