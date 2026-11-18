//! `std` host bindings for the `novium-nano` `no_std` inference engine.
//!
//! This crate is deliberately thin: it does the file I/O, error translation
//! and reporting that a bare-metal/WASM build of `novium-nano` cannot do.
//! The engine itself lives in `novium-nano`.

use novium_nano::{NanoEngine, NanoError};

/// Maximum number of token ids [`generate`] can return from one call.
pub const GENERATE_BUFFER_TOKENS: usize = 256;

/// The single geometry that ships as the supported WASM default:
/// `DIM=64, HIDDEN=128, LAYERS=1, HEADS=1, KV_DIM=64, VOCAB=256, CTX=64`.
pub type Nano = NanoEngine<64, 128, 1, 1, 64, 256, 64>;

// Compile-time assertion: `Nano` must stay exactly the geometry advertised as
// the supported WASM default. The function signature below only type-checks
// when the alias and the canonical geometry are the *same* concrete type, so
// any drift between them becomes a compile error instead of a silent change.
const _: () = {
    fn assert_wasm_default(engine: Nano) -> NanoEngine<64, 128, 1, 1, 64, 256, 64> {
        engine
    }
    let _ = assert_wasm_default;
};

// Geometry constants, kept in sync with `Nano` above, used by the reporter.
const DIM: usize = 64;
const HIDDEN: usize = 128;
const LAYERS: usize = 1;
const HEADS: usize = 1;
const KV_DIM: usize = 64;
const VOCAB: usize = 256;
const CTX: usize = 64;

/// Map a `NanoError` into an `anyhow` error using its `Debug` representation,
/// the only formatting trait the `no_std` engine is required to implement.
fn nano_err(e: NanoError) -> anyhow::Error {
    anyhow::anyhow!("{}", format!("{e:?}"))
}

/// Read a GGUF model from `path` and load it into a fresh [`Nano`] engine.
pub fn load_file(path: impl AsRef<std::path::Path>) -> anyhow::Result<Nano> {
    let path = path.as_ref();
    let bytes = std::fs::read(path)
        .map_err(|e| anyhow::anyhow!("failed to read {}: {e}", path.display()))?;

    let mut engine = Nano::new();
    engine.load(&bytes).map_err(nano_err)?;
    Ok(engine)
}

/// Run a generation step from `prompt`, returning at most `max_tokens` ids.
///
/// The engine is reset first so repeated calls are independent. Output is
/// buffered in a fixed [`GENERATE_BUFFER_TOKENS`]-token stack array and then
/// trimmed to the number of tokens the engine actually produced.
pub fn generate(engine: &mut Nano, prompt: &[u32], max_tokens: usize) -> anyhow::Result<Vec<u32>> {
    let mut out = [0u32; GENERATE_BUFFER_TOKENS];
    engine.reset();
    let written = engine
        .infer(prompt, max_tokens, &mut out)
        .map_err(nano_err)?;
    Ok(out[..written.min(out.len())].to_vec())
}

/// Human-readable byte count using binary (1024-based) units.
fn human_bytes(n: usize) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = n as f64;
    let mut unit = 0usize;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{} {}", n, UNITS[unit])
    } else {
        format!("{value:.2} {}", UNITS[unit])
    }
}

/// Return a human-readable memory report for the WASM-default geometry.
///
/// The KV-cache size is authoritative (reported by the engine itself);
/// weight and static sizes are derived from the geometry with a documented
/// f16 parameter estimate.
pub fn memory_report() -> String {
    const BYTES_PER_PARAM: usize = 2; // f16 weights

    let embed_params = VOCAB * DIM + CTX * DIM;
    let attn_params = DIM * HIDDEN + KV_DIM * HIDDEN + KV_DIM * HIDDEN + HIDDEN * DIM;
    let ffn_params = HIDDEN * (4 * HIDDEN) + (4 * HIDDEN) * HIDDEN;
    let weight_bytes = (embed_params + LAYERS * (attn_params + ffn_params)) * BYTES_PER_PARAM;

    let kv_bytes = Nano::kv_bytes();
    let static_bytes = core::mem::size_of::<Nano>();

    format!(
        "novium-nano memory report (dim={DIM}, hidden={HIDDEN}, layers={LAYERS}, \
         heads={HEADS}, kv_dim={KV_DIM}, vocab={VOCAB}, ctx={CTX})\n\
         weights: {}\n\
         KV:      {}\n\
         static:  {}\n\
         total:   {}",
        human_bytes(weight_bytes),
        human_bytes(kv_bytes),
        human_bytes(static_bytes),
        human_bytes(weight_bytes + kv_bytes + static_bytes),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_file_rejects_non_gguf() {
        let mut path = std::env::temp_dir();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        path.push(format!(
            "nve-nano-not-gguf-{}-{nanos}.bin",
            std::process::id()
        ));
        std::fs::write(&path, b"not a GGUF file: no magic, no header").unwrap();

        let result = load_file(&path);
        let _ = std::fs::remove_file(&path);

        assert!(result.is_err(), "expected non-GGUF bytes to be rejected");
    }

    #[test]
    fn memory_report_includes_kv() {
        let report = memory_report();
        assert!(report.contains("KV"), "report was: {report}");
    }
}
