//! `nve-gguf` — inspect, quantize and validate GGUF model files.

use anyhow::{bail, Context, Result};
use novium_gguf_tools::{inspect, quantize_file, validate, QuantTarget};
use std::path::Path;

fn usage(program: &str) -> String {
    format!(
        "Usage:\n  {program} inspect <file>\n  {program} quantize <input> <output> --to <q8_0|q4_0|q4k|mxfp4>\n  {program} validate <file>\n\nCommands:\n  inspect    Print GGUF version, tensor count, metadata keys and sizes\n  quantize   Stream tensors into a new GGUF v3 file with the target format\n  validate   Check magic, version, alignment and tensor offsets"
    )
}

fn main() -> Result<()> {
    let mut args = std::env::args_os();
    let program = args
        .next()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "nve-gguf".to_string());
    let command = match args.next() {
        Some(a) => a.to_string_lossy().into_owned(),
        None => {
            println!("{}", usage(&program));
            return Ok(());
        }
    };
    let rest: Vec<String> = args.map(|a| a.to_string_lossy().into_owned()).collect();

    match command.as_str() {
        "help" | "--help" | "-h" => println!("{}", usage(&program)),

        "inspect" => {
            let path = rest.first().context(format!(
                "inspect requires a file argument\n{}",
                usage(&program)
            ))?;
            println!("{}", inspect(Path::new(path))?);
        }

        "quantize" => {
            if rest.len() < 3 {
                bail!(
                    "quantize requires <input> <output> --to <target>\n{}",
                    usage(&program)
                );
            }
            let input = Path::new(&rest[0]);
            let output = Path::new(&rest[1]);
            let target_arg =
                if let Some(value) = rest[2..].iter().find_map(|a| a.strip_prefix("--to=")) {
                    value.to_string()
                } else {
                    let index = rest[2..]
                        .iter()
                        .position(|a| a == "--to")
                        .context(format!("missing --to <target>\n{}", usage(&program)))?
                        + 2;
                    rest.get(index + 1)
                        .context(format!("missing value for --to\n{}", usage(&program)))?
                        .clone()
                };
            let target = QuantTarget::from_str(&target_arg)?;
            let stats = quantize_file(input, output, target)?;
            println!(
                "quantized {} tensors ({} skipped 1-D metadata tensors)",
                stats.tensors, stats.skipped
            );
            println!("bytes in:  {}", stats.bytes_in);
            println!("bytes out: {}", stats.bytes_out);
            println!("wrote: {}", output.display());
        }

        "validate" => {
            let path = rest.first().context(format!(
                "validate requires a file argument\n{}",
                usage(&program)
            ))?;
            let report = validate(Path::new(path))?;
            for error in &report.errors {
                eprintln!("error: {error}");
            }
            if report.valid {
                println!("{report}");
            } else {
                bail!(
                    "{} is not a valid GGUF file ({} error(s))",
                    path,
                    report.errors.len()
                );
            }
        }

        other => bail!("unknown command '{other}'\n{}", usage(&program)),
    }

    Ok(())
}
