//! Workload IR for the slice compiler.
//!
//! A workload is authored as a tiny TOML subset (see `examples/llm_slice.toml`).
//! This module parses that declaration into [`WorkloadDecl`] / [`PhaseDecl`]
//! without pulling in a TOML dependency. The parser deliberately supports only
//! what a slice declaration needs: tables, `key = value` pairs, quoted strings,
//! numbers (including scientific notation), booleans and string arrays.

use anyhow::{anyhow, bail, Context, Result};
use novium_virt_core::{Affinity, Arch};

/// One developer-declared phase of a workload (prefill, decode, ...).
#[derive(Debug, Clone)]
pub struct PhaseDecl {
    pub name: String,
    pub flops: f64,
    pub bytes: u64,
    pub affinity: String,
    pub deadline_ms: Option<f64>,
    pub splittable: bool,
    pub preferred_arch: String,
}

impl PhaseDecl {
    /// Map the TOML affinity string onto the core scheduler's affinity enum.
    /// Unknown (or empty) values fall back to [`Affinity::Any`].
    pub fn affinity_enum(&self) -> Affinity {
        let key = self
            .affinity
            .trim()
            .to_ascii_lowercase()
            .replace('-', "_")
            .replace(' ', "_");
        match key.as_str() {
            "max_flops" | "flops" | "compute" => Affinity::MaxFlops,
            "min_latency" | "minlatency" | "latency" => Affinity::MinLatency,
            "max_mem_bw" | "mem_bw" | "membw" | "bandwidth" | "max_bandwidth" => Affinity::MaxMemBw,
            _ => Affinity::Any,
        }
    }

    /// Optional architecture preference. It is a *soft* filter: the planner
    /// only narrows the candidate set when at least one mesh device matches.
    pub fn arch_filter(&self) -> Option<Arch> {
        let key = self
            .preferred_arch
            .trim()
            .to_ascii_lowercase()
            .replace('-', "_");
        match key.as_str() {
            "x86_64" | "x8664" | "x86" | "cpu" => Some(Arch::X86_64),
            "arm64" | "aarch64" | "arm" => Some(Arch::Arm64),
            "riscv64" | "riscv" => Some(Arch::Riscv64),
            "cudagpu" | "cuda" | "nvidia" => Some(Arch::CudaGpu),
            "rocmgpu" | "rocm" | "amdgpu" => Some(Arch::RocmGpu),
            "integratedgpu" | "igpu" | "apu" | "shared" => Some(Arch::IntegratedGpu),
            "edgenpu" | "npu" => Some(Arch::EdgeNpu),
            "customasic" | "asic" => Some(Arch::CustomAsic),
            _ => None,
        }
    }
}

/// A whole workload submitted unchanged by the application developer.
#[derive(Debug, Clone)]
pub struct WorkloadDecl {
    pub name: String,
    pub phases: Vec<PhaseDecl>,
}

impl WorkloadDecl {
    /// Parse a slice workload from the small TOML subset understood by NVE.
    ///
    /// The canonical shape is the one in `examples/llm_slice.toml`:
    ///
    /// ```toml
    /// [workload.llm-7b]
    /// phases = ["prefill", "decode"]
    ///
    /// [prefill]
    /// flops = 2.5e12
    /// bytes_mib = 512
    /// affinity = "max_flops"
    /// ```
    ///
    /// Optional phase keys: `deadline_ms`, `splittable`, `preferred_arch`.
    /// `bytes` may be used instead of `bytes_mib` for a raw byte count, and a
    /// phase table may optionally be prefixed with `phase.` (e.g.
    /// `[phase.prefill]`).
    pub fn from_toml(text: &str) -> Result<Self> {
        let doc = parse_document(text)?;
        let name = doc
            .workload_name
            .clone()
            .unwrap_or_else(|| "workload".to_string());

        let phase_names = if doc.phase_names.is_empty() {
            // Fallback: derive phase order from the declaration order of the
            // non-metadata tables when no explicit `phases` array is present.
            doc.tables
                .iter()
                .filter(|(header, _)| !is_metadata_header(header))
                .map(|(header, _)| {
                    header
                        .strip_prefix("phase.")
                        .unwrap_or(header.as_str())
                        .to_string()
                })
                .collect::<Vec<_>>()
        } else {
            doc.phase_names.clone()
        };

        if phase_names.is_empty() {
            bail!("workload declares no phases");
        }

        let mut phases = Vec::with_capacity(phase_names.len());
        for phase_name in &phase_names {
            let table = find_table(&doc.tables, phase_name).ok_or_else(|| {
                anyhow!("missing table [{}] for phase '{}'", phase_name, phase_name)
            })?;
            phases.push(parse_phase(phase_name, table)?);
        }

        Ok(Self { name, phases })
    }
}

/// Placement constraints supplied by the engine / operator rather than the
/// application developer.
#[derive(Debug, Clone)]
pub struct PlacementPolicy {
    /// Soft system-wide power cap in Watts. Also caps the number of devices
    /// that may be active for a single sharded phase.
    pub power_budget_w: f64,
    /// Penalise hot / loaded devices using core thermal telemetry.
    pub thermal_aware: bool,
    /// Prefer integrated (shared-RAM) GPUs when the mesh has any.
    pub prefer_shared_memory: bool,
    /// Upper bound on shards for one splittable phase.
    pub max_shards: usize,
}

impl Default for PlacementPolicy {
    fn default() -> Self {
        Self {
            power_budget_w: 600.0,
            thermal_aware: false,
            prefer_shared_memory: false,
            max_shards: 4,
        }
    }
}

// ---------------------------------------------------------------------------
// Tiny TOML reader
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct RawDocument {
    workload_name: Option<String>,
    phase_names: Vec<String>,
    tables: Vec<(String, Vec<(String, String)>)>,
}

fn parse_document(text: &str) -> Result<RawDocument> {
    let mut doc = RawDocument {
        workload_name: None,
        phase_names: Vec::new(),
        tables: Vec::new(),
    };
    let mut current: Option<usize> = None;

    for (line_no, raw) in text.lines().enumerate() {
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }

        if line.starts_with('[') && line.ends_with(']') {
            let header = line[1..line.len() - 1].trim().to_string();
            if let Some(wname) = header.strip_prefix("workload.") {
                doc.workload_name = Some(wname.trim().to_string());
            }
            doc.tables.push((header, Vec::new()));
            current = Some(doc.tables.len() - 1);
            continue;
        }

        let (key, value) = split_key_value(line).ok_or_else(|| {
            anyhow!(
                "line {}: expected `key = value`, got {:?}",
                line_no + 1,
                line
            )
        })?;
        let table = current.ok_or_else(|| {
            anyhow!(
                "line {}: key `{}` appears before any table",
                line_no + 1,
                key
            )
        })?;

        if key == "phases" {
            doc.phase_names = parse_string_array(value).ok_or_else(|| {
                anyhow!("line {}: `phases` must be an array of strings", line_no + 1)
            })?;
        }
        doc.tables[table]
            .1
            .push((key.to_string(), value.to_string()));
    }

    Ok(doc)
}

fn strip_comment(line: &str) -> &str {
    let mut in_string = false;
    let mut quote = '"';
    for (idx, ch) in line.char_indices() {
        match ch {
            '"' | '\'' => {
                if !in_string {
                    in_string = true;
                    quote = ch;
                } else if quote == ch {
                    in_string = false;
                }
            }
            '#' if !in_string => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn split_key_value(line: &str) -> Option<(&str, &str)> {
    let mut in_string = false;
    let mut quote = '"';
    for (idx, ch) in line.char_indices() {
        match ch {
            '"' | '\'' => {
                if !in_string {
                    in_string = true;
                    quote = ch;
                } else if quote == ch {
                    in_string = false;
                }
            }
            '=' if !in_string => {
                return Some((line[..idx].trim(), line[idx + 1..].trim()));
            }
            _ => {}
        }
    }
    None
}

fn parse_string_array(value: &str) -> Option<Vec<String>> {
    let value = value.trim();
    if !(value.starts_with('[') && value.ends_with(']')) {
        return None;
    }
    let inner = &value[1..value.len() - 1];
    Some(
        inner
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(unquote)
            .collect(),
    )
}

fn unquote(value: &str) -> String {
    let value = value.trim();
    if value.len() >= 2 {
        let bytes = value.as_bytes();
        if (bytes[0] == b'"' && bytes[value.len() - 1] == b'"')
            || (bytes[0] == b'\'' && bytes[value.len() - 1] == b'\'')
        {
            return value[1..value.len() - 1].to_string();
        }
    }
    value.to_string()
}

fn parse_f64(value: &str) -> Result<f64> {
    let cleaned = value.trim().replace('_', "");
    cleaned
        .parse::<f64>()
        .with_context(|| format!("invalid number `{}`", value.trim()))
}

fn parse_bool(value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        other => bail!("invalid boolean `{}`", other),
    }
}

fn is_metadata_header(header: &str) -> bool {
    header == "workload"
        || header.starts_with("workload.")
        || header == "mesh"
        || header == "policy"
        || header == "fabric"
        || header.starts_with("device")
        || header.starts_with("[[device")
}

fn find_table<'a>(
    tables: &'a [(String, Vec<(String, String)>)],
    name: &str,
) -> Option<&'a [(String, String)]> {
    tables
        .iter()
        .find(|(header, _)| header == name || header.strip_prefix("phase.") == Some(name))
        .map(|(_, entries)| entries.as_slice())
}

fn get<'a>(entries: &'a [(String, String)], key: &str) -> Option<&'a str> {
    entries
        .iter()
        .rev()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

fn parse_phase(name: &str, entries: &[(String, String)]) -> Result<PhaseDecl> {
    let flops = match get(entries, "flops") {
        Some(value) => {
            parse_f64(value).with_context(|| format!("phase '{}': invalid flops", name))?
        }
        None => bail!("phase '{}' is missing `flops`", name),
    };

    let bytes = if let Some(mib) = get(entries, "bytes_mib") {
        let mib = parse_f64(mib).with_context(|| format!("phase '{}': invalid bytes_mib", name))?;
        (mib * 1024.0 * 1024.0).round().max(0.0) as u64
    } else if let Some(raw) = get(entries, "bytes") {
        let raw = parse_f64(raw).with_context(|| format!("phase '{}': invalid bytes", name))?;
        raw.round().max(0.0) as u64
    } else {
        bail!("phase '{}' is missing `bytes_mib` (or `bytes`)", name)
    };

    let affinity = get(entries, "affinity")
        .map(unquote)
        .unwrap_or_else(|| "any".into());
    let deadline_ms = match get(entries, "deadline_ms") {
        Some(value) => Some(
            parse_f64(value).with_context(|| format!("phase '{}': invalid deadline_ms", name))?,
        ),
        None => None,
    };
    let splittable = match get(entries, "splittable") {
        Some(value) => {
            parse_bool(value).with_context(|| format!("phase '{}': invalid splittable", name))?
        }
        None => false,
    };
    let preferred_arch = get(entries, "preferred_arch")
        .map(unquote)
        .unwrap_or_default();

    Ok(PhaseDecl {
        name: name.to_string(),
        flops,
        bytes,
        affinity,
        deadline_ms,
        splittable,
        preferred_arch,
    })
}
