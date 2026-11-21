//! Declarative architecture registry.
//!
//! Each supported model family is described exactly once as an [`ArchSpec`].
//! Tensor names are *templates*: `{}` is a positional placeholder. The first
//! `{}` is the transformer layer index; expert tensors carry a second `{}`
//! for the expert index. Config keys are derived from a family's GGUF
//! metadata namespace plus its aliases, so one generic engine can resolve
//! many families without per-model code.

use std::sync::OnceLock;

/// The way a model family implements attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionStyle {
    Dense,
    Gqa,
    Mla,
    SlidingWindow,
    Sparse,
    Hybrid,
    Linear,
}

/// GGUF tensor-name templates for the semantic roles used by the engine.
///
/// All fields use `{}` as a placeholder for the layer index. The `expert_*`
/// fields contain a second `{}` for the expert index (and are only meaningful
/// when [`ArchSpec::supports_moe`] is set).
#[derive(Debug, Clone)]
pub struct TensorNames {
    pub embed: String,
    pub attn_norm: String,
    pub ffn_norm: String,
    pub q: String,
    pub k: String,
    pub v: String,
    pub o: String,
    pub gate: String,
    pub up: String,
    pub down: String,
    pub final_norm: String,
    pub output: String,
    pub expert_gate: String,
    pub expert_up: String,
    pub expert_down: String,
    pub expert_router: String,
}

/// A declarative description of one model family.
#[derive(Debug, Clone)]
pub struct ArchSpec {
    pub family: &'static str,
    pub aliases: &'static [&'static str],
    pub attention: AttentionStyle,
    pub config_prefix: &'static str,
    pub names: TensorNames,
    pub supports_moe: bool,
    pub supports_vision: bool,
    /// Whether the family needs maximum GGUF tensor alignment (e.g. 64 bytes).
    pub max_aligned: bool,
}

/// GGUF metadata suffixes tried for each known config field.
pub const CONFIG_FIELDS: &[&str] = &[
    "embedding_length",
    "block_count",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "feed_forward_length",
    "context_length",
    "attention.layer_norm_rms_epsilon",
    "rope.freq_base",
    "vocab_size",
    "expert_count",
];

/// Canonical family names, in registry order.
pub static FAMILIES: &[&str] = &[
    "llama",
    "mistral",
    "qwen2",
    "qwen3",
    "gemma",
    "gemma2",
    "phi2",
    "phi3",
    "mixtral",
    "deepseek2",
    "starcoder2",
    "falcon",
    "gpt2",
    "gpt_neox",
    "bert",
    "t5",
    "llava",
    "qwen2vl",
    "qwen3vl",
    "pixtral",
    "mamba",
    "qwen3_5",
    "grok",
    "command_r",
    "stablelm",
    "yi",
    "internlm",
    // Ternary / 1-bit families.
    "bitnet",
    "bitnet_b1_58",
    "ternary",
    // MoE families.
    "qwen2moe",
    "qwen3moe",
    "deepseek",
    "deepseek_v2",
    "deepseek_v3",
    "llama4",
    "olmoe",
    "mixtral8x7b",
    "jamba",
    // Dense language families.
    "mistral3",
    "ministral",
    "phi4",
    "gemma3",
    "nemotron",
    "mamba2",
    "rwkv6",
    "rwkv7",
    // Encoder-only / encoder-decoder families.
    "xlm_roberta",
    "roberta",
    "albert",
    "distilbert",
    "electra",
    "t5_v1_1",
    "flan_t5",
    "bart",
    "mbart",
    // Vision / audio / multimodal families.
    "fasterrcnn",
    "stable_diffusion",
    "flux",
    "whisper",
    "wav2vec2",
    "encodec",
    "musicgen",
    "llava_phi3",
    "llava_qwen",
    "gemma3_vision",
    "qwen2_5vl",
    "internvl",
    "idefics2",
];

/// Lowercase and fold hyphens to underscores so `command-r` and `command_r`
/// (and `gemma-2` / `gemma_2`) resolve identically.
fn normalize(s: &str) -> String {
    s.trim().to_ascii_lowercase().replace('-', "_")
}

/// Build the canonical llama.cpp-style name templates for a given block
/// prefix (e.g. `blk.{}.` or `encoder.blk.{}.`).
fn make_names(block: &str) -> TensorNames {
    TensorNames {
        embed: "token_embd.weight".to_owned(),
        attn_norm: format!("{}attn_norm.weight", block),
        ffn_norm: format!("{}ffn_norm.weight", block),
        q: format!("{}attn_q.weight", block),
        k: format!("{}attn_k.weight", block),
        v: format!("{}attn_v.weight", block),
        o: format!("{}attn_output.weight", block),
        gate: format!("{}ffn_gate.weight", block),
        up: format!("{}ffn_up.weight", block),
        down: format!("{}ffn_down.weight", block),
        final_norm: "output_norm.weight".to_owned(),
        output: "output.weight".to_owned(),
        expert_gate: format!("{}ffn_gate.{{}}.weight", block),
        expert_up: format!("{}ffn_up.{{}}.weight", block),
        expert_down: format!("{}ffn_down.{{}}.weight", block),
        expert_router: format!("{}ffn_gate.weight", block),
    }
}

/// T5 is encoder-decoder: block tensors live under the encoder namespace and
/// the LM head under the decoder namespace.
fn t5_names() -> TensorNames {
    let mut names = make_names("encoder.blk.{}.");
    names.final_norm = "encoder.output_norm.weight".to_owned();
    names.output = "decoder.output.weight".to_owned();
    names
}

macro_rules! spec {
    ($family:expr, $aliases:expr, $attn:expr, $prefix:expr, $moe:expr, $vis:expr, $aligned:expr) => {
        spec!(
            $family,
            $aliases,
            $attn,
            $prefix,
            $moe,
            $vis,
            $aligned,
            make_names("blk.{}.")
        )
    };
    ($family:expr, $aliases:expr, $attn:expr, $prefix:expr, $moe:expr, $vis:expr, $aligned:expr, $names:expr) => {
        ArchSpec {
            family: $family,
            aliases: $aliases,
            attention: $attn,
            config_prefix: $prefix,
            names: $names,
            supports_moe: $moe,
            supports_vision: $vis,
            max_aligned: $aligned,
        }
    };
}

fn build_registry() -> Vec<ArchSpec> {
    use AttentionStyle::*;

    vec![
        spec!(
            "llama",
            &["llama2", "llama3", "codellama", "vicuna", "alpaca"],
            Gqa,
            "llama",
            false,
            false,
            true
        ),
        spec!(
            "mistral",
            &["mistral7b", "mistral-nemo", "zephyr"],
            Gqa,
            "mistral",
            false,
            false,
            true
        ),
        spec!(
            "qwen2",
            &["qwen1_5", "qwen1.5", "qwen2_5", "qwen2.5"],
            Gqa,
            "qwen2",
            false,
            false,
            true
        ),
        spec!(
            "qwen3",
            &["qwen3base", "qwen3-base"],
            Gqa,
            "qwen3",
            false,
            false,
            true
        ),
        spec!(
            "gemma",
            &["gemma1", "gemma_1", "gemma-1"],
            Dense,
            "gemma",
            false,
            false,
            true
        ),
        spec!(
            "gemma2",
            &["gemma_2", "gemma-2"],
            SlidingWindow,
            "gemma2",
            false,
            false,
            true
        ),
        spec!(
            "phi2",
            &["phi-2", "phi2mini"],
            Dense,
            "phi2",
            false,
            false,
            true
        ),
        spec!(
            "phi3",
            &["phi-3", "phi3mini", "phi3_medium", "phi-3-medium"],
            Gqa,
            "phi3",
            false,
            false,
            true
        ),
        spec!(
            "mixtral",
            &["mistral_moe", "mistral-moe", "mixtral-moe"],
            Gqa,
            "mixtral",
            true,
            false,
            true
        ),
        spec!(
            "deepseek2",
            &["deepseek-v2-legacy", "deepseek2-legacy"],
            Mla,
            "deepseek2",
            true,
            false,
            true
        ),
        spec!(
            "starcoder2",
            &["starcoder_2", "starcoder-2", "starcoder"],
            Gqa,
            "starcoder2",
            false,
            false,
            true
        ),
        spec!(
            "falcon",
            &["falcon7b", "falcon40b", "falcon2"],
            Gqa,
            "falcon",
            false,
            false,
            true
        ),
        spec!(
            "gpt2",
            &["gpt-2", "gptj", "gpt_j"],
            Dense,
            "gpt2",
            false,
            false,
            true
        ),
        spec!(
            "gpt_neox",
            &["gpt-neox", "gptneox", "pythia"],
            Dense,
            "gpt_neox",
            false,
            false,
            true
        ),
        spec!(
            "bert",
            &["bert-base", "nomic-bert", "nomic_bert"],
            Dense,
            "bert",
            false,
            false,
            false
        ),
        spec!(
            "t5",
            &["t5-small", "t5_encoder_decoder"],
            Dense,
            "t5",
            false,
            false,
            false,
            t5_names()
        ),
        spec!(
            "llava",
            &["llava1_5", "llava-1.5", "llava1.5", "llava_v1.5"],
            Gqa,
            "llava",
            false,
            true,
            true
        ),
        spec!(
            "qwen2vl",
            &["qwen2_vl", "qwen2-vl"],
            Gqa,
            "qwen2vl",
            false,
            true,
            true
        ),
        spec!(
            "qwen3vl",
            &["qwen3_vl", "qwen3-vl"],
            Gqa,
            "qwen3vl",
            false,
            true,
            true
        ),
        spec!(
            "pixtral",
            &["pixtral12b", "pixtral-12b"],
            Gqa,
            "pixtral",
            false,
            true,
            true
        ),
        spec!(
            "mamba",
            &["ssm", "mamba-1"],
            Linear,
            "mamba",
            false,
            false,
            false
        ),
        spec!(
            "qwen3_5",
            &["qwen3.5", "qwen35"],
            Hybrid,
            "qwen3_5",
            true,
            false,
            true
        ),
        spec!("grok", &["grok1", "grok-1"], Gqa, "grok", true, false, true),
        spec!(
            "command_r",
            &["command-r", "commandr", "command-r-plus"],
            Gqa,
            "command_r",
            false,
            false,
            true
        ),
        spec!(
            "stablelm",
            &["stable-lm", "stablelm2", "stablelm-2"],
            Gqa,
            "stablelm",
            false,
            false,
            true
        ),
        spec!(
            "yi",
            &["yi1", "yi-1.5", "yi1_5", "yi-9b"],
            Gqa,
            "yi",
            false,
            false,
            true
        ),
        spec!(
            "internlm",
            &["internlm2", "internlm2_5", "internlm-2"],
            Gqa,
            "internlm",
            false,
            false,
            true
        ),
        // ---- ternary / 1-bit language models ----
        spec!(
            "bitnet",
            &["bitnet1", "bitnet-1bit", "bitnetb1"],
            Dense,
            "bitnet",
            false,
            false,
            true
        ),
        spec!(
            "bitnet_b1_58",
            &["bitnetb158", "bitnet-b1.58", "bitnet1_58"],
            Dense,
            "bitnet_b1_58",
            false,
            false,
            true
        ),
        spec!(
            "ternary",
            &["tq", "tq1_0", "tq2_0", "ternary_weights"],
            Dense,
            "ternary",
            false,
            false,
            false
        ),
        // ---- mixture-of-experts families ----
        spec!(
            "qwen2moe",
            &["qwen2_moe", "qwen2-moe", "qwen1_5moe"],
            Gqa,
            "qwen2moe",
            true,
            false,
            true
        ),
        spec!(
            "qwen3moe",
            &["qwen3_moe", "qwen3-moe"],
            Gqa,
            "qwen3moe",
            true,
            false,
            true
        ),
        spec!(
            "deepseek",
            &["deepseek1", "deepseek-llm"],
            Mla,
            "deepseek",
            false,
            false,
            true
        ),
        spec!(
            "deepseek_v2",
            &["deepseekv2", "deepseek2-v2", "deepseek-v2"],
            Mla,
            "deepseek_v2",
            true,
            false,
            true
        ),
        spec!(
            "deepseek_v3",
            &["deepseekv3", "deepseek3", "deepseek-v3"],
            Mla,
            "deepseek_v3",
            true,
            false,
            true
        ),
        spec!(
            "llama4",
            &["llama-4", "llama4moe", "llama4_scout", "llama4-maverick"],
            Hybrid,
            "llama4",
            true,
            false,
            true
        ),
        spec!(
            "olmoe",
            &["olmo_e", "olmo-moe", "olmoe-1b"],
            Gqa,
            "olmoe",
            true,
            false,
            true
        ),
        spec!(
            "mixtral8x7b",
            &["mixtral-8x7b", "mixtral_8x7b", "mixtral-8x22b"],
            Gqa,
            "mixtral8x7b",
            true,
            false,
            true
        ),
        spec!(
            "jamba",
            &["jamba1_5", "jamba-1.5", "jamba1.5"],
            Hybrid,
            "jamba",
            true,
            false,
            true
        ),
        // ---- additional dense language families ----
        spec!(
            "mistral3",
            &["mistral-3", "mistral3large"],
            Gqa,
            "mistral3",
            false,
            false,
            true
        ),
        spec!(
            "ministral",
            &["ministral3", "ministral-8b"],
            Gqa,
            "ministral",
            false,
            false,
            true
        ),
        spec!(
            "phi4",
            &["phi-4", "phi4mini"],
            Gqa,
            "phi4",
            false,
            false,
            true
        ),
        spec!(
            "gemma3",
            &["gemma_3", "gemma-3"],
            Gqa,
            "gemma3",
            false,
            false,
            true
        ),
        spec!(
            "nemotron",
            &["nemotron3", "nemotron-4"],
            Gqa,
            "nemotron",
            false,
            false,
            true
        ),
        spec!(
            "mamba2",
            &["mamba-2", "ssm2"],
            Linear,
            "mamba2",
            false,
            false,
            false
        ),
        spec!(
            "rwkv6",
            &["rwkv-6", "rwkv6world"],
            Linear,
            "rwkv6",
            false,
            false,
            false
        ),
        spec!(
            "rwkv7",
            &["rwkv-7", "rwkv7world"],
            Linear,
            "rwkv7",
            false,
            false,
            false
        ),
        // ---- encoder-only / encoder-decoder families ----
        spec!(
            "xlm_roberta",
            &["xlm-roberta", "xlmr"],
            Dense,
            "xlm_roberta",
            false,
            false,
            false
        ),
        spec!(
            "roberta",
            &["roberta-base", "roberta_large"],
            Dense,
            "roberta",
            false,
            false,
            false
        ),
        spec!(
            "albert",
            &["albert-base", "albert_v2"],
            Dense,
            "albert",
            false,
            false,
            false
        ),
        spec!(
            "distilbert",
            &["distil-bert", "distilbert-base"],
            Dense,
            "distilbert",
            false,
            false,
            false
        ),
        spec!(
            "electra",
            &["electra-base", "google-electra"],
            Dense,
            "electra",
            false,
            false,
            false
        ),
        spec!(
            "t5_v1_1",
            &["t5v1_1", "t5-v1.1", "t5.1.1"],
            Dense,
            "t5_v1_1",
            false,
            false,
            false,
            t5_names()
        ),
        spec!(
            "flan_t5",
            &["flan-t5", "flant5"],
            Dense,
            "flan_t5",
            false,
            false,
            false,
            t5_names()
        ),
        spec!(
            "bart",
            &["bart-base", "bart-large"],
            Dense,
            "bart",
            false,
            false,
            false,
            t5_names()
        ),
        spec!(
            "mbart",
            &["mbart-large", "m-bart"],
            Dense,
            "mbart",
            false,
            false,
            false,
            t5_names()
        ),
        // ---- vision / audio / multimodal families ----
        spec!(
            "fasterrcnn",
            &["faster-rcnn", "faster_rcnn"],
            Dense,
            "fasterrcnn",
            false,
            true,
            false
        ),
        spec!(
            "stable_diffusion",
            &["stable-diffusion", "sd", "sdxl"],
            Dense,
            "stable_diffusion",
            false,
            true,
            false
        ),
        spec!(
            "flux",
            &["flux1", "flux-schnell", "blackforestlabs-flux"],
            Dense,
            "flux",
            false,
            true,
            false
        ),
        spec!(
            "whisper",
            &["whisper-large", "whisper_v3"],
            Dense,
            "whisper",
            false,
            false,
            false
        ),
        spec!(
            "wav2vec2",
            &["wav2vec-2", "wav2vec"],
            Dense,
            "wav2vec2",
            false,
            false,
            false
        ),
        spec!(
            "encodec",
            &["en-codec", "encodec_24khz"],
            Dense,
            "encodec",
            false,
            false,
            false
        ),
        spec!(
            "musicgen",
            &["music-gen", "musicgen-large"],
            Dense,
            "musicgen",
            false,
            false,
            false
        ),
        spec!(
            "llava_phi3",
            &["llava-phi3", "llava_phi_3"],
            Gqa,
            "llava_phi3",
            false,
            true,
            true
        ),
        spec!(
            "llava_qwen",
            &["llava-qwen", "llava_qwen2"],
            Gqa,
            "llava_qwen",
            false,
            true,
            true
        ),
        spec!(
            "gemma3_vision",
            &["gemma3-vision", "gemma3_vl", "gemma-3-vision"],
            Gqa,
            "gemma3_vision",
            false,
            true,
            true
        ),
        spec!(
            "qwen2_5vl",
            &["qwen2.5vl", "qwen2.5-vl", "qwen2_5_vl"],
            Gqa,
            "qwen2_5vl",
            false,
            true,
            true
        ),
        spec!(
            "internvl",
            &["internvl2", "internvl-2", "internvl2_5"],
            Gqa,
            "internvl",
            false,
            true,
            true
        ),
        spec!(
            "idefics2",
            &["idefics-2", "idefics2_8b"],
            Gqa,
            "idefics2",
            false,
            true,
            true
        ),
    ]
}

fn registry() -> &'static [ArchSpec] {
    static REGISTRY: OnceLock<Vec<ArchSpec>> = OnceLock::new();
    REGISTRY.get_or_init(build_registry)
}

/// Look up a family by canonical name or any alias (case/hyphen insensitive).
pub fn lookup(arch: &str) -> Option<ArchSpec> {
    let query = normalize(arch);
    registry()
        .iter()
        .find(|s| normalize(s.family) == query || s.aliases.iter().any(|a| normalize(a) == query))
        .cloned()
}

/// All canonical family names.
pub fn supported_families() -> &'static [&'static str] {
    FAMILIES
}

/// Whether an architecture name is known to the registry.
pub fn is_supported(arch: &str) -> bool {
    lookup(arch).is_some()
}

/// GGUF metadata keys to try for each known config field, in priority order:
/// the family namespace, then alias namespaces, then an unprefixed fallback.
pub fn config_keys(arch: &str) -> Vec<String> {
    let Some(spec) = lookup(arch) else {
        return Vec::new();
    };

    let mut namespaces: Vec<String> = Vec::new();
    for name in std::iter::once(spec.config_prefix).chain(spec.aliases.iter().copied()) {
        let name = normalize(name);
        if !name.is_empty() && !namespaces.contains(&name) {
            namespaces.push(name);
        }
    }

    let mut seen = std::collections::HashSet::new();
    let mut keys = Vec::new();
    for field in CONFIG_FIELDS {
        for namespace in &namespaces {
            let key = format!("{}.{}", namespace, field);
            if seen.insert(key.clone()) {
                keys.push(key);
            }
        }
        if seen.insert((*field).to_owned()) {
            keys.push((*field).to_owned());
        }
    }
    keys
}
