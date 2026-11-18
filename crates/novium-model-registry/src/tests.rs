//! Registry tests: coverage, aliases, role resolution, and config keys.

use super::{
    config_keys, is_supported, lookup, resolve, supported_families, AttentionStyle, CONFIG_FIELDS,
};

const ALL_FAMILIES: &[&str] = &[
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
    "bitnet",
    "bitnet_b1_58",
    "ternary",
    "qwen2moe",
    "qwen3moe",
    "deepseek",
    "deepseek_v2",
    "deepseek_v3",
    "llama4",
    "olmoe",
    "mixtral8x7b",
    "jamba",
    "mistral3",
    "ministral",
    "phi4",
    "gemma3",
    "nemotron",
    "mamba2",
    "rwkv6",
    "rwkv7",
    "xlm_roberta",
    "roberta",
    "albert",
    "distilbert",
    "electra",
    "t5_v1_1",
    "flan_t5",
    "bart",
    "mbart",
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

#[test]
fn every_supported_family_looks_up() {
    assert_eq!(supported_families(), ALL_FAMILIES);
    for family in ALL_FAMILIES {
        let spec = lookup(family).unwrap_or_else(|| panic!("missing spec for {family}"));
        assert_eq!(spec.family, *family);
        assert_eq!(spec.config_prefix, *family);
        assert!(is_supported(family));
    }
}

#[test]
fn aliases_resolve_to_canonical_family() {
    let cases: &[(&str, &str)] = &[
        ("llama3", "llama"),
        ("qwen2.5", "qwen2"),
        ("gemma-2", "gemma2"),
        ("phi-3", "phi3"),
        ("deepseekv3", "deepseek_v3"),
        ("qwen2-vl", "qwen2vl"),
        ("LLAVA", "llava"),
        ("command-r", "command_r"),
        ("ssm", "mamba"),
        ("ssm2", "mamba2"),
        ("qwen3.5", "qwen3_5"),
        ("internlm2_5", "internlm"),
        ("tq", "ternary"),
        ("bitnet-1bit", "bitnet"),
        ("bitnetb158", "bitnet_b1_58"),
        ("qwen2_moe", "qwen2moe"),
        ("qwen3-moe", "qwen3moe"),
        ("deepseekv2", "deepseek_v2"),
        ("llama-4", "llama4"),
        ("jamba1_5", "jamba"),
        ("rwkv-7", "rwkv7"),
        ("roberta-base", "roberta"),
        ("flan-t5", "flan_t5"),
        ("gemma3-vision", "gemma3_vision"),
        ("qwen2.5-vl", "qwen2_5vl"),
        ("idefics-2", "idefics2"),
    ];
    for (alias, canonical) in cases {
        let spec = lookup(alias).unwrap_or_else(|| panic!("alias {alias} did not resolve"));
        assert_eq!(spec.family, *canonical, "alias {alias}");
    }
}

#[test]
fn resolve_dense_transformer() {
    let roles = resolve("llama", 3, None).expect("llama should resolve");
    assert_eq!(roles.len(), 12);
    assert_eq!(
        roles.get("embed").map(String::as_str),
        Some("token_embd.weight")
    );
    assert_eq!(
        roles.get("q").map(String::as_str),
        Some("blk.3.attn_q.weight")
    );
    assert_eq!(
        roles.get("k").map(String::as_str),
        Some("blk.3.attn_k.weight")
    );
    assert_eq!(
        roles.get("v").map(String::as_str),
        Some("blk.3.attn_v.weight")
    );
    assert_eq!(
        roles.get("o").map(String::as_str),
        Some("blk.3.attn_output.weight")
    );
    assert_eq!(
        roles.get("final_norm").map(String::as_str),
        Some("output_norm.weight")
    );
    assert_eq!(
        roles.get("output").map(String::as_str),
        Some("output.weight")
    );
    assert!(!roles.contains_key("expert_gate"));
    assert!(!roles.contains_key("expert_router"));

    // Encoder-decoder families use their own block namespace.
    let t5 = resolve("t5", 0, None).expect("t5 should resolve");
    assert_eq!(
        t5.get("q").map(String::as_str),
        Some("encoder.blk.0.attn_q.weight")
    );
    assert_eq!(
        t5.get("final_norm").map(String::as_str),
        Some("encoder.output_norm.weight")
    );
}

#[test]
fn resolve_moe_expert_tensors() {
    let roles = resolve("mixtral", 2, Some(5)).expect("mixtral should resolve");
    assert_eq!(
        roles.get("expert_gate").map(String::as_str),
        Some("blk.2.ffn_gate.5.weight")
    );
    assert_eq!(
        roles.get("expert_up").map(String::as_str),
        Some("blk.2.ffn_up.5.weight")
    );
    assert_eq!(
        roles.get("expert_down").map(String::as_str),
        Some("blk.2.ffn_down.5.weight")
    );
    assert_eq!(
        roles.get("expert_router").map(String::as_str),
        Some("blk.2.ffn_gate.weight")
    );

    // Without an expert index, only the router is resolvable.
    let no_expert = resolve("mixtral", 2, None).expect("mixtral should resolve");
    assert!(no_expert.contains_key("expert_router"));
    assert!(!no_expert.contains_key("expert_gate"));

    // MLA MoE families share the same declarative expert templates.
    let mla = resolve("deepseek2", 1, Some(0)).expect("deepseek2 should resolve");
    assert_eq!(
        mla.get("expert_down").map(String::as_str),
        Some("blk.1.ffn_down.0.weight")
    );
    let mla3 = resolve("deepseek_v3", 1, Some(0)).expect("deepseek_v3 should resolve");
    assert_eq!(
        mla3.get("expert_gate").map(String::as_str),
        Some("blk.1.ffn_gate.0.weight")
    );

    // Every declared MoE family exposes the expert roles.
    for arch in [
        "qwen2moe",
        "qwen3moe",
        "deepseek_v2",
        "deepseek_v3",
        "llama4",
        "olmoe",
        "mixtral8x7b",
        "jamba",
    ] {
        let spec = lookup(arch).expect("MoE family should resolve");
        assert!(spec.supports_moe, "{arch} should support MoE");
        let roles = resolve(arch, 0, Some(3)).expect("MoE tensors should resolve");
        assert_eq!(
            roles.get("expert_up").map(String::as_str),
            Some("blk.0.ffn_up.3.weight"),
            "{arch}"
        );
        assert!(roles.contains_key("expert_router"), "{arch}");
    }
}

#[test]
fn resolve_vision_family() {
    for arch in [
        "llava",
        "qwen2vl",
        "qwen3vl",
        "pixtral",
        "llava_phi3",
        "llava_qwen",
        "gemma3_vision",
        "qwen2_5vl",
        "internvl",
        "idefics2",
        "fasterrcnn",
        "stable_diffusion",
        "flux",
    ] {
        let spec = lookup(arch).expect("vision family should resolve");
        assert!(spec.supports_vision, "{arch} should support vision");
        let roles = resolve(arch, 0, None).expect("vision family tensors should resolve");
        assert_eq!(
            roles.get("q").map(String::as_str),
            Some("blk.0.attn_q.weight")
        );
        assert_eq!(
            roles.get("embed").map(String::as_str),
            Some("token_embd.weight")
        );
    }
}

#[test]
fn config_keys_cover_known_fields() {
    for family in ALL_FAMILIES {
        let keys = config_keys(family);
        assert!(!keys.is_empty(), "no config keys for {family}");
        assert!(keys.iter().any(|key| key.ends_with("embedding_length")));
        assert!(keys.iter().any(|key| key.ends_with("block_count")));
        assert!(keys.contains(&format!("{family}.attention.head_count")));
    }

    let llama = config_keys("llama");
    for suffix in [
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
    ] {
        assert!(
            llama.iter().any(|key| key == &format!("llama.{suffix}")),
            "missing llama.{suffix}"
        );
    }
    assert_eq!(CONFIG_FIELDS.len(), 11);

    // Aliases contribute additional namespaces.
    let alias_keys = config_keys("llama3");
    assert!(alias_keys.contains(&"llama3.embedding_length".to_string()));
}

#[test]
fn unsupported_arch_returns_none() {
    assert!(lookup("definitely-not-a-model").is_none());
    assert!(!is_supported("definitely-not-a-model"));
    assert!(resolve("definitely-not-a-model", 0, None).is_none());
    assert!(config_keys("definitely-not-a-model").is_empty());
}

#[test]
fn attention_styles_are_recorded() {
    assert_eq!(lookup("gpt2").unwrap().attention, AttentionStyle::Dense);
    assert_eq!(lookup("llama").unwrap().attention, AttentionStyle::Gqa);
    assert_eq!(lookup("deepseek2").unwrap().attention, AttentionStyle::Mla);
    assert_eq!(
        lookup("gemma2").unwrap().attention,
        AttentionStyle::SlidingWindow
    );
    assert_eq!(lookup("mamba").unwrap().attention, AttentionStyle::Linear);
    assert_eq!(lookup("qwen3_5").unwrap().attention, AttentionStyle::Hybrid);
    assert!(matches!(
        lookup("mixtral").unwrap().attention,
        AttentionStyle::Gqa
    ));

    // MLA for every deepseek* family, Linear for SSM families, Hybrid for
    // jamba / llama4 / qwen3_5.
    for arch in ["deepseek", "deepseek_v2", "deepseek_v3"] {
        assert_eq!(
            lookup(arch).unwrap().attention,
            AttentionStyle::Mla,
            "{arch}"
        );
    }
    for arch in ["mamba2", "rwkv6", "rwkv7"] {
        assert_eq!(
            lookup(arch).unwrap().attention,
            AttentionStyle::Linear,
            "{arch}"
        );
    }
    for arch in ["jamba", "llama4", "qwen3_5"] {
        assert_eq!(
            lookup(arch).unwrap().attention,
            AttentionStyle::Hybrid,
            "{arch}"
        );
    }
    for arch in ["bitnet", "bitnet_b1_58", "ternary"] {
        let spec = lookup(arch).unwrap();
        assert_eq!(spec.attention, AttentionStyle::Dense, "{arch}");
        assert!(!spec.supports_moe && !spec.supports_vision, "{arch}");
    }
}

#[test]
fn registry_has_broad_coverage() {
    assert!(
        supported_families().len() >= 55,
        "expected at least 55 families, got {}",
        supported_families().len()
    );
    assert_eq!(supported_families().len(), ALL_FAMILIES.len());

    // Every family keeps the canonical dense transformer tensor templates
    // (encoder-decoder families prefix them with `encoder.`).
    let encoder_decoder = ["t5", "t5_v1_1", "flan_t5", "bart", "mbart"];
    for family in ALL_FAMILIES {
        let roles = resolve(family, 7, None).unwrap_or_else(|| panic!("{family} unresolved"));
        let expected = if encoder_decoder.contains(family) {
            "encoder.blk.7.attn_q.weight"
        } else {
            "blk.7.attn_q.weight"
        };
        assert_eq!(
            roles.get("q").map(String::as_str),
            Some(expected),
            "{family} should use canonical dense templates"
        );
    }
}

#[test]
fn encoder_decoder_families_use_encoder_templates() {
    for arch in ["t5", "t5_v1_1", "flan_t5", "bart", "mbart"] {
        let roles = resolve(arch, 0, None).expect("encoder-decoder family should resolve");
        assert_eq!(
            roles.get("q").map(String::as_str),
            Some("encoder.blk.0.attn_q.weight"),
            "{arch}"
        );
        assert_eq!(
            roles.get("final_norm").map(String::as_str),
            Some("encoder.output_norm.weight"),
            "{arch}"
        );
    }
}
