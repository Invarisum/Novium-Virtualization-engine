//! Model loading and configuration for LLM inference.

pub mod gguf;
pub mod quant;
pub mod tiered;

use anyhow::Result;
use gguf::{GgufMetadataValue, GgufReader};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

fn arch_keys(arch: &str, suffix: &str) -> Vec<String> {
    let mut keys = vec![format!("{}.{}", arch, suffix)];
    if arch != "llama" {
        keys.push(format!("llama.{}", suffix));
    }
    keys
}

fn meta_num(metadata: &HashMap<String, GgufMetadataValue>, keys: &[String]) -> Option<f64> {
    for key in keys {
        let value = match metadata.get(key) {
            Some(value) => value,
            None => continue,
        };
        let number = match value {
            GgufMetadataValue::Uint8(v) => *v as f64,
            GgufMetadataValue::Int8(v) => *v as f64,
            GgufMetadataValue::Uint16(v) => *v as f64,
            GgufMetadataValue::Int16(v) => *v as f64,
            GgufMetadataValue::Uint32(v) => *v as f64,
            GgufMetadataValue::Int32(v) => *v as f64,
            GgufMetadataValue::Float32(v) => *v as f64,
            GgufMetadataValue::Uint64(v) => *v as f64,
            GgufMetadataValue::Int64(v) => *v as f64,
            GgufMetadataValue::Float64(v) => *v,
            GgufMetadataValue::Bool(v) => {
                if *v {
                    1.0
                } else {
                    0.0
                }
            }
            GgufMetadataValue::String(v) => match v.parse::<f64>() {
                Ok(value) => value,
                Err(_) => continue,
            },
            GgufMetadataValue::Array(_) => continue,
        };
        return Some(number);
    }
    None
}

fn meta_str(metadata: &HashMap<String, GgufMetadataValue>, keys: &[String]) -> Option<String> {
    for key in keys {
        if let Some(GgufMetadataValue::String(value)) = metadata.get(key) {
            return Some(value.clone());
        }
    }
    None
}

fn meta_array<'a>(
    metadata: &'a HashMap<String, GgufMetadataValue>,
    keys: &[String],
) -> Option<&'a [GgufMetadataValue]> {
    for key in keys {
        if let Some(GgufMetadataValue::Array(values)) = metadata.get(key) {
            return Some(values.as_slice());
        }
    }
    None
}

fn scalar_num(metadata: &HashMap<String, GgufMetadataValue>, key: &str) -> Option<f64> {
    meta_num(metadata, &[key.to_string()])
}

fn string_array(values: &[GgufMetadataValue]) -> Vec<String> {
    values
        .iter()
        .filter_map(|value| match value {
            GgufMetadataValue::String(s) => Some(s.clone()),
            _ => None,
        })
        .collect()
}

fn float_array(values: &[GgufMetadataValue]) -> Vec<f32> {
    values
        .iter()
        .map(|value| match value {
            GgufMetadataValue::Float32(v) => *v,
            GgufMetadataValue::Float64(v) => *v as f32,
            GgufMetadataValue::Uint32(v) => *v as f32,
            GgufMetadataValue::Int32(v) => *v as f32,
            GgufMetadataValue::Uint8(v) => *v as f32,
            GgufMetadataValue::Int8(v) => *v as f32,
            GgufMetadataValue::Uint16(v) => *v as f32,
            GgufMetadataValue::Int16(v) => *v as f32,
            GgufMetadataValue::Uint64(v) => *v as f32,
            GgufMetadataValue::Int64(v) => *v as f32,
            GgufMetadataValue::Bool(v) => {
                if *v {
                    1.0
                } else {
                    0.0
                }
            }
            GgufMetadataValue::String(v) => v.parse::<f32>().unwrap_or(0.0),
            GgufMetadataValue::Array(_) => 0.0,
        })
        .collect()
}

/// llama.cpp-style fallback names used when an architecture is not in the
/// registry (or a role is absent from its spec). Keeps legacy behaviour intact.
fn fallback_tensor_name(layer: usize, expert: Option<usize>, role: &str) -> String {
    let expert = expert.unwrap_or(0);
    match role {
        "embed" => "token_embd.weight".to_owned(),
        "attn_norm" => format!("blk.{}.attn_norm.weight", layer),
        "ffn_norm" => format!("blk.{}.ffn_norm.weight", layer),
        "q" => format!("blk.{}.attn_q.weight", layer),
        "k" => format!("blk.{}.attn_k.weight", layer),
        "v" => format!("blk.{}.attn_v.weight", layer),
        "o" => format!("blk.{}.attn_output.weight", layer),
        "gate" => format!("blk.{}.ffn_gate.weight", layer),
        "up" => format!("blk.{}.ffn_up.weight", layer),
        "down" => format!("blk.{}.ffn_down.weight", layer),
        "final_norm" => "output_norm.weight".to_owned(),
        "output" => "output.weight".to_owned(),
        "expert_router" => format!("blk.{}.ffn_gate.weight", layer),
        "expert_gate" => format!("blk.{}.ffn_gate.{}.weight", layer, expert),
        "expert_up" => format!("blk.{}.ffn_up.{}.weight", layer, expert),
        "expert_down" => format!("blk.{}.ffn_down.{}.weight", layer, expert),
        _ => format!("blk.{}.{}", layer, role),
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub name: String,
    pub architecture: String,
    pub vocab_size: usize,
    pub embedding_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_scaling_factor: f32,
    pub rope_scaling_type: String,
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub attention_head_dim: usize,
    pub value_head_dim: usize,
    pub ffn_intermediate_size: Option<usize>,
    pub sliding_window: usize,
    pub swa_chunk_size: usize,
    /// MLA latent ranks; zero disables MLA.
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_rope_head_dim: usize,
    pub qk_nope_head_dim: usize,
    /// Sparse attention (CSA) blocks/tokens selected per query.
    pub sparse_top_k: usize,
    /// Comma-separated per-layer attention kinds (full/sliding/sparse/mla).
    pub hybrid_pattern: String,
    /// Optional recurrent layer loop: repeat layers `[from, to)` `repeats`
    /// times. Encoded in GGUF metadata as `nve.layer_loop = "from:to:repeats"`.
    pub layer_loop: Option<LayerLoop>,
}

/// Configuration for recurrent layer reuse.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LayerLoop {
    pub from: usize,
    pub to: usize,
    pub repeats: usize,
}

impl LayerLoop {
    /// Build the effective per-forward layer schedule: a normal prefix, then
    /// the looped range repeated `repeats` times, then the normal suffix.
    pub fn schedule(&self, num_layers: usize) -> Vec<usize> {
        let from = self.from.min(num_layers);
        let to = self.to.min(num_layers).max(from);
        let repeats = self.repeats.max(1);
        let mut out: Vec<usize> = (0..from).collect();
        for _ in 0..repeats {
            out.extend(from..to);
        }
        out.extend(to..num_layers);
        out
    }
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            name: String::new(),
            architecture: "llama".into(),
            vocab_size: 0,
            embedding_dim: 0,
            num_layers: 0,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 0,
            intermediate_size: 0,
            max_seq_len: 2048,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_scaling_factor: 1.0,
            rope_scaling_type: String::new(),
            expert_count: 0,
            expert_used_count: 0,
            attention_head_dim: 0,
            value_head_dim: 0,
            ffn_intermediate_size: None,
            sliding_window: 0,
            swa_chunk_size: 512,
            q_lora_rank: 0,
            kv_lora_rank: 0,
            qk_rope_head_dim: 0,
            qk_nope_head_dim: 0,
            sparse_top_k: 0,
            hybrid_pattern: String::from("full"),
            layer_loop: None,
        }
    }
}

impl ModelConfig {
    pub fn from_metadata(metadata: &HashMap<String, GgufMetadataValue>) -> Result<Self> {
        let architecture = meta_str(metadata, &["general.architecture".into()])
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "llama".into());
        let name =
            meta_str(metadata, &["general.name".into()]).unwrap_or_else(|| architecture.clone());

        // The authoritative vocabulary size is the token table length.
        let vocab_size = match meta_array(metadata, &["tokenizer.ggml.tokens".into()]) {
            Some(tokens) => tokens.len(),
            None => {
                let mut keys = arch_keys(&architecture, "vocab_size");
                keys.push("tokenizer.ggml.vocab_size".into());
                meta_num(metadata, &keys).unwrap_or(0.0) as usize
            }
        };

        let count = |suffix: &str, default: f64| -> usize {
            meta_num(metadata, &arch_keys(&architecture, suffix)).unwrap_or(default) as usize
        };

        let embedding_dim = count("embedding_length", 0.0);
        let num_layers = count("block_count", 0.0);
        let num_heads = count("attention.head_count", 1.0).max(1);
        let num_kv_heads = count("attention.head_count_kv", num_heads as f64).max(1);

        let mut head_keys = arch_keys(&architecture, "attention.key_length");
        head_keys.extend(arch_keys(&architecture, "attention_head_dim"));
        head_keys.extend(arch_keys(&architecture, "rope.dimension_count"));
        let head_dim = match meta_num(metadata, &head_keys) {
            Some(value) => value as usize,
            None => embedding_dim / num_heads,
        };
        let attention_head_dim =
            match meta_num(metadata, &arch_keys(&architecture, "attention.key_length")) {
                Some(value) => value as usize,
                None => head_dim,
            };
        let value_head_dim = match meta_num(
            metadata,
            &arch_keys(&architecture, "attention.value_length"),
        ) {
            Some(value) => value as usize,
            None => head_dim,
        };

        let ffn = meta_num(metadata, &arch_keys(&architecture, "feed_forward_length"))
            .map(|value| value as usize);
        let intermediate_size = ffn.unwrap_or(0);

        let mut eps_keys = arch_keys(&architecture, "attention.layer_norm_rms_epsilon");
        eps_keys.extend(arch_keys(&architecture, "layer_norm_epsilon"));
        eps_keys.extend(arch_keys(&architecture, "attention.layer_norm_epsilon"));
        let rms_norm_eps = meta_num(metadata, &eps_keys).unwrap_or(1e-5) as f32;

        let mut theta_keys = arch_keys(&architecture, "rope.freq_base");
        theta_keys.push("general.rope_theta".into());
        let rope_theta = meta_num(metadata, &theta_keys).unwrap_or(10000.0) as f32;

        let mut scale_keys = arch_keys(&architecture, "rope.scaling.factor");
        scale_keys.push("general.rope_scaling_factor".into());
        let rope_scaling_factor = meta_num(metadata, &scale_keys).unwrap_or(1.0) as f32;
        let mut type_keys = arch_keys(&architecture, "rope.scaling.type");
        type_keys.push("general.rope_scaling_type".into());
        let rope_scaling_type = meta_str(metadata, &type_keys).unwrap_or_default();

        let expert_count = count("expert_count", 0.0);
        let expert_used_count = count("expert_used_count", expert_count as f64);
        let sliding_window = count("attention.sliding_window", 0.0);
        let swa_chunk_size = count("swa_chunk_size", 512.0).max(1);
        let max_seq_len = count("context_length", 2048.0);
        let q_lora_rank = count("attention.q_lora_rank", 0.0);
        let kv_lora_rank = count("attention.kv_lora_rank", 0.0);
        let qk_rope_head_dim = count("attention.qk_rope_head_dim", 0.0);
        let qk_nope_head_dim = count("attention.qk_nope_head_dim", 0.0);
        let sparse_top_k = count("attention.sparse_top_k", 0.0);
        let hybrid_pattern =
            meta_str(metadata, &["nve.attention_pattern".into()]).unwrap_or_else(|| "full".into());
        let layer_loop = meta_str(metadata, &["nve.layer_loop".into()]).and_then(|s| {
            let parts: Vec<&str> = s.split(':').collect();
            if parts.len() != 3 {
                return None;
            }
            Some(LayerLoop {
                from: parts[0].trim().parse().ok()?,
                to: parts[1].trim().parse().ok()?,
                repeats: parts[2].trim().parse().ok()?,
            })
        });

        Ok(Self {
            name,
            architecture,
            vocab_size,
            embedding_dim,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            max_seq_len,
            rms_norm_eps,
            rope_theta,
            rope_scaling_factor,
            rope_scaling_type,
            expert_count,
            expert_used_count,
            attention_head_dim,
            value_head_dim,
            ffn_intermediate_size: ffn,
            sliding_window,
            swa_chunk_size,
            q_lora_rank,
            kv_lora_rank,
            qk_rope_head_dim,
            qk_nope_head_dim,
            sparse_top_k,
            hybrid_pattern,
            layer_loop,
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerSpec {
    pub tokens: Vec<String>,
    pub scores: Vec<f32>,
    pub merges: Vec<String>,
    pub bos: u32,
    pub eos: u32,
    pub add_bos: bool,
    pub add_eos: bool,
}

impl TokenizerSpec {
    pub fn from_metadata(metadata: &HashMap<String, GgufMetadataValue>) -> Result<Self> {
        let tokens = meta_array(metadata, &["tokenizer.ggml.tokens".into()])
            .map(string_array)
            .unwrap_or_default();
        let scores = meta_array(metadata, &["tokenizer.ggml.scores".into()])
            .map(float_array)
            .unwrap_or_else(|| vec![0.0; tokens.len()]);
        let merges = meta_array(metadata, &["tokenizer.ggml.merges".into()])
            .map(string_array)
            .unwrap_or_default();
        let bos = scalar_num(metadata, "tokenizer.ggml.bos_token_id").unwrap_or(1.0) as u32;
        let eos = scalar_num(metadata, "tokenizer.ggml.eos_token_id").unwrap_or(2.0) as u32;
        let add_bos = scalar_num(metadata, "tokenizer.ggml.add_bos_token").unwrap_or(1.0) != 0.0;
        let add_eos = scalar_num(metadata, "tokenizer.ggml.add_eos_token").unwrap_or(0.0) != 0.0;
        Ok(Self {
            tokens,
            scores,
            merges,
            bos,
            eos,
            add_bos,
            add_eos,
        })
    }
}

pub struct Model {
    pub config: ModelConfig,
    pub reader: GgufReader,
    pub tensors: HashMap<String, Vec<u8>>,
    pub tokenizer: TokenizerSpec,
    dequant_cache: RefCell<HashMap<String, Vec<f32>>>,
    /// When set, tensor bytes are fetched from SSD/RAM on demand instead of
    /// being fully materialized at load time (AirLLM-style layer serving).
    pub tiered: Option<std::sync::Arc<tiered::TieredWeightStore>>,
}

impl Model {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut reader = GgufReader::open(&path)?;
        let metadata = reader.metadata().clone();
        let config = ModelConfig::from_metadata(&metadata)?;
        let tokenizer = TokenizerSpec::from_metadata(&metadata)?;
        let mut tensors = HashMap::new();
        for info in reader.tensors().to_vec() {
            let data = reader.read_tensor_data(&info)?;
            tensors.insert(info.name.clone(), data);
        }
        Ok(Self {
            config,
            reader,
            tensors,
            tokenizer,
            dequant_cache: RefCell::new(HashMap::new()),
            tiered: None,
        })
    }

    /// Open a GGUF with tiered residency: header in RAM, tensor data on SSD,
    /// LRU-cached in system RAM within `ram_budget_bytes` (0 = unbounded).
    pub fn open_tiered<P: AsRef<Path>>(
        path: P,
        ram_budget_bytes: u64,
        prefetch_depth: usize,
    ) -> Result<Self> {
        let reader = GgufReader::open(&path)?;
        let metadata = reader.metadata().clone();
        let config = ModelConfig::from_metadata(&metadata)?;
        let tokenizer = TokenizerSpec::from_metadata(&metadata)?;
        let store = std::sync::Arc::new(tiered::TieredWeightStore::open(
            path.as_ref().to_string_lossy().as_ref(),
            ram_budget_bytes,
            prefetch_depth,
        )?);
        Ok(Self {
            config,
            reader,
            tensors: HashMap::new(),
            tokenizer,
            dequant_cache: RefCell::new(HashMap::new()),
            tiered: Some(store),
        })
    }

    /// Fetch raw tensor bytes (from the tiered store when enabled).
    pub fn tensor_owned(&self, name: &str) -> Option<Vec<u8>> {
        if let Some(store) = &self.tiered {
            return store.tensor(name).ok().map(|b| (*b).clone());
        }
        self.tensors.get(name).cloned()
    }

    /// Fetch and dequantize f32 values (from the tiered store when enabled).
    pub fn tensor_f32_owned(&self, name: &str) -> Option<Vec<f32>> {
        if self.tiered.is_none() {
            return self.tensor_f32(name).map(|c| c.into_owned());
        }
        let info = self.reader.find_tensor(name)?;
        let raw = self.tensor_owned(name)?;
        quant::dequantize(info.tensor_type, &raw, info.num_elements() as usize).ok()
    }

    /// Drop dequantized weight caches (called at layer boundaries in tiered mode).
    pub fn clear_runtime_cache(&self) {
        self.dequant_cache.borrow_mut().clear();
    }

    /// Raw tensor bytes as stored in the GGUF file.
    pub fn get_tensor(&self, name: &str) -> Option<&Vec<u8>> {
        self.tensors.get(name)
    }

    /// Dequantized f32 values. Results are cached; owned clones keep the
    /// interior-mutable cache safe to use from `&self`.
    pub fn tensor_f32(&self, name: &str) -> Option<Cow<'_, [f32]>> {
        if let Some(values) = self.dequant_cache.borrow().get(name) {
            return Some(Cow::Owned(values.to_vec()));
        }
        let raw = self.tensors.get(name)?;
        let info = self.reader.find_tensor(name)?;
        let values = quant::dequantize(info.tensor_type, raw, info.num_elements() as usize).ok()?;
        self.dequant_cache
            .borrow_mut()
            .insert(name.to_string(), values.clone());
        Some(Cow::Owned(values))
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Declarative description of this model's architecture, if registered.
    pub fn arch_spec(&self) -> Option<novium_model_registry::ArchSpec> {
        novium_model_registry::lookup(&self.config.architecture)
    }

    /// Resolve a semantic weight role (see the registry's role keys) to the
    /// concrete GGUF tensor name for `layer`, falling back to the legacy
    /// llama.cpp naming scheme for unknown architectures/roles.
    pub fn tensor_name(&self, layer: usize, role: &str) -> String {
        novium_model_registry::resolve(&self.config.architecture, layer, None)
            .and_then(|names| names.get(role).cloned())
            .unwrap_or_else(|| fallback_tensor_name(layer, None, role))
    }

    /// Resolve a MoE expert weight role for `layer`/`expert`, with the same
    /// fallback behaviour as [`Model::tensor_name`].
    pub fn expert_tensor_name(&self, layer: usize, expert: usize, role: &str) -> String {
        novium_model_registry::resolve(&self.config.architecture, layer, Some(expert))
            .and_then(|names| names.get(role).cloned())
            .unwrap_or_else(|| fallback_tensor_name(layer, Some(expert), role))
    }

    pub fn metadata(&self) -> &HashMap<String, GgufMetadataValue> {
        self.reader.metadata()
    }

    pub fn reader(&self) -> &GgufReader {
        &self.reader
    }

    pub fn tokenizer(&self) -> &TokenizerSpec {
        &self.tokenizer
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf::GgufMetadataValue as V;

    #[test]
    fn layer_loop_schedule() {
        let lp = LayerLoop {
            from: 2,
            to: 5,
            repeats: 3,
        };
        assert_eq!(
            lp.schedule(8),
            vec![0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5, 6, 7]
        );
        let all = LayerLoop {
            from: 0,
            to: 4,
            repeats: 2,
        };
        assert_eq!(all.schedule(4), vec![0, 1, 2, 3, 0, 1, 2, 3]);
        let none = LayerLoop {
            from: 0,
            to: 0,
            repeats: 1,
        };
        assert_eq!(none.schedule(4), vec![0, 1, 2, 3]);
    }

    #[test]
    fn layer_loop_from_metadata() {
        let mut m = HashMap::new();
        m.insert("general.architecture".into(), V::String("llama".into()));
        m.insert("nve.layer_loop".into(), V::String("1:3:2".into()));
        let cfg = ModelConfig::from_metadata(&m).unwrap();
        assert_eq!(
            cfg.layer_loop,
            Some(LayerLoop {
                from: 1,
                to: 3,
                repeats: 2
            })
        );
    }

    fn sample_metadata() -> HashMap<String, V> {
        let mut m = HashMap::new();
        m.insert("general.architecture".into(), V::String("llama".into()));
        m.insert("general.name".into(), V::String("test-model".into()));
        m.insert(
            "tokenizer.ggml.tokens".into(),
            V::Array(vec![
                V::String("<unk>".into()),
                V::String("a".into()),
                V::String("b".into()),
            ]),
        );
        m.insert("llama.embedding_length".into(), V::Uint32(4096));
        m.insert("llama.block_count".into(), V::Uint32(32));
        m.insert("llama.attention.head_count".into(), V::Uint32(32));
        m.insert("llama.attention.head_count_kv".into(), V::Uint32(8));
        m.insert("llama.attention.key_length".into(), V::Uint32(128));
        m.insert("llama.feed_forward_length".into(), V::Uint32(11008));
        m.insert("llama.context_length".into(), V::Uint32(4096));
        m.insert("llama.rope.freq_base".into(), V::Float32(10000.0));
        m
    }

    #[test]
    fn test_model_config_default() {
        let config = ModelConfig::from_metadata(&HashMap::new()).unwrap();
        assert_eq!(config.architecture, "llama");
        assert_eq!(config.vocab_size, 0);
    }

    #[test]
    fn test_model_config_from_metadata() {
        let config = ModelConfig::from_metadata(&sample_metadata()).unwrap();
        assert_eq!(config.name, "test-model");
        assert_eq!(config.architecture, "llama");
        assert_eq!(config.vocab_size, 3);
        assert_eq!(config.embedding_dim, 4096);
        assert_eq!(config.num_layers, 32);
        assert_eq!(config.num_heads, 32);
        assert_eq!(config.num_kv_heads, 8);
        assert_eq!(config.head_dim, 128);
        assert_eq!(config.attention_head_dim, 128);
        assert_eq!(config.value_head_dim, 128);
        assert_eq!(config.intermediate_size, 11008);
        assert_eq!(config.ffn_intermediate_size, Some(11008));
        assert_eq!(config.max_seq_len, 4096);
        assert_eq!(config.rope_theta, 10000.0);
    }

    #[test]
    fn test_tokenizer_spec() {
        let spec = TokenizerSpec::from_metadata(&sample_metadata()).unwrap();
        assert_eq!(spec.tokens.len(), 3);
        assert_eq!(spec.scores, vec![0.0; 3]);
        assert!(spec.add_bos);
        assert!(!spec.add_eos);
        assert_eq!(spec.bos, 1);
        assert_eq!(spec.eos, 2);
    }
}
