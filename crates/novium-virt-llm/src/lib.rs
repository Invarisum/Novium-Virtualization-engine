//! LLM inference engine: GGUF model loading, tokenization, transformer graph, sampling.
//! Built on the Novium Virtualization Engine infrastructure for heterogeneous execution.

pub mod model;
pub mod tokenize;
pub mod graph;
pub mod sampling;
pub mod engine;
pub use engine::batch::{BatchConfig, BatchEngine, Stats as BatchStats};

#[cfg(feature = "python")]
pub mod python;

pub use engine::InferenceEngine;
pub use model::{Model, ModelConfig};
