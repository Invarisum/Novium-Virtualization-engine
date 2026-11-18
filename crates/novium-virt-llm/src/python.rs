//! Python bindings via PyO3 for the LLM inference engine.

use pyo3::prelude::*;
use std::sync::Mutex;

use crate::engine::InferenceEngine;
use crate::model::gguf::TokenizerSpec;
use crate::model::Model;
use crate::sampling::SamplingParams;
use crate::tokenize::Tokenizer;

#[pyclass]
struct PyInferenceEngine {
    inner: Mutex<InferenceEngine>,
}

#[pymethods]
impl PyInferenceEngine {
    #[new]
    #[pyo3(signature = (model_path, vocab, scores, bos_token=0, eos_token=1, kv_blocks=256, kv_block_size=256))]
    fn new(
        model_path: String,
        vocab: Vec<String>,
        scores: Vec<f32>,
        bos_token: u32,
        eos_token: u32,
        kv_blocks: usize,
        kv_block_size: usize,
    ) -> PyResult<Self> {
        let model = Model::load(&model_path)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        let tokenizer = TokenizerSpec::from_metadata(model.metadata())
            .ok()
            .and_then(|spec| Tokenizer::from_spec(&spec).ok())
            .unwrap_or_else(|_| Tokenizer::new(vocab, scores, bos_token, eos_token));
        let engine = InferenceEngine::new(model, tokenizer, kv_blocks, kv_block_size);
        Ok(Self {
            inner: Mutex::new(engine),
        })
    }

    #[pyo3(signature = (prompt, max_tokens=64, temperature=0.8, top_k=40, top_p=0.95))]
    fn generate(
        &self,
        prompt: String,
        max_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
    ) -> PyResult<String> {
        let mut engine = self.inner.lock().unwrap();
        engine.params = SamplingParams {
            temperature,
            top_k,
            top_p,
            ..SamplingParams::default()
        };
        engine
            .generate(&prompt, max_tokens)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))
    }

    fn encode(&self, text: String) -> PyResult<Vec<u32>> {
        let engine = self.inner.lock().unwrap();
        Ok(engine.tokenizer.encode(&text))
    }

    fn decode(&self, tokens: Vec<u32>) -> PyResult<String> {
        let engine = self.inner.lock().unwrap();
        Ok(engine.tokenizer.decode(&tokens))
    }
}

#[pymodule]
fn novium_virt(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyInferenceEngine>()?;
    Ok(())
}
