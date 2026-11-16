//! OpenAI-compatible HTTP serving layer for the Novium LLM engine.
//!
//! A tiny, dependency-free HTTP/1.1 server built directly on `tokio::net::TcpListener`.
//! It exposes `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`
//! and `/metrics`. Generation is delegated to a user supplied [`TextGenerator`],
//! which hands back a channel of [`StreamEvent`]s; the same channel drives both
//! buffered responses and chunked SSE streaming.

pub mod chat;
pub mod http;

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tokio::sync::mpsc::UnboundedReceiver;

pub use chat::build_prompt;

// ---------------------------------------------------------------------------
// Generation interface
// ---------------------------------------------------------------------------

/// Sampling / generation parameters, mirroring the common OpenAI knobs plus a
/// few extras (`top_k`, `min_p`, `repetition_penalty`).
#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct GenParams {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub max_tokens: Option<usize>,
    pub repetition_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Option<Vec<String>>,
    pub stream: Option<bool>,
    pub logprobs: Option<usize>,
}

/// One incremental piece of generated text emitted by a [`TextGenerator`].
#[derive(Debug, Clone)]
pub struct StreamEvent {
    pub text: String,
    pub finish: bool,
    pub tokens: usize,
    pub logprob: Option<f32>,
}

/// Implemented by an inference engine to feed the HTTP layer.
pub trait TextGenerator: Send + Sync + 'static {
    fn model_name(&self) -> &str;
    fn generate_stream(
        &self,
        prompt: String,
        params: GenParams,
    ) -> anyhow::Result<UnboundedReceiver<StreamEvent>>;
}

// ---------------------------------------------------------------------------
// Chat
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
pub struct Metrics {
    pub requests: AtomicU64,
    pub tokens: AtomicU64,
    pub errors: AtomicU64,
    pub inflight: AtomicUsize,
}

impl Metrics {
    /// Render metrics as plain text (Prometheus text exposition format).
    pub fn render(&self) -> String {
        format!(
            "# HELP novium_requests_total Total HTTP requests.\n\
             # TYPE novium_requests_total counter\n\
             novium_requests_total {}\n\
             # HELP novium_tokens_total Total generated tokens.\n\
             # TYPE novium_tokens_total counter\n\
             novium_tokens_total {}\n\
             # HELP novium_errors_total Total failed requests.\n\
             # TYPE novium_errors_total counter\n\
             novium_errors_total {}\n\
             # HELP novium_inflight Requests currently being served.\n\
             # TYPE novium_inflight gauge\n\
             novium_inflight {}\n",
            self.requests.load(Ordering::Relaxed),
            self.tokens.load(Ordering::Relaxed),
            self.errors.load(Ordering::Relaxed),
            self.inflight.load(Ordering::Relaxed),
        )
    }
}

// ---------------------------------------------------------------------------
// Shared application state
// ---------------------------------------------------------------------------

pub(crate) struct AppState {
    pub(crate) generator: Arc<dyn TextGenerator>,
    pub(crate) metrics: Arc<Metrics>,
    pub(crate) next_id: AtomicU64,
}

/// Bind `addr` and serve requests until the process is stopped. Each accepted
/// connection is spawned onto the Tokio runtime so requests run concurrently.
pub async fn run_server(generator: Arc<dyn TextGenerator>, addr: &str) -> anyhow::Result<()> {
    let listener = TcpListener::bind(addr).await?;
    let state = Arc::new(AppState {
        generator,
        metrics: Arc::new(Metrics::default()),
        next_id: AtomicU64::new(1),
    });

    tracing::info!("novium-virt-serve listening on http://{}", addr);
    loop {
        let (socket, peer) = listener.accept().await?;
        let state = Arc::clone(&state);
        tokio::spawn(async move {
            if let Err(err) = http::handle_connection(socket, state).await {
                tracing::warn!("connection from {} failed: {:#}", peer, err);
            }
        });
    }
}

// ---------------------------------------------------------------------------
// OpenAI-style request / response models
// ---------------------------------------------------------------------------

/// A JSON field that accepts either a single value or a list of values.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum OneOrMany<T> {
    One(T),
    Many(Vec<T>),
}

impl<T> OneOrMany<T> {
    pub fn into_vec(self) -> Vec<T> {
        match self {
            OneOrMany::One(v) => vec![v],
            OneOrMany::Many(v) => v,
        }
    }
}

impl OneOrMany<String> {
    pub fn into_text(self) -> String {
        match self {
            OneOrMany::One(s) => s,
            OneOrMany::Many(v) => v.join("\n"),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    pub model: Option<String>,
    pub prompt: OneOrMany<String>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub stream: Option<bool>,
    pub stop: Option<OneOrMany<String>>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub logprobs: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub stream: Option<bool>,
    pub stop: Option<OneOrMany<String>>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub logprobs: Option<usize>,
}

fn params_from(
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    max_tokens: Option<usize>,
    stream: Option<bool>,
    stop: Option<OneOrMany<String>>,
    seed: Option<u64>,
    logprobs: Option<usize>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
) -> GenParams {
    GenParams {
        temperature,
        top_k,
        top_p,
        min_p: None,
        max_tokens,
        // OpenAI's frequency/presence penalties are approximated by the
        // generator's repetition penalty when no native field is supplied.
        repetition_penalty: frequency_penalty
            .or(presence_penalty)
            .map(|p| 1.0 + p),
        seed,
        stop: stop.map(OneOrMany::into_vec),
        stream,
        logprobs,
    }
}

impl CompletionRequest {
    pub fn into_gen_params(self) -> GenParams {
        params_from(
            self.temperature,
            self.top_k,
            self.top_p,
            self.max_tokens,
            self.stream,
            self.stop,
            self.seed,
            self.logprobs,
            self.frequency_penalty,
            self.presence_penalty,
        )
    }
}

impl ChatCompletionRequest {
    pub fn into_gen_params(self) -> GenParams {
        params_from(
            self.temperature,
            self.top_k,
            self.top_p,
            self.max_tokens,
            self.stream,
            self.stop,
            self.seed,
            self.logprobs,
            self.frequency_penalty,
            self.presence_penalty,
        )
    }
}

#[derive(Debug, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: String,
}

#[derive(Debug, Serialize)]
pub struct ModelList {
    pub object: &'static str,
    pub data: Vec<ModelInfo>,
}

#[derive(Debug, Serialize)]
pub struct ChatMessageResponse {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Serialize)]
pub struct Choice {
    pub index: usize,
    pub text: String,
    pub finish_reason: Option<String>,
    pub logprobs: Option<serde_json::Value>,
    /// Chat responses use `message` instead of `text`; included here when the
    /// request was a chat completion so the payload is OpenAI compatible.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<ChatMessageResponse>,
}

#[derive(Debug, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_request_deserializes_string_and_stop_list() {
        let r: CompletionRequest = serde_json::from_str(
            r#"{"model":"m","prompt":"hello","max_tokens":32,"temperature":0.7,
                "stream":false,"stop":["\n","END"]}"#,
        )
        .unwrap();
        assert_eq!(r.model.as_deref(), Some("m"));
        assert_eq!(r.prompt.clone().into_text(), "hello");
        let params = r.into_gen_params();
        assert_eq!(params.max_tokens, Some(32));
        assert_eq!(params.temperature, Some(0.7));
        assert_eq!(params.stop, Some(vec!["\n".into(), "END".into()]));
    }

    #[test]
    fn completion_request_accepts_prompt_array() {
        let r: CompletionRequest =
            serde_json::from_str(r#"{"prompt":["a","b"]}"#).unwrap();
        assert_eq!(r.prompt.into_text(), "a\nb");
    }

    #[test]
    fn chat_request_deserializes_messages() {
        let r: ChatCompletionRequest = serde_json::from_str(
            r#"{"model":"m","messages":[
                 {"role":"system","content":"Be brief"},
                 {"role":"user","content":"Hi"}],"temperature":0.1}"#,
        )
        .unwrap();
        assert_eq!(r.messages.len(), 2);
        assert_eq!(r.messages[1].role, "user");
        assert_eq!(r.into_gen_params().temperature, Some(0.1));
    }

    #[test]
    fn model_list_serializes() {
        let v = serde_json::to_value(ModelList {
            object: "list",
            data: vec![ModelInfo {
                id: "m".into(),
                object: "model",
                created: 0,
                owned_by: "novium".into(),
            }],
        })
        .unwrap();
        assert_eq!(v["object"], "list");
        assert_eq!(v["data"][0]["id"], "m");
        assert_eq!(v["data"][0]["owned_by"], "novium");
    }

    #[test]
    fn metrics_render_is_plain_text() {
        let m = Metrics::default();
        m.requests.fetch_add(3, Ordering::Relaxed);
        let text = m.render();
        assert!(text.contains("novium_requests_total 3"));
        assert!(text.contains("novium_inflight 0"));
    }
}
