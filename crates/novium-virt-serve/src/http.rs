//! Minimal HTTP/1.1 server: manual request parsing, routing and responses.
//!
//! Requests are read until `\r\n\r\n`, `Content-Length` bytes of body are
//! consumed, and every response is sent with `Connection: close`. Streaming
//! responses use `Transfer-Encoding: chunked` carrying SSE `data:` frames.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use serde::Serialize;
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc::UnboundedReceiver;

use crate::{
    build_prompt_with_tools, ApiError, AppState, ChatCompletionRequest, ChatMessageResponse, Choice,
    CompletionRequest, CompletionResponse, EmbeddingData, EmbeddingRequest, EmbeddingResponse,
    EmbeddingUsage, GenParams, Metrics, ModelInfo, ModelList, StreamEvent, Usage,
};

const MAX_HEADER: usize = 64 * 1024;
const MAX_BODY: usize = 16 * 1024 * 1024;
const HEADER_TERM: &[u8] = b"\r\n\r\n";

// ---------------------------------------------------------------------------
// Parsed request
// ---------------------------------------------------------------------------

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

async fn read_request(socket: &mut TcpStream) -> Result<Option<Request>> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];

    let header_end = loop {
        if let Some(pos) = find_subslice(&buf, HEADER_TERM) {
            break pos + HEADER_TERM.len();
        }
        if buf.len() > MAX_HEADER {
            bail!("HTTP headers too large");
        }
        let n = socket.read(&mut tmp).await?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None); // clean client disconnect
            }
            bail!("incomplete HTTP headers");
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let header_text = std::str::from_utf8(&buf[..header_end])?;
    let mut lines = header_text.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("").to_string();

    let mut content_length = 0usize;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
    }
    if content_length > MAX_BODY {
        bail!("HTTP body too large");
    }

    while buf.len() < header_end + content_length {
        let n = socket.read(&mut tmp).await?;
        if n == 0 {
            bail!("incomplete HTTP body");
        }
        buf.extend_from_slice(&tmp[..n]);
    }

    let body = buf[header_end..header_end + content_length].to_vec();
    let path = target.split('?').next().unwrap_or(&target).to_string();
    Ok(Some(Request { method, path, body }))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

// ---------------------------------------------------------------------------
// Response abstraction
// ---------------------------------------------------------------------------

enum Response {
    Json { status: u16, value: Value },
    Text { status: u16, body: String },
    Sse { rx: UnboundedReceiver<StreamEvent>, ctx: StreamCtx, metrics: Arc<Metrics> },
}

impl Response {
    fn json(status: u16, value: Value) -> Self {
        Response::Json { status, value }
    }

    fn text(status: u16, body: String) -> Self {
        Response::Text { status, body }
    }

    fn status_code(&self) -> u16 {
        match self {
            Response::Json { status, .. } | Response::Text { status, .. } => *status,
            Response::Sse { .. } => 200,
        }
    }
}

fn error(status: u16, message: impl Into<String>) -> Response {
    Response::json(status, json!({ "error": ApiError::for_status(status, message) }))
}

// ---------------------------------------------------------------------------
// Connection handling & routing
// ---------------------------------------------------------------------------

pub(crate) async fn handle_connection(mut socket: TcpStream, state: Arc<AppState>) -> Result<()> {
    let request = match read_request(&mut socket).await? {
        Some(request) => request,
        None => return Ok(()),
    };

    state.metrics.inflight.fetch_add(1, Ordering::Relaxed);
    state.metrics.requests.fetch_add(1, Ordering::Relaxed);

    let started = Instant::now();
    let response = dispatch(&request, &state).await;
    if response.status_code() >= 400 {
        state.metrics.errors.fetch_add(1, Ordering::Relaxed);
    }

    let result = send_response(&mut socket, response).await;
    state.metrics.observe_latency(started.elapsed().as_millis() as u64);
    state.metrics.inflight.fetch_sub(1, Ordering::Relaxed);
    result
}

async fn dispatch(request: &Request, state: &Arc<AppState>) -> Response {
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/health") => Response::json(200, json!({ "status": "ok" })),
        ("GET", "/v1/models") => {
            let model = ModelInfo {
                id: state.generator.model_name().to_string(),
                object: "model",
                created: now_secs(),
                owned_by: "novium".into(),
            };
            match serde_json::to_value(ModelList { object: "list", data: vec![model] }) {
                Ok(value) => Response::json(200, value),
                Err(err) => error(500, format!("serialization failed: {err}")),
            }
        }
        ("POST", "/v1/completions") => handle_completions(request, state, false).await,
        ("POST", "/v1/chat/completions") => handle_completions(request, state, true).await,
        ("POST", "/v1/embeddings") => handle_embeddings(request, state),
        ("GET", "/metrics") => Response::text(200, state.metrics.render()),
        (_, path) if is_known_path(path) => error(405, "method not allowed"),
        _ => error(404, "not found"),
    }
}

fn is_known_path(path: &str) -> bool {
    matches!(
        path,
        "/health"
            | "/v1/models"
            | "/v1/completions"
            | "/v1/chat/completions"
            | "/v1/embeddings"
            | "/metrics"
    )
}

struct Prepared {
    prompt: String,
    model: String,
    params: GenParams,
}

fn prepare_completion(request: &Request, state: &AppState) -> std::result::Result<Prepared, Response> {
    let parsed: CompletionRequest = serde_json::from_slice(&request.body)
        .map_err(|err| error(400, format!("invalid request: {err}")))?;
    let prompt = parsed.prompt.clone().into_text();
    let model = parsed
        .model
        .clone()
        .unwrap_or_else(|| state.generator.model_name().to_string());
    Ok(Prepared { prompt, model, params: parsed.into_gen_params() })
}

fn prepare_chat(request: &Request, state: &AppState) -> std::result::Result<Prepared, Response> {
    let parsed: ChatCompletionRequest = serde_json::from_slice(&request.body)
        .map_err(|err| error(400, format!("invalid request: {err}")))?;
    if parsed.messages.is_empty() {
        return Err(error(400, "messages must not be empty"));
    }
    let model = parsed
        .model
        .clone()
        .unwrap_or_else(|| state.generator.model_name().to_string());
    let prompt = build_prompt_with_tools(&parsed.messages, &model, parsed.tools.as_ref());
    Ok(Prepared { prompt, model, params: parsed.into_gen_params() })
}

fn handle_embeddings(request: &Request, state: &Arc<AppState>) -> Response {
    let parsed: EmbeddingRequest = match serde_json::from_slice(&request.body) {
        Ok(parsed) => parsed,
        Err(err) => return error(400, format!("invalid request: {err}")),
    };
    let texts = match parsed.input_texts() {
        Ok(texts) => texts,
        Err(err) => return error(400, format!("{err}")),
    };

    let mut embeddings = match state.generator.embed(texts.clone()) {
        Ok(embeddings) => embeddings,
        Err(err) => return error(500, format!("embedding failed: {err}")),
    };

    // `dimensions` optionally truncates each returned vector. `encoding_format`
    // is accepted for OpenAI compatibility; float arrays are always returned.
    if let Some(dimensions) = parsed.dimensions {
        for embedding in &mut embeddings {
            embedding.truncate(dimensions);
        }
    }

    let data = embeddings
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| EmbeddingData { object: "embedding", index, embedding })
        .collect();
    let prompt_tokens: usize = texts.iter().map(|text| estimate_tokens(text)).sum();

    let response = EmbeddingResponse {
        object: "list",
        data,
        model: parsed.model,
        usage: EmbeddingUsage { prompt_tokens, total_tokens: prompt_tokens },
    };
    match serde_json::to_value(response) {
        Ok(value) => Response::json(200, value),
        Err(err) => error(500, format!("serialization failed: {err}")),
    }
}

async fn handle_completions(request: &Request, state: &Arc<AppState>, chat: bool) -> Response {
    let prepared = if chat {
        prepare_chat(request, state)
    } else {
        prepare_completion(request, state)
    };
    let prepared = match prepared {
        Ok(prepared) => prepared,
        Err(response) => return response,
    };

    let stream = prepared.params.stream.unwrap_or(false);
    let started = Instant::now();
    let receiver = match state
        .generator
        .generate_stream(prepared.prompt.clone(), prepared.params.clone())
    {
        Ok(receiver) => receiver,
        Err(err) => return error(500, format!("generation failed: {err}")),
    };

    let counter = state.next_id.fetch_add(1, Ordering::Relaxed);
    let id = if chat {
        format!("chatcmpl-{counter}")
    } else {
        format!("cmpl-{counter}")
    };
    let ctx = StreamCtx {
        id,
        created: now_secs(),
        model: prepared.model,
        chat,
        logprobs: prepared.params.logprobs.unwrap_or(0) > 0,
        started,
    };

    if stream {
        Response::Sse { rx: receiver, ctx, metrics: Arc::clone(&state.metrics) }
    } else {
        collect_response(receiver, ctx, &prepared.prompt, &state.metrics).await
    }
}

async fn collect_response(
    mut rx: UnboundedReceiver<StreamEvent>,
    ctx: StreamCtx,
    prompt: &str,
    metrics: &Metrics,
) -> Response {
    let mut text = String::new();
    let mut tokens = 0usize;
    let mut finish_reason = None;
    let mut last_logprob = None;
    let mut first = true;

    while let Some(event) = rx.recv().await {
        if first {
            metrics.observe_ttft(ctx.started.elapsed().as_millis() as u64);
            first = false;
        }
        text.push_str(&event.text);
        tokens += event.tokens;
        if event.logprob.is_some() {
            last_logprob = event.logprob;
        }
        if event.finish {
            finish_reason = Some("stop".to_string());
            break;
        }
    }

    metrics.tokens.fetch_add(tokens as u64, Ordering::Relaxed);
    if tokens == 0 {
        tokens = estimate_tokens(&text);
    }
    let prompt_tokens = estimate_tokens(prompt);

    let mut choice = Choice {
        index: 0,
        text: text.clone(),
        finish_reason,
        logprobs: make_logprobs(last_logprob, &text),
        message: None,
    };
    if ctx.chat {
        choice.message = Some(ChatMessageResponse { role: "assistant".into(), content: text });
    }

    let response = CompletionResponse {
        id: ctx.id,
        object: (if ctx.chat { "chat.completion" } else { "text_completion" }).to_string(),
        created: ctx.created,
        model: ctx.model,
        choices: vec![choice],
        usage: Usage {
            prompt_tokens,
            completion_tokens: tokens,
            total_tokens: prompt_tokens + tokens,
        },
    };

    match serde_json::to_value(response) {
        Ok(value) => Response::json(200, value),
        Err(err) => error(500, format!("serialization failed: {err}")),
    }
}

fn estimate_tokens(text: &str) -> usize {
    text.split_whitespace().count()
}

fn make_logprobs(logprob: Option<f32>, token: &str) -> Option<Value> {
    logprob.map(|value| {
        json!({ "content": [{ "token": token, "logprob": value }] })
    })
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

// ---------------------------------------------------------------------------
// Response writing
// ---------------------------------------------------------------------------

async fn send_response(socket: &mut TcpStream, response: Response) -> Result<()> {
    match response {
        Response::Json { status, value } => {
            let body = serde_json::to_vec(&value)?;
            write_buffered(socket, status, "application/json", &body).await?;
        }
        Response::Text { status, body } => {
            write_buffered(socket, status, "text/plain; charset=utf-8", body.as_bytes()).await?;
        }
        Response::Sse { mut rx, ctx, metrics } => {
            write_sse(socket, &mut rx, ctx, &metrics).await?;
        }
    }
    socket.flush().await?;
    Ok(())
}

async fn write_buffered(
    socket: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        reason_phrase(status),
        content_type,
        body.len()
    );
    socket.write_all(header.as_bytes()).await?;
    socket.write_all(body).await?;
    Ok(())
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        500 => "Internal Server Error",
        _ => "Unknown",
    }
}

struct StreamCtx {
    id: String,
    created: u64,
    model: String,
    chat: bool,
    logprobs: bool,
    /// Instant the generation request was issued, used for time-to-first-token.
    started: Instant,
}

async fn write_sse(
    socket: &mut TcpStream,
    rx: &mut UnboundedReceiver<StreamEvent>,
    ctx: StreamCtx,
    metrics: &Metrics,
) -> Result<()> {
    let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n\r\n";
    socket.write_all(header.as_bytes()).await?;

    let mut first = true;
    while let Some(event) = rx.recv().await {
        if first {
            metrics.observe_ttft(ctx.started.elapsed().as_millis() as u64);
        }
        metrics.tokens.fetch_add(event.tokens as u64, Ordering::Relaxed);
        write_http_chunk(socket, stream_chunk(&ctx, &event, false, first).as_bytes()).await?;
        first = false;

        if event.finish {
            write_http_chunk(socket, stream_chunk(&ctx, &event, true, false).as_bytes()).await?;
            break;
        }
    }

    write_http_chunk(socket, b"data: [DONE]\n\n").await?;
    socket.write_all(b"0\r\n\r\n").await?;
    Ok(())
}

async fn write_http_chunk(socket: &mut TcpStream, data: &[u8]) -> Result<()> {
    socket.write_all(format!("{:X}\r\n", data.len()).as_bytes()).await?;
    socket.write_all(data).await?;
    socket.write_all(b"\r\n").await?;
    Ok(())
}

#[derive(Serialize)]
struct TextStreamChoice {
    index: usize,
    text: String,
    finish_reason: Option<&'static str>,
    logprobs: Option<Value>,
}

#[derive(Serialize)]
struct CompletionChunk<'a> {
    id: &'a str,
    object: &'a str,
    created: u64,
    model: &'a str,
    choices: Vec<TextStreamChoice>,
}

#[derive(Serialize)]
struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
}

#[derive(Serialize)]
struct ChatStreamChoice {
    index: usize,
    delta: Delta,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct ChatChunk<'a> {
    id: &'a str,
    object: &'a str,
    created: u64,
    model: &'a str,
    choices: Vec<ChatStreamChoice>,
}

fn stream_chunk(ctx: &StreamCtx, event: &StreamEvent, finish: bool, first: bool) -> String {
    let payload = if ctx.chat {
        let delta = Delta {
            role: if first { Some("assistant") } else { None },
            content: if finish { None } else { Some(event.text.clone()) },
        };
        serde_json::to_string(&ChatChunk {
            id: &ctx.id,
            object: "chat.completion.chunk",
            created: ctx.created,
            model: &ctx.model,
            choices: vec![ChatStreamChoice {
                index: 0,
                delta,
                finish_reason: if finish { Some("stop") } else { None },
            }],
        })
    } else {
        serde_json::to_string(&CompletionChunk {
            id: &ctx.id,
            object: "text_completion",
            created: ctx.created,
            model: &ctx.model,
            choices: vec![TextStreamChoice {
                index: 0,
                text: if finish { String::new() } else { event.text.clone() },
                finish_reason: if finish { Some("stop") } else { None },
                logprobs: if ctx.logprobs && !finish {
                    make_logprobs(event.logprob, &event.text)
                } else {
                    None
                },
            }],
        })
    };

    format!("data: {}\n\n", payload.unwrap_or_else(|_| "{}".to_string()))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_response_serializes_expected_shape() {
        let response = CompletionResponse {
            id: "cmpl-1".into(),
            object: "text_completion".into(),
            created: 123,
            model: "m".into(),
            choices: vec![Choice {
                index: 0,
                text: "hello".into(),
                finish_reason: Some("stop".into()),
                logprobs: None,
                message: None,
            }],
            usage: Usage { prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 },
        };
        let value = serde_json::to_value(&response).unwrap();
        assert_eq!(value["id"], "cmpl-1");
        assert_eq!(value["object"], "text_completion");
        assert_eq!(value["choices"][0]["text"], "hello");
        assert_eq!(value["choices"][0]["finish_reason"], "stop");
        assert_eq!(value["usage"]["total_tokens"], 3);
        assert!(value["choices"][0].get("message").is_none());
    }

    #[test]
    fn chat_response_includes_message_and_omits_none_logprobs() {
        let response = CompletionResponse {
            id: "chatcmpl-1".into(),
            object: "chat.completion".into(),
            created: 0,
            model: "m".into(),
            choices: vec![Choice {
                index: 0,
                text: "hi".into(),
                finish_reason: Some("stop".into()),
                logprobs: None,
                message: Some(ChatMessageResponse { role: "assistant".into(), content: "hi".into() }),
            }],
            usage: Usage { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        };
        let value = serde_json::to_value(&response).unwrap();
        assert_eq!(value["choices"][0]["message"]["role"], "assistant");
        assert_eq!(value["choices"][0]["message"]["content"], "hi");
        assert!(value["choices"][0]["logprobs"].is_null());
    }

    #[test]
    fn error_response_has_standard_envelope() {
        let response = error(400, "bad input");
        let value = match response {
            Response::Json { status, value } => {
                assert_eq!(status, 400);
                value
            }
            _ => panic!("expected JSON response"),
        };
        assert_eq!(value["error"]["message"], "bad input");
        assert_eq!(value["error"]["type"], "invalid_request_error");
        assert!(value["error"]["code"].is_null());
    }

    #[test]
    fn server_errors_use_server_error_type() {
        let value = match error(500, "boom") {
            Response::Json { status, value } => {
                assert_eq!(status, 500);
                value
            }
            _ => panic!("expected JSON response"),
        };
        assert_eq!(value["error"]["type"], "server_error");
        assert_eq!(value["error"]["message"], "boom");
    }

    #[test]
    fn embeddings_route_is_known() {
        assert!(is_known_path("/v1/embeddings"));
    }

    #[test]
    fn sse_chunks_follow_openai_delta_format() {
        let ctx = StreamCtx {
            id: "chatcmpl-1".into(),
            created: 0,
            model: "m".into(),
            chat: true,
            logprobs: false,
            started: Instant::now(),
        };
        let event = StreamEvent { text: "Hi".into(), finish: false, tokens: 1, logprob: None };
        let chunk = stream_chunk(&ctx, &event, false, true);
        assert!(chunk.starts_with("data: "));
        assert!(chunk.ends_with("\n\n"));
        let value: Value = serde_json::from_str(chunk.trim_start_matches("data: ").trim()).unwrap();
        assert_eq!(value["object"], "chat.completion.chunk");
        assert_eq!(value["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(value["choices"][0]["delta"]["content"], "Hi");

        let done = stream_chunk(&ctx, &event, true, false);
        let value: Value = serde_json::from_str(done.trim_start_matches("data: ").trim()).unwrap();
        assert_eq!(value["choices"][0]["finish_reason"], "stop");
        assert_eq!(value["choices"][0]["delta"], json!({}));
    }

    #[test]
    fn find_subslice_detects_header_terminator() {
        let data = b"GET / HTTP/1.1\r\nHost: x\r\n\r\nbody";
        assert_eq!(find_subslice(data, HEADER_TERM), Some(23));
    }

    #[test]
    fn gen_params_defaults_are_none() {
        let params = GenParams::default();
        assert!(params.temperature.is_none());
        assert!(params.max_tokens.is_none());
    }

    #[test]
    fn reason_phrases_are_correct() {
        assert_eq!(reason_phrase(200), "OK");
        assert_eq!(reason_phrase(404), "Not Found");
        assert_eq!(reason_phrase(405), "Method Not Allowed");
    }
}
