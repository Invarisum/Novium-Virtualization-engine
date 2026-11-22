//! Minimal HTTP/1.1 server: manual request parsing, routing and responses.
//!
//! Requests are read until `\r\n\r\n`, `Content-Length` bytes of body are
//! consumed, and every response is sent with `Connection: close` plus an
//! `X-Request-Id` correlation header. Streaming responses use
//! `Transfer-Encoding: chunked` carrying SSE `data:` frames.

use std::net::SocketAddr;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use novium_errors::catalog::{self, ErrorCode};
use serde::Serialize;
use serde_json::{json, Value};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::timeout;

use crate::limits::validate_request;
use crate::{
    build_prompt, build_prompt_with_tools, extract_tool_calls, next_request_id, tool_prompt,
    ApiError, AppState, ChatCompletionRequest, ChatMessageResponse, Choice, CompletionRequest,
    CompletionResponse, EmbeddingData, EmbeddingRequest, EmbeddingResponse, EmbeddingUsage,
    EngineControl,
    GenParams, MessagesContent, MessagesRequest, MessagesResponse, MessagesUsage, Metrics,
    ModelInfo, ModelList, ReasoningParser, RerankRequest, RerankResponse, RerankResult,
    ServerLimits, StreamEvent, Usage,
};

const MAX_HEADER: usize = 64 * 1024;
const HEADER_TERM: &[u8] = b"\r\n\r\n";
/// How long the WebSocket endpoint waits for an optional prompt message from
/// the client before falling back to the default prompt.
const WS_PROMPT_WAIT_MS: u64 = 200;

// ---------------------------------------------------------------------------
// Parsed request
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
    /// Lower-cased header names mapped to their trimmed values. Retained so
    /// the WebSocket upgrade can validate the `Sec-WebSocket-Key` header.
    headers: Vec<(String, String)>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// A parse failure that should be returned to the client as an HTTP error,
/// as opposed to an actual I/O error which is logged and closes the socket.
#[derive(Debug)]
enum ReadFailure {
    Reject(u16, String),
    Io(anyhow::Error),
}

/// Read one request from `socket`, enforcing header/body limits and a timeout
/// on each individual read. The reader is generic so tests can feed it a
/// byte slice directly.
async fn read_request<R: AsyncRead + Unpin>(
    socket: &mut R,
    max_body: usize,
    read_timeout_ms: u64,
) -> Result<Option<Request>, ReadFailure> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let read_timeout = Duration::from_millis(read_timeout_ms);

    let header_end = loop {
        if let Some(pos) = find_subslice(&buf, HEADER_TERM) {
            break pos + HEADER_TERM.len();
        }
        if buf.len() > MAX_HEADER {
            return Err(ReadFailure::Reject(
                431,
                "HTTP headers too large".to_owned(),
            ));
        }
        let n = timeout(read_timeout, socket.read(&mut tmp))
            .await
            .map_err(|_| ReadFailure::Reject(408, "request read timeout".to_owned()))?
            .map_err(|e| ReadFailure::Io(e.into()))?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(None); // clean client disconnect
            }
            return Err(ReadFailure::Reject(
                400,
                "incomplete HTTP headers".to_owned(),
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let header_text = std::str::from_utf8(&buf[..header_end])
        .map_err(|err| ReadFailure::Reject(400, format!("invalid HTTP headers: {err}")))?;
    let mut lines = header_text.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("").to_string();
    let path = match normalize_path(&target) {
        Ok(path) => path,
        Err(_) => return Err(ReadFailure::Reject(400, "invalid request path".to_owned())),
    };

    let mut content_length = 0usize;
    let mut headers = Vec::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            let name = name.trim();
            let value = value.trim();
            if name.eq_ignore_ascii_case("content-length") {
                content_length = value.parse().map_err(|_| {
                    ReadFailure::Reject(400, "invalid Content-Length header".to_owned())
                })?;
            }
            headers.push((name.to_ascii_lowercase(), value.to_string()));
        }
    }
    // HTTP/1.1 requires a Host header; reject ambiguous requests early so
    // they cannot reach routing or be used for cache/poisoning attacks.
    if !headers
        .iter()
        .any(|(name, value)| name.eq_ignore_ascii_case("host") && !value.is_empty())
    {
        return Err(ReadFailure::Reject(
            400,
            "missing or invalid Host header".to_owned(),
        ));
    }
    if content_length > max_body {
        return Err(ReadFailure::Reject(
            413,
            format!("request body too large: maximum is {max_body} bytes"),
        ));
    }

    while buf.len() < header_end + content_length {
        let n = timeout(read_timeout, socket.read(&mut tmp))
            .await
            .map_err(|_| ReadFailure::Reject(408, "request read timeout".to_owned()))?
            .map_err(|e| ReadFailure::Io(e.into()))?;
        if n == 0 {
            return Err(ReadFailure::Reject(400, "incomplete HTTP body".to_owned()));
        }
        buf.extend_from_slice(&tmp[..n]);
    }

    let body = buf[header_end..header_end + content_length].to_vec();
    Ok(Some(Request {
        method,
        path,
        body,
        headers,
    }))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Validate and normalize a request target into a path safe for routing.
///
/// Rejects traversal (`..`), doubled slashes, backslashes, percent-encoded
/// traversal (`%2e%2e`, `..%2f`, ...) and targets that are not absolute paths.
/// The query string and fragment are discarded. The returned path is the
/// original (still percent-encoded) path, so ordinary routes are unaffected.
fn normalize_path(target: &str) -> std::result::Result<String, ()> {
    let without_query = target.split('?').next().unwrap_or(target);
    let path = without_query.split('#').next().unwrap_or(without_query);
    if !path.starts_with('/') || path.contains("//") || path.contains('\\') || path.contains("..") {
        return Err(());
    }
    let decoded = percent_decode(path);
    if !decoded.starts_with('/')
        || decoded.contains("//")
        || decoded.contains('\\')
        || decoded.contains("..")
    {
        return Err(());
    }
    Ok(path.to_owned())
}

/// Decode `%XX` escapes for validation only. Malformed escapes are kept
/// verbatim; the resulting bytes are lossily decoded as UTF-8.
fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_value(bytes[i + 1]), hex_value(bytes[i + 2])) {
                out.push(hi * 16 + lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Response abstraction
// ---------------------------------------------------------------------------

enum Response {
    Json {
        status: u16,
        value: Value,
    },
    Text {
        status: u16,
        body: String,
    },
    Sse {
        rx: UnboundedReceiver<StreamEvent>,
        ctx: StreamCtx,
        metrics: Arc<Metrics>,
    },
}

impl Response {
    fn json(status: u16, value: Value) -> Self {
        Response::Json { status, value }
    }

    #[allow(dead_code)]
    fn text(status: u16, body: String) -> Self {
        Response::Text { status, body }
    }

    fn status_code(&self) -> u16 {
        match self {
            Response::Json { status, .. } | Response::Text { status, .. } => *status,
            Response::Sse { .. } => 200,
        }
    }

    /// Stamp the per-request correlation id into an error envelope.
    fn set_request_id(&mut self, id: &str) {
        if let Response::Json { value, .. } = self {
            if let Some(err) = value.get_mut("error").and_then(|v| v.as_object_mut()) {
                err.insert("request_id".to_owned(), json!(id));
            }
        }
    }

    /// Input tokens reported by a buffered response, if any.
    fn tokens_in(&self) -> u64 {
        if let Response::Json { value, .. } = self {
            let usage = &value["usage"];
            return usage
                .get("prompt_tokens")
                .or_else(|| usage.get("input_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
        }
        0
    }

    /// Output tokens reported by a buffered response. Streaming responses
    /// accumulate their total while writing, so they report zero here.
    fn tokens_out(&self) -> u64 {
        if let Response::Json { value, .. } = self {
            let usage = &value["usage"];
            return usage
                .get("completion_tokens")
                .or_else(|| usage.get("output_tokens"))
                .or_else(|| usage.get("total_tokens"))
                .and_then(Value::as_u64)
                .unwrap_or(0);
        }
        0
    }

    /// Machine-readable error code from a JSON error envelope.
    fn error_code(&self) -> Option<String> {
        if let Response::Json { value, .. } = self {
            return value
                .get("error")
                .and_then(|error| error.get("code"))
                .and_then(Value::as_str)
                .map(str::to_owned);
        }
        None
    }
}

fn error(status: u16, message: impl Into<String>) -> Response {
    error_coded(status, catalog::code_for_status(status), message)
}

/// Build an error response with an explicit catalog code while preserving the
/// HTTP status chosen by the caller.
fn error_coded(status: u16, code: ErrorCode, message: impl Into<String>) -> Response {
    Response::json(
        status,
        json!({ "error": ApiError::for_code(code, message) }),
    )
}

/// Error envelope with an explicit reason code (e.g. `missing_api_key`).
///
/// Numeric code, remediation and error type come from the shared catalog; only
/// the symbolic `code` is replaced with the precise authentication reason.
fn error_with_code(
    status: u16,
    catalog_code: ErrorCode,
    reason: &str,
    message: impl Into<String>,
) -> Response {
    let mut api_error = ApiError::for_code(catalog_code, message);
    api_error.code = Some(reason.to_owned());
    Response::json(status, json!({ "error": api_error }))
}

// ---------------------------------------------------------------------------
// Connection handling & routing
// ---------------------------------------------------------------------------

pub(crate) async fn handle_connection(
    mut socket: TcpStream,
    state: &Arc<AppState>,
    peer: SocketAddr,
) -> Result<()> {
    let request_id = next_request_id();
    let request = match read_request(
        &mut socket,
        state.limits.max_body_bytes,
        state.limits.read_timeout_ms,
    )
    .await
    {
        Ok(Some(request)) => request,
        Ok(None) => return Ok(()),
        Err(ReadFailure::Reject(status, message)) => {
            let mut response = error(status, message);
            response.set_request_id(&request_id);
            let status = response.status_code();
            let error_code = response.error_code();
            let headers = response_headers(state, None);
            let result = send_with_timeout(
                &mut socket,
                response,
                &request_id,
                state.limits.write_timeout_ms,
                &headers,
            )
            .await;
            audit_request(state, &peer, &request_id, "", "", status, error_code, 0, 0);
            return result.map(|_| ());
        }
        Err(ReadFailure::Io(err)) => return Err(err),
    };

    // Security and CORS headers are attached to every response, including
    // errors and preflight replies. The Origin is only ever reflected when the
    // configured allowlist says so.
    let headers = response_headers(state, request.header("origin"));

    state.metrics.requests.fetch_add(1, Ordering::Relaxed);

    // A WebSocket upgrade takes over the socket: it writes the raw 101
    // handshake and then streams text frames, so it bypasses the usual
    // request/response pipeline.
    if request.method == "GET" && request.path == "/ws" && state.ws_enabled {
        let result = handle_ws_upgrade(&mut socket, &request, state, &request_id, &headers).await;
        audit_request(
            state,
            &peer,
            &request_id,
            &request.method,
            &request.path,
            if result.is_ok() { 101 } else { 500 },
            None,
            0,
            0,
        );
        return result;
    }

    let started = Instant::now();
    let mut response = dispatch(&request, state, &peer).await;
    response.set_request_id(&request_id);
    if response.status_code() >= 400 {
        state.metrics.errors.fetch_add(1, Ordering::Relaxed);
    }

    let status = response.status_code();
    let error_code = response.error_code();
    let tokens_in = response.tokens_in();
    let result = send_with_timeout(
        &mut socket,
        response,
        &request_id,
        state.limits.write_timeout_ms,
        &headers,
    )
    .await;
    let tokens_out = *result.as_ref().unwrap_or(&0);
    state
        .metrics
        .observe_latency(started.elapsed().as_millis() as u64);
    audit_request(
        state,
        &peer,
        &request_id,
        &request.method,
        &request.path,
        status,
        error_code,
        tokens_in,
        tokens_out,
    );
    result.map(|_| ())
}

/// Static hardening headers plus the CORS headers allowed by policy.
fn response_headers(state: &AppState, origin: Option<&str>) -> Vec<(String, String)> {
    let mut headers = crate::cors::cors_headers(&state.cors, origin);
    headers.extend([
        ("x-content-type-options".to_owned(), "nosniff".to_owned()),
        ("x-frame-options".to_owned(), "DENY".to_owned()),
        ("referrer-policy".to_owned(), "no-referrer".to_owned()),
        ("cache-control".to_owned(), "no-store".to_owned()),
    ]);
    headers
}

/// Append exactly one audit event per handled request.
#[allow(clippy::too_many_arguments)]
fn audit_request(
    state: &AppState,
    peer: &SocketAddr,
    request_id: &str,
    method: &str,
    path: &str,
    status: u16,
    error_code: Option<String>,
    tokens_in: u64,
    tokens_out: u64,
) {
    state.audit.record(crate::audit::AuditEvent {
        ts_ms: now_ms(),
        request_id: request_id.to_owned(),
        method: method.to_owned(),
        path: path.to_owned(),
        status,
        client_ip: peer.ip().to_string(),
        tokens_in,
        tokens_out,
        error_code,
    });
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Perform the RFC 6455 upgrade on `GET /ws`, then stream generation events
/// back as JSON text frames followed by a final `{"done":true}` frame.
async fn handle_ws_upgrade(
    socket: &mut TcpStream,
    request: &Request,
    state: &Arc<AppState>,
    request_id: &str,
    extra_headers: &[(String, String)],
) -> Result<()> {
    let upgrade = request.header("upgrade").unwrap_or("");
    let connection = request.header("connection").unwrap_or("");
    let handshake_error = if !upgrade.eq_ignore_ascii_case("websocket") {
        Some("websocket upgrade required")
    } else if !connection
        .split(',')
        .any(|v| v.trim().eq_ignore_ascii_case("upgrade"))
    {
        Some("websocket upgrade required")
    } else if request.header("sec-websocket-key").is_none() {
        Some("missing Sec-WebSocket-Key header")
    } else {
        None
    };

    if let Some(message) = handshake_error {
        let mut response = error(400, message);
        response.set_request_id(request_id);
        return send_with_timeout(
            socket,
            response,
            request_id,
            state.limits.write_timeout_ms,
            extra_headers,
        )
        .await
        .map(|_| ());
    }

    let key = request.header("sec-websocket-key").unwrap_or("");
    let handshake = match crate::ws::handshake_response(key) {
        Ok(bytes) => bytes,
        Err(err) => {
            let mut response = error(400, format!("invalid websocket handshake: {err}"));
            response.set_request_id(request_id);
            return send_with_timeout(
                socket,
                response,
                request_id,
                state.limits.write_timeout_ms,
                extra_headers,
            )
            .await
            .map(|_| ());
        }
    };

    // Add the same hardening/CORS headers to the 101 handshake as to every
    // other response; the raw upgrade bytes from `ws` end in `\r\n\r\n`.
    let handshake = inject_handshake_headers(handshake, extra_headers);
    socket.write_all(&handshake).await?;
    socket.flush().await?;

    // An optional first text message supplies the prompt; clients that only
    // want to consume the stream may omit it.
    let prompt = match tokio::time::timeout(
        Duration::from_millis(WS_PROMPT_WAIT_MS),
        crate::ws::recv_text(socket),
    )
    .await
    {
        Ok(Ok(text)) if !text.trim().is_empty() => text,
        _ => "Hello".to_string(),
    };

    let started = Instant::now();
    let mut rx = match state
        .generator
        .generate_stream(prompt, GenParams::default())
    {
        Ok(rx) => rx,
        Err(err) => {
            let body = json!({ "error": format!("generation failed: {err}") }).to_string();
            crate::ws::send_text(socket, &body).await?;
            return Ok(());
        }
    };

    let mut first = true;
    while let Some(event) = rx.recv().await {
        if first {
            state
                .metrics
                .observe_ttft(started.elapsed().as_millis() as u64);
            first = false;
        }
        state
            .metrics
            .tokens
            .fetch_add(event.tokens as u64, Ordering::Relaxed);
        let text = serde_json::to_string(&json!({
            "text": event.text,
            "finish": event.finish,
            "tokens": event.tokens,
        }))?;
        crate::ws::send_text(socket, &text).await?;
        if event.finish {
            break;
        }
    }
    crate::ws::send_text(socket, r#"{"done":true}"#).await?;
    socket.flush().await?;
    Ok(())
}

/// Best-effort `503` for a connection rejected by admission control.
pub(crate) async fn reject_busy(mut socket: TcpStream, state: &Arc<AppState>) {
    let request_id = next_request_id();
    let mut response = error(503, "too many connections");
    response.set_request_id(&request_id);
    let headers = response_headers(state, None);
    if let Err(err) = send_with_timeout(
        &mut socket,
        response,
        &request_id,
        state.limits.write_timeout_ms,
        &headers,
    )
    .await
    {
        tracing::debug!("failed to send connection-limit rejection: {err}");
    }
}

async fn send_with_timeout(
    socket: &mut TcpStream,
    response: Response,
    request_id: &str,
    write_timeout_ms: u64,
    extra_headers: &[(String, String)],
) -> Result<u64> {
    match timeout(
        Duration::from_millis(write_timeout_ms),
        send_response(socket, response, request_id, extra_headers),
    )
    .await
    {
        Ok(result) => result,
        Err(_) => bail!("response write timeout"),
    }
}

async fn dispatch(request: &Request, state: &Arc<AppState>, peer: &SocketAddr) -> Response {
    // Authentication runs before routing so protected paths cannot be
    // probed through method/path differences, and so health endpoints are
    // protected too when keys are configured.
    if let Err(failure) = crate::auth::authorize(&state.auth, &request.headers) {
        let catalog_code = match failure.code {
            401 => catalog::E_SECURITY_UNAUTHORIZED,
            403 => catalog::E_SECURITY_FORBIDDEN,
            _ => catalog::E_SERVING_INTERNAL,
        };
        let message = match failure.reason {
            "missing_api_key" => "missing API key",
            "invalid_api_key" => "invalid API key",
            "no_api_keys_configured" => "server has no API keys configured",
            _ => "request rejected",
        };
        return error_with_code(failure.code, catalog_code, failure.reason, message);
    }

    // CORS preflight never reaches a resource handler.
    if request.method == "OPTIONS" {
        return Response::text(204, String::new());
    }

    // Rate limiting is opt-in and applies to POST (generation) endpoints.
    if request.method == "POST" {
        if let Some(limiter) = &state.rate_limiter {
            if !limiter.try_take_for(&peer.ip().to_string(), 1.0) {
                return error(429, "rate limit exceeded");
            }
        }
    }

    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/build") => Response::json(
            200,
            serde_json::to_value(novium_virt_build_info::BUILD_INFO)
                .unwrap_or_else(|_| json!({ "version": "unknown" })),
        ),
        ("GET", "/health") => {
            if let Some(health) = &state.health {
                let snapshot = health.snapshot();
                let status = if snapshot.live { 200 } else { 503 };
                Response::json(
                    status,
                    serde_json::to_value(snapshot).unwrap_or_else(|_| json!({ "status": "error" })),
                )
            } else {
                Response::json(200, json!({ "status": "ok" }))
            }
        }
        ("GET", "/ready") => {
            if let Some(health) = &state.health {
                let snapshot = health.snapshot();
                let ready = snapshot.ready && !state.shutdown.is_shutdown();
                let status = if ready { 200 } else { 503 };
                Response::json(
                    status,
                    serde_json::to_value(snapshot)
                        .unwrap_or_else(|_| json!({ "status": "not_ready" })),
                )
            } else if state.shutdown.is_shutdown() || !state.generator.is_ready() {
                error(503, "service is not ready")
            } else {
                Response::json(200, json!({ "status": "ready" }))
            }
        }
        ("GET", "/ws") => error_coded(
            404,
            novium_errors::E_IO_NOT_FOUND,
            "websocket support is disabled",
        ),
        ("POST", "/shutdown") => {
            // Manual shutdown hook: the primary mechanism on Windows, where no
            // POSIX signal handlers are installed.
            state.shutdown.trigger();
            Response::json(200, json!({ "status": "shutting_down" }))
        }
        ("GET", "/v1/models") => {
            let model = ModelInfo {
                id: state.generator.model_name().to_string(),
                object: "model",
                created: now_secs(),
                owned_by: "novium".into(),
                permission: vec![],
            };
            let build = serde_json::to_value(novium_virt_build_info::BUILD_INFO)
                .unwrap_or_else(|_| json!({ "version": "unknown" }));
            let built_list = serde_json::to_value(ModelList {
                object: "list",
                data: vec![model],
                build: build.clone(),
            });
            match built_list {
                Ok(mut value) => {
                    // Alias for clients that look for `build_info` by name.
                    value["build_info"] = build;
                    Response::json(200, value)
                }
                Err(err) => error(500, format!("serialization failed: {err}")),
            }
        }
        ("POST", "/v1/completions") => handle_completions(request, state, false).await,
        ("POST", "/v1/chat/completions") => handle_completions(request, state, true).await,
        ("POST", "/v1/messages") => handle_messages(request, state).await,
        ("POST", "/v1/embeddings") => handle_embeddings(request, state),
        ("POST", "/v1/rerank") => handle_rerank(request, state),
        ("POST", "/v1/engine/control") => handle_engine_control(request, state),
        ("GET", "/metrics") => Response::text(200, state.metrics.render()),
        (_, path) if is_known_path(path) => error(405, "method not allowed"),
        _ => error_coded(404, novium_errors::E_IO_NOT_FOUND, "not found"),
    }
}

fn is_known_path(path: &str) -> bool {
    matches!(
        path,
        "/health"
            | "/build"
            | "/ready"
            | "/ws"
            | "/shutdown"
            | "/v1/models"
            | "/v1/completions"
            | "/v1/chat/completions"
            | "/v1/messages"
            | "/v1/embeddings"
            | "/v1/rerank"
            | "/v1/engine/control"
            | "/metrics"
    )
}

struct Prepared {
    prompt: String,
    model: String,
    params: GenParams,
}

fn apply_limits(
    prompt: &str,
    max_tokens: Option<usize>,
    limits: &ServerLimits,
) -> Option<Response> {
    match validate_request(Some(estimate_tokens(prompt)), max_tokens, limits) {
        Ok(()) => None,
        Err(err) => Some(error(400, format!("invalid request: {err}"))),
    }
}

fn prepare_completion(
    request: &Request,
    state: &AppState,
) -> std::result::Result<Prepared, Response> {
    let parsed: CompletionRequest = serde_json::from_slice(&request.body)
        .map_err(|err| error(400, format!("invalid request: {err}")))?;
    let prompt = parsed.prompt.clone().into_text();
    if let Some(response) = apply_limits(&prompt, parsed.max_tokens, &state.limits) {
        return Err(response);
    }
    let model = parsed
        .model
        .clone()
        .unwrap_or_else(|| state.generator.model_name().to_string());
    Ok(Prepared {
        prompt,
        model,
        params: parsed.into_gen_params(),
    })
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
    if let Some(response) = apply_limits(&prompt, parsed.max_tokens, &state.limits) {
        return Err(response);
    }
    Ok(Prepared {
        prompt,
        model,
        params: parsed.into_gen_params(),
    })
}

fn handle_engine_control(request: &Request, state: &Arc<AppState>) -> Response {
    let control: EngineControl = match serde_json::from_slice(&request.body) {
        Ok(control) => control,
        Err(err) => return error(400, format!("invalid control request: {err}")),
    };
    match state.generator.apply_control(control) {
        Ok(()) => Response::json(200, json!({ "status": "ok" })),
        Err(err) => error(500, format!("control failed: {err}")),
    }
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
    if texts.len() > state.limits.max_batch {
        return error(
            400,
            format!(
                "embedding batch of {} exceeds the limit of {}",
                texts.len(),
                state.limits.max_batch
            ),
        );
    }

    let mut embeddings = match state.generator.embed(texts.clone()) {
        Ok(embeddings) => embeddings,
        Err(err) => return error(500, format!("embedding failed: {err}")),
    };

    // `dimensions` optionally truncates each returned vector. `encoding_format`
    // is accepted by the chat API; float arrays are always returned.
    if let Some(dimensions) = parsed.dimensions {
        for embedding in &mut embeddings {
            embedding.truncate(dimensions);
        }
    }

    let data = embeddings
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| EmbeddingData {
            object: "embedding",
            index,
            embedding,
        })
        .collect();
    let prompt_tokens: usize = texts.iter().map(|text| estimate_tokens(text)).sum();

    let response = EmbeddingResponse {
        object: "list",
        data,
        model: parsed.model,
        usage: EmbeddingUsage {
            prompt_tokens,
            total_tokens: prompt_tokens,
        },
    };
    match serde_json::to_value(response) {
        Ok(value) => Response::json(200, value),
        Err(err) => error(500, format!("serialization failed: {err}")),
    }
}

/// Anthropic-style `POST /v1/messages`. Uses the same generator as the OpenAI
/// endpoints and returns a buffered `message` object.
async fn handle_messages(request: &Request, state: &Arc<AppState>) -> Response {
    let parsed: MessagesRequest = match serde_json::from_slice(&request.body) {
        Ok(parsed) => parsed,
        Err(err) => return error(400, format!("invalid request: {err}")),
    };
    if parsed.messages.is_empty() {
        return error(400, "messages must not be empty");
    }

    let model = parsed
        .model
        .clone()
        .unwrap_or_else(|| state.generator.model_name().to_string());

    let mut chat_messages = Vec::with_capacity(parsed.messages.len() + 1);
    let system = parsed.system_text();
    if !system.is_empty() {
        chat_messages.push(crate::ChatMessage {
            role: "system".into(),
            content: system,
        });
    }
    for message in &parsed.messages {
        chat_messages.push(crate::ChatMessage {
            role: message.role.clone(),
            content: message.text(),
        });
    }

    let mut prompt = build_prompt(&chat_messages, &model);
    if let Some(tools) = parsed.tools.as_ref() {
        let block = tool_prompt(tools);
        if !block.is_empty() {
            prompt.push('\n');
            prompt.push_str(&block);
        }
    }
    if let Some(response) = apply_limits(&prompt, parsed.max_tokens, &state.limits) {
        return response;
    }

    let started = Instant::now();
    let params = parsed.into_gen_params();
    let mut receiver = match state.generator.generate_stream(prompt.clone(), params) {
        Ok(receiver) => receiver,
        Err(err) => return error(500, format!("generation failed: {err}")),
    };

    let mut text = String::new();
    let mut tokens = 0usize;
    let mut first = true;
    while let Some(event) = receiver.recv().await {
        if first {
            state
                .metrics
                .observe_ttft(started.elapsed().as_millis() as u64);
            first = false;
        }
        text.push_str(&event.text);
        tokens += event.tokens;
        if event.finish {
            break;
        }
    }
    state
        .metrics
        .tokens
        .fetch_add(tokens as u64, Ordering::Relaxed);
    if tokens == 0 {
        tokens = estimate_tokens(&text);
    }

    let (_, answer) = ReasoningParser::new("think").split(&text);
    let answer = if answer.is_empty() {
        crate::strip_tags(&text)
    } else {
        answer
    };
    let counter = state.next_id.fetch_add(1, Ordering::Relaxed);
    let response = MessagesResponse {
        id: format!("msg-{counter}"),
        kind: "message",
        role: "assistant",
        content: vec![MessagesContent {
            kind: "text",
            text: answer,
        }],
        model,
        stop_reason: "end_turn",
        usage: MessagesUsage {
            input_tokens: estimate_tokens(&prompt),
            output_tokens: tokens,
        },
    };
    match serde_json::to_value(response) {
        Ok(value) => Response::json(200, value),
        Err(err) => error(500, format!("serialization failed: {err}")),
    }
}

/// Cohere-style `POST /v1/rerank`. Reuses [`crate::TextGenerator::embed`] to
/// embed the query and documents, then sorts by cosine similarity.
fn handle_rerank(request: &Request, state: &Arc<AppState>) -> Response {
    let parsed: RerankRequest = match serde_json::from_slice(&request.body) {
        Ok(parsed) => parsed,
        Err(err) => return error(400, format!("invalid request: {err}")),
    };
    if parsed.query.trim().is_empty() {
        return error(400, "query must not be empty");
    }
    if parsed.documents.is_empty() {
        return error(400, "documents must not be empty");
    }
    if parsed.documents.len() > state.limits.max_batch {
        return error(
            400,
            format!(
                "rerank batch of {} exceeds the limit of {}",
                parsed.documents.len(),
                state.limits.max_batch
            ),
        );
    }

    let count = parsed.documents.len() + 1;
    let mut texts = Vec::with_capacity(count);
    texts.push(parsed.query.clone());
    texts.extend(parsed.documents.iter().cloned());

    let embeddings = match state.generator.embed(texts) {
        Ok(embeddings) => embeddings,
        // The default `embed` implementation is the "unsupported" signal.
        Err(err) => {
            return error_coded(
                501,
                novium_errors::E_KERNEL_UNSUPPORTED,
                format!("rerank unavailable: {err}"),
            )
        }
    };
    if embeddings.len() != count {
        return error(
            500,
            format!(
                "embedding count mismatch: expected {count}, got {}",
                embeddings.len()
            ),
        );
    }

    let query_embedding = &embeddings[0];
    let mut results: Vec<RerankResult> = embeddings
        .iter()
        .skip(1)
        .enumerate()
        .map(|(index, embedding)| RerankResult {
            index,
            relevance_score: cosine_similarity(query_embedding, embedding),
        })
        .collect();
    results.sort_by(|a, b| {
        b.relevance_score
            .partial_cmp(&a.relevance_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if let Some(top_n) = parsed.top_n {
        results.truncate(top_n);
    }

    let model = parsed
        .model
        .unwrap_or_else(|| state.generator.model_name().to_string());
    let response = RerankResponse {
        object: "rerank",
        model,
        results,
    };
    match serde_json::to_value(response) {
        Ok(value) => Response::json(200, value),
        Err(err) => error(500, format!("serialization failed: {err}")),
    }
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    let mut dot = 0.0f32;
    let mut norm_a = 0.0f32;
    let mut norm_b = 0.0f32;
    for i in 0..len {
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a.sqrt() * norm_b.sqrt())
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
        Response::Sse {
            rx: receiver,
            ctx,
            metrics: Arc::clone(&state.metrics),
        }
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
        let parser = ReasoningParser::new("think");
        let has_reasoning = parser.contains(&text);
        let (reasoning, answer) = parser.split(&text);
        let tool_calls = extract_tool_calls(&text);
        let content = if has_reasoning { answer } else { text.clone() };
        choice.message = Some(ChatMessageResponse {
            role: "assistant".into(),
            content,
            tool_calls: if tool_calls.is_empty() {
                None
            } else {
                Some(tool_calls)
            },
            reasoning_content: if has_reasoning { Some(reasoning) } else { None },
        });
    }

    let response = CompletionResponse {
        id: ctx.id,
        object: (if ctx.chat {
            "chat.completion"
        } else {
            "text_completion"
        })
        .to_string(),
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
    logprob.map(|value| json!({ "content": [{ "token": token, "logprob": value }] }))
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

async fn send_response(
    socket: &mut TcpStream,
    response: Response,
    request_id: &str,
    extra_headers: &[(String, String)],
) -> Result<u64> {
    let tokens_out = response.tokens_out();
    match response {
        Response::Json { status, value } => {
            let body = serde_json::to_vec(&value)?;
            write_buffered(
                socket,
                status,
                "application/json",
                &body,
                request_id,
                extra_headers,
            )
            .await?;
        }
        Response::Text { status, body } => {
            write_buffered(
                socket,
                status,
                "text/plain; charset=utf-8",
                body.as_bytes(),
                request_id,
                extra_headers,
            )
            .await?;
        }
        Response::Sse {
            mut rx,
            ctx,
            metrics,
        } => {
            return write_sse(socket, &mut rx, ctx, &metrics, request_id, extra_headers).await;
        }
    }
    socket.flush().await?;
    Ok(tokens_out)
}

async fn write_buffered(
    socket: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
    request_id: &str,
    extra_headers: &[(String, String)],
) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nX-Request-Id: {}\r\nConnection: close\r\n",
        status,
        reason_phrase(status),
        content_type,
        body.len(),
        request_id
    );
    let header = append_headers(header, extra_headers);
    socket.write_all(header.as_bytes()).await?;
    socket.write_all(body).await?;
    Ok(())
}

/// Insert response headers into a WebSocket `101` handshake just before its
/// terminating blank line.
fn inject_handshake_headers(handshake: Vec<u8>, extra: &[(String, String)]) -> Vec<u8> {
    if !handshake.ends_with(b"\r\n\r\n") {
        return handshake;
    }
    let prefix = String::from_utf8_lossy(&handshake[..handshake.len() - 2]).into_owned();
    append_headers(prefix, extra).into_bytes()
}

/// Append validated headers and terminate the header block.
///
/// Names and values are stripped of CR/LF so a configured value can never
/// inject additional headers or split the response.
fn append_headers(mut base: String, extra: &[(String, String)]) -> String {
    for (name, value) in extra {
        let safe_name: String = name
            .chars()
            .filter(|c| *c != '\r' && *c != '\n' && *c != ':')
            .collect();
        let safe_value: String = value.chars().filter(|c| *c != '\r' && *c != '\n').collect();
        if safe_name.is_empty() {
            continue;
        }
        base.push_str(&safe_name);
        base.push_str(": ");
        base.push_str(&safe_value);
        base.push_str("\r\n");
    }
    base.push_str("\r\n");
    base
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Content Too Large",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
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
    request_id: &str,
    extra_headers: &[(String, String)],
) -> Result<u64> {
    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nX-Request-Id: {}\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n",
        request_id
    );
    let header = append_headers(header, extra_headers);
    socket.write_all(header.as_bytes()).await?;

    let mut first = true;
    let mut tokens_out = 0u64;
    while let Some(event) = rx.recv().await {
        if first {
            metrics.observe_ttft(ctx.started.elapsed().as_millis() as u64);
        }
        metrics
            .tokens
            .fetch_add(event.tokens as u64, Ordering::Relaxed);
        tokens_out += event.tokens as u64;
        write_http_chunk(socket, stream_chunk(&ctx, &event, false, first).as_bytes()).await?;
        first = false;

        if event.finish {
            write_http_chunk(socket, stream_chunk(&ctx, &event, true, false).as_bytes()).await?;
            break;
        }
    }

    write_http_chunk(socket, b"data: [DONE]\n\n").await?;
    socket.write_all(b"0\r\n\r\n").await?;
    socket.flush().await?;
    Ok(tokens_out)
}

async fn write_http_chunk(socket: &mut TcpStream, data: &[u8]) -> Result<()> {
    socket
        .write_all(format!("{:X}\r\n", data.len()).as_bytes())
        .await?;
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
            content: if finish {
                None
            } else {
                Some(event.text.clone())
            },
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
                text: if finish {
                    String::new()
                } else {
                    event.text.clone()
                },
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
    use crate::ratelimit::RateLimiter;
    use crate::shutdown::ShutdownSignal;
    use crate::TextGenerator;
    use std::sync::atomic::AtomicU64;
    use tokio::sync::mpsc;

    struct Mock;

    impl TextGenerator for Mock {
        fn model_name(&self) -> &str {
            "mock"
        }

        fn generate_stream(
            &self,
            _prompt: String,
            _params: GenParams,
        ) -> anyhow::Result<UnboundedReceiver<StreamEvent>> {
            let (tx, rx) = mpsc::unbounded_channel();
            tx.send(StreamEvent {
                text: "hi".into(),
                finish: true,
                tokens: 1,
                logprob: None,
            })
            .unwrap();
            Ok(rx)
        }
    }

    fn peer() -> SocketAddr {
        SocketAddr::from(([127, 0, 0, 1], 12345))
    }

    fn test_state(limits: ServerLimits, limiter: Option<Arc<RateLimiter>>) -> Arc<AppState> {
        Arc::new(AppState {
            generator: Arc::new(Mock),
            metrics: Arc::new(Metrics::default()),
            next_id: AtomicU64::new(1),
            limits,
            shutdown: ShutdownSignal::new(),
            rate_limiter: limiter,
            health: None,
            ws_enabled: false,
            auth: crate::AuthConfig::default(),
            cors: crate::CorsConfig::default(),
            audit: Arc::new(crate::AuditLog::new(16)),
        })
    }

    fn post(path: &str, body: &str) -> Request {
        Request {
            method: "POST".into(),
            path: path.into(),
            body: body.as_bytes().to_vec(),
            headers: Vec::new(),
        }
    }

    fn get(path: &str) -> Request {
        Request {
            method: "GET".into(),
            path: path.into(),
            body: Vec::new(),
            headers: Vec::new(),
        }
    }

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
            usage: Usage {
                prompt_tokens: 2,
                completion_tokens: 1,
                total_tokens: 3,
            },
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
                message: Some(ChatMessageResponse {
                    role: "assistant".into(),
                    content: "hi".into(),
                    tool_calls: None,
                    reasoning_content: None,
                }),
            }],
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 1,
                total_tokens: 2,
            },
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
        assert_eq!(value["error"]["code"], "E_SERVING_BAD_REQUEST");
        assert_eq!(value["error"]["numeric"], 5001);
        assert!(!value["error"]["remediation"].as_str().unwrap().is_empty());
        assert_eq!(value["error"]["retryable"], false);
        assert!(value["error"]["request_id"]
            .as_str()
            .unwrap()
            .starts_with("req-"));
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
        assert_eq!(value["error"]["code"], "E_SERVING_INTERNAL");
        assert_eq!(value["error"]["numeric"], 5005);
    }

    #[test]
    fn explicit_code_envelope_uses_catalog_metadata() {
        let value = match error_coded(404, novium_errors::E_IO_NOT_FOUND, "missing") {
            Response::Json { status, value } => {
                assert_eq!(status, 404);
                value
            }
            _ => panic!("expected JSON response"),
        };
        assert_eq!(value["error"]["code"], "E_IO_NOT_FOUND");
        assert_eq!(value["error"]["numeric"], 9001);
        assert_eq!(value["error"]["retryable"], false);
        assert!(!value["error"]["remediation"].as_str().unwrap().is_empty());
    }

    #[test]
    fn embeddings_route_is_known() {
        assert!(is_known_path("/v1/embeddings"));
        assert!(is_known_path("/ready"));
        assert!(is_known_path("/shutdown"));
    }

    #[test]
    fn new_routes_are_registered_as_known_paths() {
        assert!(is_known_path("/v1/messages"));
        assert!(is_known_path("/v1/rerank"));
        assert!(!is_known_path("/v1/unknown"));
    }

    #[test]
    fn sse_chunks_follow_delta_format() {
        let ctx = StreamCtx {
            id: "chatcmpl-1".into(),
            created: 0,
            model: "m".into(),
            chat: true,
            logprobs: false,
            started: Instant::now(),
        };
        let event = StreamEvent {
            text: "Hi".into(),
            finish: false,
            tokens: 1,
            logprob: None,
        };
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
        assert_eq!(reason_phrase(413), "Content Too Large");
        assert_eq!(reason_phrase(429), "Too Many Requests");
        assert_eq!(reason_phrase(501), "Not Implemented");
        assert_eq!(reason_phrase(503), "Service Unavailable");
    }

    #[tokio::test]
    async fn oversized_body_is_rejected_with_413() {
        let body = "x".repeat(64);
        let raw = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let mut reader = raw.as_bytes();
        let err = read_request(&mut reader, 16, 1000).await.unwrap_err();
        match err {
            ReadFailure::Reject(status, message) => {
                assert_eq!(status, 413);
                assert!(message.contains("body"));
            }
            other => panic!("expected 413 rejection, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn validation_error_envelope_includes_request_id() {
        let limits = ServerLimits {
            max_max_tokens: 4,
            ..ServerLimits::default()
        };
        let state = test_state(limits, None);
        let request = post("/v1/completions", r#"{"prompt":"hello","max_tokens":100}"#);

        let mut response = dispatch(&request, &state, &peer()).await;
        response.set_request_id("req-test-1");
        match response {
            Response::Json { status, value } => {
                assert_eq!(status, 400);
                assert_eq!(value["error"]["type"], "invalid_request_error");
                assert_eq!(value["error"]["code"], "E_SERVING_BAD_REQUEST");
                assert_eq!(value["error"]["numeric"], 5001);
                assert!(value["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("max_tokens"));
                assert_eq!(value["error"]["request_id"], "req-test-1");
            }
            _ => panic!("expected JSON error envelope"),
        }
    }

    #[tokio::test]
    async fn rate_limited_request_returns_429() {
        let limiter = Arc::new(RateLimiter::new(1.0, 0.0));
        let state = test_state(ServerLimits::default(), Some(limiter));
        let request = post("/v1/completions", r#"{"prompt":"hi"}"#);

        assert_eq!(dispatch(&request, &state, &peer()).await.status_code(), 200);
        let second = dispatch(&request, &state, &peer()).await;
        match second {
            Response::Json { status, value } => {
                assert_eq!(status, 429);
                assert_eq!(value["error"]["type"], "rate_limit_error");
                assert_eq!(value["error"]["code"], "E_SERVING_RATE_LIMIT");
                assert_eq!(value["error"]["numeric"], 5002);
                assert_eq!(value["error"]["retryable"], true);
                assert!(!value["error"]["remediation"].as_str().unwrap().is_empty());
            }
            _ => panic!("expected JSON error envelope"),
        }
    }

    #[tokio::test]
    async fn ready_is_200_then_503_after_shutdown() {
        let state = test_state(ServerLimits::default(), None);
        let request = get("/ready");
        assert_eq!(dispatch(&request, &state, &peer()).await.status_code(), 200);
        state.shutdown.trigger();
        let response = dispatch(&request, &state, &peer()).await;
        assert_eq!(response.status_code(), 503);
        assert!(state.shutdown.is_shutdown());
    }

    #[tokio::test]
    async fn responses_carry_request_id_header() {
        let handle = crate::spawn_server(Arc::new(Mock), "127.0.0.1:0", ServerLimits::default())
            .await
            .unwrap();
        let mut stream = TcpStream::connect(handle.addr).await.unwrap();
        stream
            .write_all(b"GET /ready HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.unwrap();
        let text = String::from_utf8_lossy(&buf);
        assert!(text.contains("200 OK"), "{text}");
        assert!(text.contains("X-Request-Id: req-"), "{text}");
        handle.shutdown.trigger();
    }

    // --- new serving APIs -------------------------------------------------

    struct RichMock;

    impl TextGenerator for RichMock {
        fn model_name(&self) -> &str {
            "rich"
        }

        fn generate_stream(
            &self,
            _prompt: String,
            _params: GenParams,
        ) -> anyhow::Result<UnboundedReceiver<StreamEvent>> {
            let (tx, rx) = mpsc::unbounded_channel();
            tx.send(StreamEvent {
                text: "<think>checking the weather</think>Here you go. \
                       {\"tool\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}"
                    .into(),
                finish: true,
                tokens: 5,
                logprob: None,
            })
            .unwrap();
            Ok(rx)
        }
    }

    struct EmbedMock;

    impl TextGenerator for EmbedMock {
        fn model_name(&self) -> &str {
            "embed"
        }

        fn generate_stream(
            &self,
            _prompt: String,
            _params: GenParams,
        ) -> anyhow::Result<UnboundedReceiver<StreamEvent>> {
            Mock.generate_stream(_prompt, _params)
        }

        fn embed(&self, texts: Vec<String>) -> anyhow::Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|text| {
                    if text.contains("best") {
                        vec![1.0, 0.0]
                    } else {
                        vec![0.0, 1.0]
                    }
                })
                .collect())
        }
    }

    fn state_with(generator: Arc<dyn TextGenerator>) -> Arc<AppState> {
        Arc::new(AppState {
            generator,
            metrics: Arc::new(Metrics::default()),
            next_id: AtomicU64::new(1),
            limits: ServerLimits::default(),
            shutdown: ShutdownSignal::new(),
            rate_limiter: None,
            health: None,
            ws_enabled: false,
            auth: crate::AuthConfig::default(),
            cors: crate::CorsConfig::default(),
            audit: Arc::new(crate::AuditLog::new(16)),
        })
    }

    #[tokio::test]
    async fn messages_route_returns_anthropic_envelope() {
        let state = test_state(ServerLimits::default(), None);
        let request = post(
            "/v1/messages",
            r#"{"model":"mock","max_tokens":8,"system":"Be brief",
                 "messages":[{"role":"user","content":"Hi"}]}"#,
        );
        let response = dispatch(&request, &state, &peer()).await;
        match response {
            Response::Json { status, value } => {
                assert_eq!(status, 200);
                assert_eq!(value["id"], "msg-1");
                assert_eq!(value["type"], "message");
                assert_eq!(value["role"], "assistant");
                assert_eq!(value["content"][0]["type"], "text");
                assert_eq!(value["content"][0]["text"], "hi");
                assert_eq!(value["model"], "mock");
                assert_eq!(value["stop_reason"], "end_turn");
                assert!(value["usage"]["input_tokens"].as_u64().unwrap() > 0);
                assert_eq!(value["usage"]["output_tokens"], 1);
            }
            _ => panic!("expected JSON response"),
        }
    }

    #[tokio::test]
    async fn chat_response_includes_tool_calls_and_reasoning_content() {
        let state = state_with(Arc::new(RichMock));
        let request = post(
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"weather?"}]}"#,
        );
        let response = dispatch(&request, &state, &peer()).await;
        match response {
            Response::Json { status, value } => {
                assert_eq!(status, 200);
                let message = &value["choices"][0]["message"];
                assert_eq!(message["reasoning_content"], "checking the weather");
                assert_eq!(message["tool_calls"][0]["id"], "call_1");
                assert_eq!(message["tool_calls"][0]["name"], "get_weather");
                assert_eq!(message["tool_calls"][0]["arguments"]["city"], "Paris");
                let content = message["content"].as_str().unwrap();
                assert!(content.contains("Here you go."), "{content}");
                assert!(!content.contains("<think>"), "{content}");
            }
            _ => panic!("expected JSON response"),
        }
    }

    #[tokio::test]
    async fn rerank_without_embed_support_returns_501() {
        let state = test_state(ServerLimits::default(), None);
        let request = post("/v1/rerank", r#"{"query":"q","documents":["a","b"]}"#);
        let response = dispatch(&request, &state, &peer()).await;
        assert_eq!(response.status_code(), 501);
        match response {
            Response::Json { value, .. } => {
                assert_eq!(value["error"]["code"], "E_KERNEL_UNSUPPORTED");
                assert_eq!(value["error"]["numeric"], 8001);
            }
            _ => panic!("expected JSON error envelope"),
        }
    }

    #[tokio::test]
    async fn rerank_returns_ranked_indices_and_scores() {
        let state = state_with(Arc::new(EmbedMock));
        let request = post(
            "/v1/rerank",
            r#"{"model":"embed","query":"best","documents":["best doc","other"],"top_n":2}"#,
        );
        let response = dispatch(&request, &state, &peer()).await;
        match response {
            Response::Json { status, value } => {
                assert_eq!(status, 200);
                assert_eq!(value["object"], "rerank");
                assert_eq!(value["model"], "embed");
                let results = value["results"].as_array().unwrap();
                assert_eq!(results.len(), 2);
                assert_eq!(results[0]["index"], 0);
                assert_eq!(results[1]["index"], 1);
                assert!(
                    results[0]["relevance_score"].as_f64().unwrap()
                        > results[1]["relevance_score"].as_f64().unwrap()
                );
            }
            _ => panic!("expected JSON response"),
        }
    }

    #[tokio::test]
    async fn models_route_includes_permission_and_build_info() {
        let state = test_state(ServerLimits::default(), None);
        let response = dispatch(&get("/v1/models"), &state, &peer()).await;
        match response {
            Response::Json { status, value } => {
                assert_eq!(status, 200);
                assert_eq!(value["data"][0]["owned_by"], "novium");
                assert_eq!(value["data"][0]["permission"], json!([]));
                assert!(value["build"]["version"].is_string());
            }
            _ => panic!("expected JSON response"),
        }
    }

    #[tokio::test]
    async fn health_and_ready_use_health_state_when_provided() {
        let health = Arc::new(crate::health::HealthState::new());
        let state: Arc<AppState> = Arc::new(AppState {
            generator: Arc::new(Mock),
            metrics: Arc::new(Metrics::default()),
            next_id: AtomicU64::new(1),
            limits: ServerLimits::default(),
            shutdown: ShutdownSignal::new(),
            rate_limiter: None,
            health: Some(Arc::clone(&health)),
            ws_enabled: false,
            auth: crate::AuthConfig::default(),
            cors: crate::CorsConfig::default(),
            audit: Arc::new(crate::AuditLog::new(16)),
        });

        let response = dispatch(&get("/health"), &state, &peer()).await;
        assert_eq!(response.status_code(), 200);

        health.set_live(false);
        assert_eq!(
            dispatch(&get("/health"), &state, &peer())
                .await
                .status_code(),
            503
        );

        health.set_ready(false);
        assert_eq!(
            dispatch(&get("/ready"), &state, &peer())
                .await
                .status_code(),
            503
        );

        health.set_live(true);
        health.set_ready(true);
        assert_eq!(
            dispatch(&get("/ready"), &state, &peer())
                .await
                .status_code(),
            200
        );
    }

    #[test]
    fn ws_path_is_registered_as_known() {
        assert!(is_known_path("/ws"));
    }

    // --- request hardening -------------------------------------------------

    fn state_with_security(
        auth: crate::AuthConfig,
        cors: crate::CorsConfig,
        audit: Arc<crate::AuditLog>,
    ) -> Arc<AppState> {
        Arc::new(AppState {
            generator: Arc::new(Mock),
            metrics: Arc::new(Metrics::default()),
            next_id: AtomicU64::new(1),
            limits: ServerLimits::default(),
            shutdown: ShutdownSignal::new(),
            rate_limiter: None,
            health: None,
            ws_enabled: false,
            auth,
            cors,
            audit,
        })
    }

    #[test]
    fn normalize_path_accepts_ordinary_paths() {
        assert_eq!(normalize_path("/health").unwrap(), "/health");
        assert_eq!(normalize_path("/v1/models?limit=2").unwrap(), "/v1/models");
        assert_eq!(normalize_path("/v1/models#frag").unwrap(), "/v1/models");
    }

    #[test]
    fn normalize_path_rejects_traversal_and_encoded_traversal() {
        for target in [
            "/v1/../etc",
            "/../etc",
            "/v1/..",
            "/v1//models",
            "/v1\\models",
            "/v1/%2e%2e/etc",
            "/v1/..%2fetc",
            "/v1/%2e%2e%2fetc",
            "/v1/%2F%2Fmodels",
            "/v1/%5c..%5c",
            "http://localhost/v1/models",
        ] {
            assert!(normalize_path(target).is_err(), "should reject {target}");
        }
    }

    #[tokio::test]
    async fn missing_host_header_is_rejected_with_400() {
        let raw = "GET /health HTTP/1.1\r\nConnection: close\r\n\r\n";
        let mut reader = raw.as_bytes();
        let err = read_request(&mut reader, 1024, 1000).await.unwrap_err();
        match err {
            ReadFailure::Reject(status, message) => {
                assert_eq!(status, 400);
                assert!(message.contains("Host"));
            }
            other => panic!("expected 400 rejection, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn traversal_in_request_target_is_rejected_with_400() {
        let raw = "GET /v1/../etc HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        let mut reader = raw.as_bytes();
        let err = read_request(&mut reader, 1024, 1000).await.unwrap_err();
        match err {
            ReadFailure::Reject(status, message) => {
                assert_eq!(status, 400);
                assert!(message.contains("path"));
            }
            other => panic!("expected 400 rejection, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn auth_is_applied_before_routing_with_error_codes() {
        let state = state_with_security(
            crate::AuthConfig::new(vec!["secret".to_owned()]),
            crate::CorsConfig::default(),
            Arc::new(crate::AuditLog::new(8)),
        );

        let mut request = get("/health");
        let response = dispatch(&request, &state, &peer()).await;
        match response {
            Response::Json { status, value } => {
                assert_eq!(status, 401);
                assert_eq!(value["error"]["code"], "missing_api_key");
                assert_eq!(value["error"]["numeric"], 6001);
                assert_eq!(value["error"]["type"], "invalid_request_error");
            }
            _ => panic!("expected JSON error envelope"),
        }

        request
            .headers
            .push(("x-api-key".to_owned(), "wrong".to_owned()));
        let response = dispatch(&request, &state, &peer()).await;
        match response {
            Response::Json { status, value } => {
                assert_eq!(status, 403);
                assert_eq!(value["error"]["code"], "invalid_api_key");
            }
            _ => panic!("expected JSON error envelope"),
        }

        request.headers[0].1 = "secret".to_owned();
        assert_eq!(dispatch(&request, &state, &peer()).await.status_code(), 200);
    }

    #[tokio::test]
    async fn options_preflight_short_circuits_routing() {
        let state = test_state(ServerLimits::default(), None);
        let mut request = get("/v1/models");
        request.method = "OPTIONS".to_owned();
        assert_eq!(dispatch(&request, &state, &peer()).await.status_code(), 204);
    }

    #[tokio::test]
    async fn security_and_cors_headers_are_sent_with_audit_event() {
        let audit = Arc::new(crate::AuditLog::new(8));
        let cors = crate::CorsConfig {
            allowed_origins: vec!["https://good.example".to_owned()],
            ..crate::CorsConfig::default()
        };
        let handle = crate::spawn_server_hardened(
            Arc::new(Mock),
            "127.0.0.1:0",
            ServerLimits::default(),
            crate::ServerSecurity::new(None, Some(cors), Some(Arc::clone(&audit))),
        )
        .await
        .unwrap();

        let mut stream = TcpStream::connect(handle.addr).await.unwrap();
        stream
            .write_all(
                b"GET /health HTTP/1.1\r\nHost: localhost\r\nOrigin: https://good.example\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.unwrap();
        let text = String::from_utf8_lossy(&buf);

        assert!(text.contains("200 OK"), "{text}");
        assert!(
            text.contains("access-control-allow-origin: https://good.example"),
            "{text}"
        );
        assert!(text.contains("x-content-type-options: nosniff"), "{text}");
        assert!(text.contains("x-frame-options: DENY"), "{text}");
        assert!(text.contains("referrer-policy: no-referrer"), "{text}");
        assert!(text.contains("cache-control: no-store"), "{text}");

        let events = audit.recent(10);
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].status, 200);
        assert_eq!(events[0].method, "GET");
        assert_eq!(events[0].path, "/health");
        assert_eq!(events[0].client_ip, "127.0.0.1");
        handle.shutdown.trigger();
    }

    #[tokio::test]
    async fn unlisted_origin_is_not_reflected() {
        let handle = crate::spawn_server_hardened(
            Arc::new(Mock),
            "127.0.0.1:0",
            ServerLimits::default(),
            crate::ServerSecurity::default(),
        )
        .await
        .unwrap();
        let mut stream = TcpStream::connect(handle.addr).await.unwrap();
        stream
            .write_all(
                b"GET /ready HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.unwrap();
        let text = String::from_utf8_lossy(&buf).to_ascii_lowercase();
        assert!(!text.contains("access-control-allow-origin"), "{text}");
        assert!(text.contains("vary: origin"), "{text}");
        handle.shutdown.trigger();
    }

    #[tokio::test]
    async fn audit_records_token_usage_for_completions() {
        let audit = Arc::new(crate::AuditLog::new(8));
        let handle = crate::spawn_server_hardened(
            Arc::new(Mock),
            "127.0.0.1:0",
            ServerLimits::default(),
            crate::ServerSecurity::new(None, None, Some(Arc::clone(&audit))),
        )
        .await
        .unwrap();
        let body = r#"{"prompt":"hello world"}"#;
        let request = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let mut stream = TcpStream::connect(handle.addr).await.unwrap();
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.unwrap();
        let text = String::from_utf8_lossy(&buf);
        assert!(text.contains("200 OK"), "{text}");
        assert_eq!(audit.recent(10).len(), 1);
        let event = &audit.recent(1)[0];
        assert_eq!(event.status, 200);
        assert_eq!(event.path, "/v1/completions");
        assert_eq!(event.tokens_in, 2);
        assert_eq!(event.tokens_out, 1);
        handle.shutdown.trigger();
    }
}
