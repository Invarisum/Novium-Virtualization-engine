//! HTTP serving layer for the Novium LLM engine.
//!
//! A tiny, dependency-free HTTP/1.1 server built directly on `tokio::net::TcpListener`.
//! It exposes `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`,
//! `/v1/messages`, `/v1/embeddings`, `/v1/rerank` and `/metrics`. Generation is
//! delegated to a user supplied
//! [`TextGenerator`],
//! which hands back a channel of [`StreamEvent`]s; the same channel drives both
//! buffered responses and chunked SSE streaming.

pub mod audit;
pub mod auth;
pub mod chat;
pub mod cors;
pub mod health;
pub mod http;
pub mod limits;
pub mod proto;
pub mod ratelimit;
pub mod reasoning;
pub mod shutdown;
pub mod tools;
pub mod ws;

use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use novium_errors::catalog::{self, ErrorCode};
use novium_errors::http::type_for_status;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::net::TcpListener;
use tokio::sync::mpsc::UnboundedReceiver;

pub use audit::{AuditEvent, AuditLog};
pub use auth::{authorize, AuthConfig, AuthFailure};
pub use chat::{build_prompt, build_prompt_with_tools};
pub use cors::{cors_headers, CorsConfig};
pub use health::{HealthSnapshot, HealthState};
pub use limits::{validate_request, ServerLimits};
pub use ratelimit::{RateLimiter, TokenBucket};
pub use reasoning::{strip_tags, ReasoningParser};
pub use shutdown::{install_signal_handlers, ConnectionGuard, ShutdownSignal};
pub use tools::{extract_tool_calls, tool_prompt, ToolCall};
pub use ws::{accept_handshake, recv_text, send_text};

/// Process-wide counter used to tag requests and error envelopes. Kept
/// independent from `AppState::next_id`, which numbers completion ids.
static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_request_id() -> String {
    format!("req-{}", REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed))
}

// ---------------------------------------------------------------------------
// Generation interface
// ---------------------------------------------------------------------------

/// Sampling / generation parameters, covering the usual generation controls plus a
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
    /// Constrained-decoding request, translated from OpenAI `response_format`
    /// (or the `{"type":"regex","pattern":...}` extension).
    pub guided: Option<GuidedSpec>,
    // --- Extended samplers (KoboldCpp / Aphrodite-style) ---
    pub dry_multiplier: Option<f32>,
    pub xtc_probability: Option<f32>,
    pub xtc_threshold: Option<f32>,
    pub mirostat: Option<u8>,
    pub mirostat_tau: Option<f32>,
    pub mirostat_eta: Option<f32>,
    pub top_a: Option<f32>,
    pub dynatemp_min: Option<f32>,
    pub dynatemp_max: Option<f32>,
    pub dynatemp_exponent: Option<f32>,
}

/// Transport-level description of a constrained-decoding requirement. Kept in
/// the stateless serve crate; the LLM crate translates it to a GuidedState.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub enum GuidedSpec {
    /// JSON Schema document (serialized object).
    Json(String),
    /// Regular expression pattern.
    Regex(String),
    /// EBNF grammar.
    Ebnf(String),
}

/// Parse an OpenAI-style `response_format` value into a GuidedSpec.
pub fn guided_from_response_format(value: &Value) -> Option<GuidedSpec> {
    let ty = value.get("type")?.as_str()?;
    match ty {
        "json_object" => Some(GuidedSpec::Json(r#"{"type":"object"}"#.to_string())),
        "json_schema" => value
            .get("json_schema")
            .and_then(|s| s.get("schema"))
            .map(|s| GuidedSpec::Json(s.to_string())),
        "regex" => value
            .get("pattern")
            .and_then(|p| p.as_str())
            .map(|p| GuidedSpec::Regex(p.to_string())),
        "ebnf" => value
            .get("grammar")
            .and_then(|p| p.as_str())
            .map(|p| GuidedSpec::Ebnf(p.to_string())),
        _ => None,
    }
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
/// Runtime engine controls, shared by the HTTP `/v1/engine/control` route and
/// the CLI `nve control` command. `None` fields are left unchanged.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct EngineControl {
    pub temperature: Option<f32>,
    pub kv_quantized: Option<bool>,
    pub fused_qkv: Option<bool>,
    pub fusion_enabled: Option<bool>,
    pub gpu_attention: Option<bool>,
    pub tensor_parallel: Option<usize>,
    pub cpu_priority: Option<i32>,
    pub max_tokens: Option<usize>,
    pub attention_window: Option<usize>,
    /// Attention-guided KV compaction budget (0 disables compaction).
    pub compact_budget_tokens: Option<usize>,
    pub compact_keep_first: Option<usize>,
    pub compact_keep_recent: Option<usize>,
    pub compact_trigger_ratio: Option<f32>,
    pub compact_score_decay: Option<f32>,
    pub speculative: Option<SpeculativeControl>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct SpeculativeControl {
    pub enabled: Option<bool>,
    pub use_ngram: Option<bool>,
    pub ngram_size: Option<usize>,
    pub gamma: Option<usize>,
    pub max_tokens: Option<usize>,
}

pub trait TextGenerator: Send + Sync + 'static {
    fn model_name(&self) -> &str;
    fn generate_stream(
        &self,
        prompt: String,
        params: GenParams,
    ) -> anyhow::Result<UnboundedReceiver<StreamEvent>>;

    /// Readiness probe used by `GET /ready`. Defaults to `true` so existing
    /// generators keep working unchanged.
    fn is_ready(&self) -> bool {
        true
    }

    /// Compute embeddings for a batch of texts.
    ///
    /// The default implementation returns an error so existing generators keep
    /// compiling unchanged; implementors that support embeddings can override it.
    fn embed(&self, _texts: Vec<String>) -> anyhow::Result<Vec<Vec<f32>>> {
        Err(anyhow::anyhow!("embeddings not supported"))
    }

    /// Apply runtime controls. Default: unsupported (generators that wrap an
    /// `InferenceEngine` override this).
    fn apply_control(&self, _control: EngineControl) -> anyhow::Result<()> {
        Err(anyhow::anyhow!("engine control not supported"))
    }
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

/// Number of buckets in the latency / time-to-first-token histograms.
const NUM_BUCKETS: usize = 9;

/// Upper bounds, in milliseconds, of the latency histogram buckets.
pub const LATENCY_BUCKETS_MS: [u64; NUM_BUCKETS] = [1, 5, 10, 25, 50, 100, 250, 500, 1000];

#[derive(Debug, Default)]
pub struct Metrics {
    pub requests: AtomicU64,
    pub tokens: AtomicU64,
    pub errors: AtomicU64,
    pub inflight: AtomicUsize,

    /// Cumulative buckets for end-to-end request latency (milliseconds).
    pub request_latency_buckets: [AtomicU64; NUM_BUCKETS],
    pub request_latency_sum: AtomicU64,
    pub request_latency_count: AtomicU64,

    /// Cumulative buckets for time-to-first-token (milliseconds).
    pub ttft_buckets: [AtomicU64; NUM_BUCKETS],
    pub ttft_sum: AtomicU64,
    pub ttft_count: AtomicU64,
}

impl Metrics {
    fn record(buckets: &[AtomicU64; NUM_BUCKETS], sum: &AtomicU64, count: &AtomicU64, ms: u64) {
        // Prometheus histogram buckets are cumulative: an observation bumps
        // every bucket whose upper bound is >= the observed value.
        for (bucket, &upper) in buckets.iter().zip(LATENCY_BUCKETS_MS.iter()) {
            if ms <= upper {
                bucket.fetch_add(1, Ordering::Relaxed);
            }
        }
        sum.fetch_add(ms, Ordering::Relaxed);
        count.fetch_add(1, Ordering::Relaxed);
    }

    /// Record an end-to-end request latency in milliseconds.
    pub fn observe_latency(&self, ms: u64) {
        Self::record(
            &self.request_latency_buckets,
            &self.request_latency_sum,
            &self.request_latency_count,
            ms,
        );
    }

    /// Record a time-to-first-token measurement in milliseconds.
    pub fn observe_ttft(&self, ms: u64) {
        Self::record(&self.ttft_buckets, &self.ttft_sum, &self.ttft_count, ms);
    }

    fn render_histogram(
        out: &mut String,
        name: &str,
        help: &str,
        buckets: &[AtomicU64; NUM_BUCKETS],
        sum: &AtomicU64,
        count: &AtomicU64,
    ) {
        out.push_str(&format!("# HELP {} {}\n", name, help));
        out.push_str(&format!("# TYPE {} histogram\n", name));
        for (bucket, &upper) in buckets.iter().zip(LATENCY_BUCKETS_MS.iter()) {
            out.push_str(&format!(
                "{}_bucket{{le=\"{}\"}} {}\n",
                name,
                upper,
                bucket.load(Ordering::Relaxed)
            ));
        }
        out.push_str(&format!(
            "{}_bucket{{le=\"+Inf\"}} {}\n",
            name,
            count.load(Ordering::Relaxed)
        ));
        out.push_str(&format!("{}_sum {}\n", name, sum.load(Ordering::Relaxed)));
        out.push_str(&format!(
            "{}_count {}\n",
            name,
            count.load(Ordering::Relaxed)
        ));
    }

    /// Render metrics as plain text (Prometheus text exposition format).
    pub fn render(&self) -> String {
        let mut out = format!(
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
        );
        Self::render_histogram(
            &mut out,
            "novium_request_latency_ms",
            "End-to-end request latency in milliseconds.",
            &self.request_latency_buckets,
            &self.request_latency_sum,
            &self.request_latency_count,
        );
        Self::render_histogram(
            &mut out,
            "novium_time_to_first_token_ms",
            "Time to first generated token in milliseconds.",
            &self.ttft_buckets,
            &self.ttft_sum,
            &self.ttft_count,
        );
        out
    }
}

// ---------------------------------------------------------------------------
// Shared application state
// ---------------------------------------------------------------------------

/// Optional request-hardening components used by the hardened constructors.
///
/// Each field is optional so callers can enable authentication, CORS and
/// auditing independently. [`ServerSecurity::from_env`] derives the policy
/// from `NVE_API_KEYS` and `NVE_CORS_ORIGINS`, while [`Default`] leaves every
/// component disabled (preserving the behaviour of the original serving APIs).
#[derive(Clone)]
pub struct ServerSecurity {
    pub auth: Option<AuthConfig>,
    pub cors: Option<CorsConfig>,
    pub audit: Option<Arc<AuditLog>>,
}

impl ServerSecurity {
    /// Build a security policy from the environment.
    pub fn from_env() -> Self {
        Self {
            auth: Some(AuthConfig::from_env()),
            cors: Some(CorsConfig::from_env()),
            audit: Some(Arc::new(AuditLog::new(DEFAULT_AUDIT_CAPACITY))),
        }
    }

    /// Convenience constructor enabling all three components explicitly.
    pub fn new(
        auth: Option<AuthConfig>,
        cors: Option<CorsConfig>,
        audit: Option<Arc<AuditLog>>,
    ) -> Self {
        Self { auth, cors, audit }
    }
}

impl Default for ServerSecurity {
    fn default() -> Self {
        Self {
            auth: None,
            cors: None,
            audit: None,
        }
    }
}

impl std::fmt::Debug for ServerSecurity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServerSecurity")
            .field("auth", &self.auth.as_ref().map(|c| c.enabled))
            .field("cors", &self.cors)
            .field("audit", &self.audit.as_ref().map(|_| "enabled"))
            .finish()
    }
}

/// Default number of audit events kept in memory by [`ServerSecurity::from_env`].
pub const DEFAULT_AUDIT_CAPACITY: usize = 1_000;

pub(crate) struct AppState {
    pub(crate) generator: Arc<dyn TextGenerator>,
    pub(crate) metrics: Arc<Metrics>,
    pub(crate) next_id: AtomicU64,
    pub(crate) limits: ServerLimits,
    pub(crate) shutdown: ShutdownSignal,
    /// `None` disables rate limiting entirely (the default).
    pub(crate) rate_limiter: Option<Arc<RateLimiter>>,
    /// When present, `/health` and `/ready` report this state; otherwise the
    /// built-in probes are used so existing callers are unaffected.
    pub(crate) health: Option<Arc<crate::health::HealthState>>,
    /// Whether the `GET /ws` WebSocket upgrade endpoint is enabled.
    pub(crate) ws_enabled: bool,
    /// API-key policy. Disabled by default for backwards compatibility.
    pub(crate) auth: AuthConfig,
    /// CORS policy. Restrictive by default (no origins allowed).
    pub(crate) cors: CorsConfig,
    /// Shared audit log. Always present so every request can be recorded;
    /// callers that do not supply one get a bounded in-memory log.
    pub(crate) audit: Arc<AuditLog>,
}

fn build_state(
    generator: Arc<dyn TextGenerator>,
    limits: ServerLimits,
    shutdown: ShutdownSignal,
    rate_limiter: Option<Arc<RateLimiter>>,
) -> Arc<AppState> {
    build_state_with_backends(generator, limits, shutdown, rate_limiter, None, false)
}

fn build_state_with_backends(
    generator: Arc<dyn TextGenerator>,
    limits: ServerLimits,
    shutdown: ShutdownSignal,
    rate_limiter: Option<Arc<RateLimiter>>,
    health: Option<Arc<crate::health::HealthState>>,
    ws_enabled: bool,
) -> Arc<AppState> {
    build_state_hardened(
        generator,
        limits,
        shutdown,
        rate_limiter,
        health,
        ws_enabled,
        ServerSecurity::default(),
    )
}

fn build_state_hardened(
    generator: Arc<dyn TextGenerator>,
    limits: ServerLimits,
    shutdown: ShutdownSignal,
    rate_limiter: Option<Arc<RateLimiter>>,
    health: Option<Arc<crate::health::HealthState>>,
    ws_enabled: bool,
    security: ServerSecurity,
) -> Arc<AppState> {
    Arc::new(AppState {
        generator,
        metrics: Arc::new(Metrics::default()),
        next_id: AtomicU64::new(1),
        limits,
        shutdown,
        rate_limiter,
        health,
        ws_enabled,
        auth: security.auth.unwrap_or_default(),
        cors: security.cors.unwrap_or_default(),
        audit: security
            .audit
            .unwrap_or_else(|| Arc::new(AuditLog::new(DEFAULT_AUDIT_CAPACITY))),
    })
}

/// Periodically evict idle rate-limit buckets while the server is running.
fn spawn_limiter_cleanup(state: &Arc<AppState>, shutdown: &ShutdownSignal) {
    if let Some(limiter) = &state.rate_limiter {
        let limiter = Arc::clone(limiter);
        let mut shutdown = shutdown.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = shutdown.changed() => break,
                    _ = tokio::time::sleep(Duration::from_secs(60)) => limiter.cleanup(),
                }
            }
        });
    }
}

/// Bind `addr` and serve requests until the supplied shutdown signal fires.
///
/// A connection that cannot be admitted (because `max_connections` is reached)
/// is answered with `503` and closed without being spawned.
async fn serve_loop(
    listener: TcpListener,
    state: Arc<AppState>,
    mut shutdown: ShutdownSignal,
    binary_enabled: bool,
) -> anyhow::Result<()> {
    loop {
        tokio::select! {
            _ = shutdown.changed() => {
                if shutdown.is_shutdown() {
                    tracing::info!("shutdown signal received, stopping accept loop");
                    break;
                }
            }
            accepted = listener.accept() => {
                let (socket, peer) = accepted?;
                let state = Arc::clone(&state);
                tokio::spawn(async move {
                    // When the binary backend is enabled, sniff the first four
                    // bytes so NVP1 clients can share the HTTP port. `peek`
                    // does not consume the bytes, so HTTP handling is unchanged.
                    if binary_enabled {
                        let mut magic = [0u8; 4];
                        if let Ok(n) = socket.peek(&mut magic).await {
                            if n == magic.len() && &magic == crate::proto::MAGIC {
                                if let Err(err) = crate::proto::serve_connection(
                                    socket,
                                    Arc::clone(&state.generator),
                                )
                                .await
                                {
                                    tracing::warn!("binary connection from {peer} failed: {err:#}");
                                }
                                return;
                            }
                        }
                    }
                    let guard = match crate::shutdown::try_admit(
                        &state.metrics.inflight,
                        state.limits.max_connections,
                    ) {
                        Some(guard) => guard,
                        None => {
                            tracing::warn!("connection limit reached, rejecting {}", peer);
                            http::reject_busy(socket, &state).await;
                            return;
                        }
                    };
                    if let Err(err) = http::handle_connection(socket, &state, peer).await {
                        tracing::warn!("connection from {} failed: {:#}", peer, err);
                    }
                    drop(guard);
                });
            }
        }
    }
    Ok(())
}

/// Bind `addr` and serve with explicit limits and shutdown control.
pub async fn run_server_with_limits(
    generator: Arc<dyn TextGenerator>,
    addr: &str,
    limits: ServerLimits,
    shutdown: ShutdownSignal,
) -> anyhow::Result<()> {
    run_server_with_policy(generator, addr, limits, shutdown, None).await
}

/// Like [`run_server_with_limits`], but with an optional rate limiter.
///
/// Pass `Some(Arc::new(RateLimiter::new(...)))` to enable per-client-IP limiting;
/// `None` (used by [`run_server`]) leaves it disabled.
pub async fn run_server_with_policy(
    generator: Arc<dyn TextGenerator>,
    addr: &str,
    limits: ServerLimits,
    shutdown: ShutdownSignal,
    rate_limiter: Option<Arc<RateLimiter>>,
) -> anyhow::Result<()> {
    limits.validate()?;
    let listener = TcpListener::bind(addr).await?;
    let bound_addr = listener.local_addr()?;
    let state = build_state(generator, limits, shutdown.clone(), rate_limiter);
    spawn_limiter_cleanup(&state, &shutdown);

    tracing::info!("novium-virt-serve listening on http://{}", bound_addr);
    serve_loop(listener, state, shutdown, false).await
}

/// Bind `addr` and serve requests until the process is stopped. Each accepted
/// connection is spawned onto the Tokio runtime so requests run concurrently.
pub async fn run_server(generator: Arc<dyn TextGenerator>, addr: &str) -> anyhow::Result<()> {
    run_server_with_limits(
        generator,
        addr,
        ServerLimits::default(),
        ShutdownSignal::new(),
    )
    .await
}

/// A running server, returned by [`spawn_server`].
pub struct ServerHandle {
    /// The actual locally bound address (useful when port `0` was requested).
    pub addr: SocketAddr,
    /// Trigger this to stop the server's accept loop gracefully.
    pub shutdown: ShutdownSignal,
}

/// Bind a server and run its accept loop on the current Tokio runtime.
///
/// Returns the bound address and a shutdown handle, which makes this suitable
/// for tests and for embedding the HTTP layer in a larger application.
pub async fn spawn_server(
    generator: Arc<dyn TextGenerator>,
    addr: &str,
    limits: ServerLimits,
) -> anyhow::Result<ServerHandle> {
    spawn_server_with_policy(generator, addr, limits, None).await
}

/// Like [`spawn_server`], but with an optional rate limiter.
pub async fn spawn_server_with_policy(
    generator: Arc<dyn TextGenerator>,
    addr: &str,
    limits: ServerLimits,
    rate_limiter: Option<Arc<RateLimiter>>,
) -> anyhow::Result<ServerHandle> {
    limits.validate()?;
    let listener = TcpListener::bind(addr).await?;
    let bound_addr = listener.local_addr()?;
    let shutdown = ShutdownSignal::new();
    let state = build_state(generator, limits, shutdown.clone(), rate_limiter);
    spawn_limiter_cleanup(&state, &shutdown);

    let loop_shutdown = shutdown.clone();
    tokio::spawn(async move {
        if let Err(err) = serve_loop(listener, state, loop_shutdown, false).await {
            tracing::error!("server accept loop failed: {:#}", err);
        }
    });

    Ok(ServerHandle {
        addr: bound_addr,
        shutdown,
    })
}

// ---------------------------------------------------------------------------
// Hardened serving APIs
// ---------------------------------------------------------------------------

/// Bind `addr` and serve with API-key authentication, CORS and auditing.
///
/// Each hardening component is optional via [`ServerSecurity`]; omitted
/// components fall back to the same defaults used by [`run_server`] (disabled
/// auth, restrictive CORS, bounded audit log).
pub async fn run_server_hardened(
    generator: Arc<dyn TextGenerator>,
    addr: &str,
    limits: ServerLimits,
    shutdown: ShutdownSignal,
    security: ServerSecurity,
) -> anyhow::Result<()> {
    limits.validate()?;
    let listener = TcpListener::bind(addr).await?;
    let bound_addr = listener.local_addr()?;
    let state = build_state_hardened(
        generator,
        limits,
        shutdown.clone(),
        None,
        None,
        false,
        security,
    );
    spawn_limiter_cleanup(&state, &shutdown);

    tracing::info!(
        "novium-virt-serve hardened server listening on http://{}",
        bound_addr
    );
    serve_loop(listener, state, shutdown, false).await
}

/// Spawn a hardened server on the current Tokio runtime.
///
/// Returns the bound address and a shutdown handle, mirroring [`spawn_server`].
/// Auditing can be observed through the `audit` field of the supplied
/// [`ServerSecurity`] after requests have been served.
pub async fn spawn_server_hardened(
    generator: Arc<dyn TextGenerator>,
    addr: &str,
    limits: ServerLimits,
    security: ServerSecurity,
) -> anyhow::Result<ServerHandle> {
    limits.validate()?;
    let listener = TcpListener::bind(addr).await?;
    let bound_addr = listener.local_addr()?;
    let shutdown = ShutdownSignal::new();
    let state = build_state_hardened(
        generator,
        limits,
        shutdown.clone(),
        None,
        None,
        false,
        security,
    );
    spawn_limiter_cleanup(&state, &shutdown);

    let loop_shutdown = shutdown.clone();
    tokio::spawn(async move {
        if let Err(err) = serve_loop(listener, state, loop_shutdown, false).await {
            tracing::error!("hardened server accept loop failed: {:#}", err);
        }
    });

    Ok(ServerHandle {
        addr: bound_addr,
        shutdown,
    })
}

// ---------------------------------------------------------------------------
// Additional serving backends (WebSocket / binary)
// ---------------------------------------------------------------------------

/// Bind `addr` and serve HTTP, optionally with the WebSocket upgrade endpoint
/// and the NVP1 binary backend enabled on the same port.
///
/// Binary clients are detected by the `NVP1` magic at the start of a
/// connection; all other connections are handled as ordinary HTTP/1.1.
pub async fn run_server_with_backends(
    generator: Arc<dyn TextGenerator>,
    addr: &str,
    limits: ServerLimits,
    shutdown: ShutdownSignal,
    enable_ws: bool,
    enable_binary: bool,
) -> anyhow::Result<()> {
    let health = Arc::new(HealthState::new());
    run_server_with_health(
        generator,
        addr,
        limits,
        shutdown,
        health,
        enable_ws,
        enable_binary,
    )
    .await
}

/// Like [`run_server_with_backends`], but with a caller-supplied health state
/// that the embedding application can update at runtime.
pub async fn run_server_with_health(
    generator: Arc<dyn TextGenerator>,
    addr: &str,
    limits: ServerLimits,
    shutdown: ShutdownSignal,
    health: Arc<HealthState>,
    enable_ws: bool,
    enable_binary: bool,
) -> anyhow::Result<()> {
    limits.validate()?;
    let listener = TcpListener::bind(addr).await?;
    let bound_addr = listener.local_addr()?;
    let state = build_state_with_backends(
        generator,
        limits,
        shutdown.clone(),
        None,
        Some(health),
        enable_ws,
    );
    spawn_limiter_cleanup(&state, &shutdown);

    tracing::info!(
        "novium-virt-serve listening on http://{} (ws={}, binary={})",
        bound_addr,
        enable_ws,
        enable_binary
    );
    serve_loop(listener, state, shutdown, enable_binary).await
}

/// Spawn a backend-enabled HTTP server on the current Tokio runtime.
///
/// Returns the bound address and a shutdown handle, mirroring [`spawn_server`].
pub async fn spawn_server_with_backends(
    generator: Arc<dyn TextGenerator>,
    addr: &str,
    limits: ServerLimits,
    enable_ws: bool,
    enable_binary: bool,
) -> anyhow::Result<ServerHandle> {
    limits.validate()?;
    let listener = TcpListener::bind(addr).await?;
    let bound_addr = listener.local_addr()?;
    let shutdown = ShutdownSignal::new();
    let state = build_state_with_backends(
        generator,
        limits,
        shutdown.clone(),
        None,
        Some(Arc::new(HealthState::new())),
        enable_ws,
    );
    spawn_limiter_cleanup(&state, &shutdown);

    let loop_shutdown = shutdown.clone();
    tokio::spawn(async move {
        if let Err(err) = serve_loop(listener, state, loop_shutdown, enable_binary).await {
            tracing::error!("backend server accept loop failed: {:#}", err);
        }
    });

    Ok(ServerHandle {
        addr: bound_addr,
        shutdown,
    })
}

/// Spawn an HTTP server with the `GET /ws` WebSocket upgrade endpoint enabled.
pub async fn spawn_ws_server(
    generator: Arc<dyn TextGenerator>,
    addr: &str,
    limits: ServerLimits,
) -> anyhow::Result<ServerHandle> {
    spawn_server_with_backends(generator, addr, limits, true, false).await
}

/// Handle for a standalone NVP1 binary server started by [`spawn_binary_server`].
pub struct BinaryServerHandle {
    /// The actual locally bound address (useful when port `0` was requested).
    pub addr: SocketAddr,
    /// Trigger this to stop the server's accept loop gracefully.
    pub shutdown: ShutdownSignal,
}

/// Bind a dedicated listener for the NVP1 binary protocol and run its accept
/// loop on the current Tokio runtime.
pub async fn spawn_binary_server(
    generator: Arc<dyn TextGenerator>,
    addr: &str,
) -> anyhow::Result<BinaryServerHandle> {
    let listener = TcpListener::bind(addr).await?;
    let bound_addr = listener.local_addr()?;
    let shutdown = ShutdownSignal::new();
    let loop_shutdown = shutdown.clone();
    tokio::spawn(async move {
        if let Err(err) = crate::proto::serve_listener(listener, generator, loop_shutdown).await {
            tracing::error!("binary server accept loop failed: {:#}", err);
        }
    });
    Ok(BinaryServerHandle {
        addr: bound_addr,
        shutdown,
    })
}

// ---------------------------------------------------------------------------
// Request / response models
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
    /// Tool/function definitions. Kept as raw JSON so no new deps are
    /// required; forwarded to prompt construction by the HTTP layer.
    pub tools: Option<serde_json::Value>,
    pub tool_choice: Option<serde_json::Value>,
    pub response_format: Option<serde_json::Value>,
}

/// One message in an Anthropic-style `/v1/messages` request. `content` accepts
/// either a plain string or an array of `{"type":"text","text":...}` blocks.
#[derive(Debug, Clone, Deserialize)]
pub struct MessagesMessage {
    pub role: String,
    pub content: Value,
}

impl MessagesMessage {
    /// Flatten the message content into plain text.
    pub fn text(&self) -> String {
        match &self.content {
            Value::String(text) => text.clone(),
            Value::Array(blocks) => blocks
                .iter()
                .filter_map(|block| {
                    block
                        .as_str()
                        .map(str::to_owned)
                        .or_else(|| block.get("text").and_then(Value::as_str).map(str::to_owned))
                })
                .collect::<Vec<_>>()
                .join("\n"),
            other => other.to_string(),
        }
    }
}

/// Anthropic-style `POST /v1/messages` request.
///
/// `system` accepts a plain string, a list of strings, or a list of
/// `{"type":"text","text":...}` blocks.
#[derive(Debug, Clone, Deserialize)]
pub struct MessagesRequest {
    pub model: Option<String>,
    pub max_tokens: Option<usize>,
    pub messages: Vec<MessagesMessage>,
    pub system: Option<Value>,
    pub tools: Option<Value>,
    pub stream: Option<bool>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub stop: Option<OneOrMany<String>>,
    /// Anthropic-style output-format hint; parsed like OpenAI response_format.
    pub output_format: Option<Value>,
}

impl MessagesRequest {
    /// Flatten the `system` field into a single text block.
    pub fn system_text(&self) -> String {
        match &self.system {
            None => String::new(),
            Some(Value::String(text)) => text.clone(),
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(|item| {
                    item.as_str()
                        .map(str::to_owned)
                        .or_else(|| item.get("text").and_then(Value::as_str).map(str::to_owned))
                })
                .collect::<Vec<_>>()
                .join("\n"),
            Some(other) => other.to_string(),
        }
    }

    pub fn into_gen_params(self) -> GenParams {
        params_from(
            self.temperature,
            self.top_k,
            self.top_p,
            self.max_tokens,
            self.stream,
            self.stop,
            None,
            None,
            None,
            None,
            self.output_format.as_ref(),
        )
    }
}

/// Cohere-style `POST /v1/rerank` request.
#[derive(Debug, Clone, Deserialize)]
pub struct RerankRequest {
    pub model: Option<String>,
    pub query: String,
    pub documents: Vec<String>,
    pub top_n: Option<usize>,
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
    response_format: Option<&Value>,
) -> GenParams {
    GenParams {
        temperature,
        top_k,
        top_p,
        min_p: None,
        max_tokens,
        // Frequency/presence penalties are approximated by the
        // generator's repetition penalty when no native field is supplied.
        repetition_penalty: frequency_penalty.or(presence_penalty).map(|p| 1.0 + p),
        seed,
        stop: stop.map(OneOrMany::into_vec),
        stream,
        logprobs,
        guided: response_format.and_then(guided_from_response_format),
        // Extended samplers are wired via GenParams directly (HTTP request
        // structs currently expose the standard OpenAI knobs).
        dry_multiplier: None,
        xtc_probability: None,
        xtc_threshold: None,
        mirostat: None,
        mirostat_tau: None,
        mirostat_eta: None,
        top_a: None,
        dynatemp_min: None,
        dynatemp_max: None,
        dynatemp_exponent: None,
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
            None,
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
            self.response_format.as_ref(),
        )
    }
}

#[derive(Debug, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub owned_by: String,
    /// OpenAI-compatible empty permission list (all models are unrestricted).
    pub permission: Vec<Value>,
}

#[derive(Debug, Serialize)]
pub struct ModelList {
    pub object: &'static str,
    pub data: Vec<ModelInfo>,
    /// Provenance of the running binary (version, git metadata, target, ...).
    pub build: Value,
}

#[derive(Debug, Serialize)]
pub struct ChatMessageResponse {
    pub role: String,
    pub content: String,
    /// Recovered tool calls, present when the completion emitted any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// Chain-of-thought extracted from a `<think>...</think>` block, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Choice {
    pub index: usize,
    pub text: String,
    pub finish_reason: Option<String>,
    pub logprobs: Option<serde_json::Value>,
    /// Chat responses use `message` instead of `text`; included here when the
    /// request was a chat completion so the payload has the standard chat shape.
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

// ---------------------------------------------------------------------------
// Anthropic-style messages
// ---------------------------------------------------------------------------

/// A single text content block in a `/v1/messages` response.
#[derive(Debug, Clone, Serialize)]
pub struct MessagesContent {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct MessagesUsage {
    pub input_tokens: usize,
    pub output_tokens: usize,
}

#[derive(Debug, Serialize)]
pub struct MessagesResponse {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub role: &'static str,
    pub content: Vec<MessagesContent>,
    pub model: String,
    pub stop_reason: &'static str,
    pub usage: MessagesUsage,
}

// ---------------------------------------------------------------------------
// Rerank
// ---------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct RerankResult {
    pub index: usize,
    pub relevance_score: f32,
}

#[derive(Debug, Serialize)]
pub struct RerankResponse {
    pub object: &'static str,
    pub model: String,
    pub results: Vec<RerankResult>,
}

// ---------------------------------------------------------------------------
// Embeddings
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingRequest {
    pub model: String,
    /// A single string or an array of strings to embed.
    pub input: serde_json::Value,
    pub encoding_format: Option<String>,
    pub dimensions: Option<usize>,
}

impl EmbeddingRequest {
    /// Normalize `input` (a string or an array of strings) into a string list.
    pub fn input_texts(&self) -> anyhow::Result<Vec<String>> {
        match &self.input {
            serde_json::Value::String(s) => Ok(vec![s.clone()]),
            serde_json::Value::Array(items) => items
                .iter()
                .map(|value| {
                    value.as_str().map(str::to_owned).ok_or_else(|| {
                        anyhow::anyhow!("embedding input array must contain only strings")
                    })
                })
                .collect(),
            _ => Err(anyhow::anyhow!(
                "embedding input must be a string or an array of strings"
            )),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct EmbeddingData {
    pub object: &'static str,
    pub index: usize,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingUsage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingResponse {
    pub object: &'static str,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

// ---------------------------------------------------------------------------
// Error envelope
// ---------------------------------------------------------------------------

/// HTTP error object used for every non-2xx response.
///
/// Besides the conventional `message`, `type` and `request_id`, each error
/// carries a machine-readable [`ErrorCode`] (both symbolic and numeric), an
/// actionable remediation hint and a retryability flag from the shared
/// `novium-errors` catalog.
#[derive(Debug, Clone, Serialize)]
pub struct ApiError {
    pub message: String,
    #[serde(rename = "type")]
    pub r#type: String,
    /// Symbolic code, e.g. `"E_SERVING_RATE_LIMIT"`.
    pub code: Option<String>,
    /// Numeric code from the catalog, e.g. `5002`.
    pub numeric: u16,
    /// Actionable hint describing how the caller can recover.
    pub remediation: &'static str,
    /// Whether retrying the request may succeed.
    pub retryable: bool,
    /// Correlates the error with the `X-Request-Id` response header.
    pub request_id: String,
}

impl ApiError {
    pub fn new(
        message: impl Into<String>,
        error_type: impl Into<String>,
        code: Option<String>,
    ) -> Self {
        Self {
            message: message.into(),
            r#type: error_type.into(),
            code,
            numeric: 0,
            remediation: "See the API documentation for details.",
            retryable: false,
            request_id: next_request_id(),
        }
    }

    /// Build an error directly from a catalog code, deriving the `type`,
    /// remediation hint and retryability from its metadata.
    pub fn for_code(code: ErrorCode, message: impl Into<String>) -> Self {
        let info = catalog::describe(code);
        Self {
            message: message.into(),
            r#type: type_for_status(info.http_status).to_owned(),
            code: Some(catalog::code_name(info.code).to_owned()),
            numeric: info.code.0,
            remediation: info.remediation,
            retryable: info.retryable,
            request_id: next_request_id(),
        }
    }

    /// Build an error with the conventional `type` and catalog code for an
    /// HTTP status (see [`catalog::code_for_status`] for the mapping).
    pub fn for_status(status: u16, message: impl Into<String>) -> Self {
        Self::for_code(catalog::code_for_status(status), message)
    }

    /// Override the machine-readable code of this error, refreshing every
    /// field derived from the catalog (`code`, `numeric`, `remediation`,
    /// `retryable` and `type`).
    pub fn with_code(mut self, code: ErrorCode) -> Self {
        let info = catalog::describe(code);
        self.code = Some(catalog::code_name(info.code).to_owned());
        self.numeric = info.code.0;
        self.remediation = info.remediation;
        self.retryable = info.retryable;
        self.r#type = type_for_status(info.http_status).to_owned();
        self
    }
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
        let r: CompletionRequest = serde_json::from_str(r#"{"prompt":["a","b"]}"#).unwrap();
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
                permission: vec![],
            }],
            build: serde_json::to_value(novium_virt_build_info::BUILD_INFO).unwrap(),
        })
        .unwrap();
        assert_eq!(v["object"], "list");
        assert_eq!(v["data"][0]["id"], "m");
        assert_eq!(v["data"][0]["owned_by"], "novium");
        assert_eq!(v["data"][0]["permission"], serde_json::json!([]));
        assert!(v["build"]["version"].is_string());
    }

    #[test]
    fn messages_request_deserializes_string_and_block_content() {
        let r: MessagesRequest = serde_json::from_str(
            r#"{"model":"m","max_tokens":16,"system":"Be brief",
                 "messages":[{"role":"user","content":"Hi"},
                             {"role":"assistant","content":[{"type":"text","text":"Hello"}]}],
                 "tools":[{"type":"function","function":{"name":"now","parameters":{}}}]}"#,
        )
        .unwrap();
        assert_eq!(r.model.as_deref(), Some("m"));
        assert_eq!(r.max_tokens, Some(16));
        assert_eq!(r.system_text(), "Be brief");
        assert_eq!(r.messages.len(), 2);
        assert_eq!(r.messages[0].text(), "Hi");
        assert_eq!(r.messages[1].text(), "Hello");
        assert!(r.tools.is_some());
        assert_eq!(r.into_gen_params().max_tokens, Some(16));
    }

    #[test]
    fn messages_request_accepts_block_system() {
        let r: MessagesRequest = serde_json::from_str(
            r#"{"messages":[],"system":[{"type":"text","text":"First"},{"text":"Second"}]}"#,
        )
        .unwrap();
        assert_eq!(r.system_text(), "First\nSecond");
    }

    #[test]
    fn messages_and_rerank_responses_serialize_expected_shapes() {
        let message = MessagesResponse {
            id: "msg-1".into(),
            kind: "message",
            role: "assistant",
            content: vec![MessagesContent {
                kind: "text",
                text: "hi".into(),
            }],
            model: "m".into(),
            stop_reason: "end_turn",
            usage: MessagesUsage {
                input_tokens: 2,
                output_tokens: 1,
            },
        };
        let value = serde_json::to_value(message).unwrap();
        assert_eq!(value["id"], "msg-1");
        assert_eq!(value["type"], "message");
        assert_eq!(value["role"], "assistant");
        assert_eq!(value["content"][0]["type"], "text");
        assert_eq!(value["content"][0]["text"], "hi");
        assert_eq!(value["stop_reason"], "end_turn");
        assert_eq!(value["usage"]["input_tokens"], 2);

        let rerank = RerankResponse {
            object: "rerank",
            model: "m".into(),
            results: vec![RerankResult {
                index: 1,
                relevance_score: 0.5,
            }],
        };
        let value = serde_json::to_value(rerank).unwrap();
        assert_eq!(value["object"], "rerank");
        assert_eq!(value["results"][0]["index"], 1);
        assert_eq!(value["results"][0]["relevance_score"], 0.5);
    }

    #[test]
    fn metrics_render_is_plain_text() {
        let m = Metrics::default();
        m.requests.fetch_add(3, Ordering::Relaxed);
        let text = m.render();
        assert!(text.contains("novium_requests_total 3"));
        assert!(text.contains("novium_inflight 0"));
    }

    #[test]
    fn embedding_request_parses_string_and_array_inputs() {
        let single: EmbeddingRequest =
            serde_json::from_str(r#"{"model":"m","input":"hello"}"#).unwrap();
        assert_eq!(single.input_texts().unwrap(), vec!["hello"]);
        assert!(single.encoding_format.is_none());
        assert!(single.dimensions.is_none());

        let many: EmbeddingRequest = serde_json::from_str(
            r#"{"model":"m","input":["a","b"],"encoding_format":"float","dimensions":2}"#,
        )
        .unwrap();
        assert_eq!(many.input_texts().unwrap(), vec!["a", "b"]);
        assert_eq!(many.encoding_format.as_deref(), Some("float"));
        assert_eq!(many.dimensions, Some(2));

        let bad: EmbeddingRequest = serde_json::from_str(r#"{"model":"m","input":42}"#).unwrap();
        assert!(bad.input_texts().is_err());
    }

    #[test]
    fn embedding_response_serializes_expected_shape() {
        let response = EmbeddingResponse {
            object: "list",
            data: vec![
                EmbeddingData {
                    object: "embedding",
                    index: 0,
                    embedding: vec![0.1, 0.2],
                },
                EmbeddingData {
                    object: "embedding",
                    index: 1,
                    embedding: vec![0.3, 0.4],
                },
            ],
            model: "m".into(),
            usage: EmbeddingUsage {
                prompt_tokens: 2,
                total_tokens: 2,
            },
        };
        let value = serde_json::to_value(response).unwrap();
        assert_eq!(value["object"], "list");
        assert_eq!(value["data"].as_array().unwrap().len(), 2);
        assert_eq!(value["data"][1]["object"], "embedding");
        assert_eq!(value["data"][1]["index"], 1);
        assert_eq!(value["data"][1]["embedding"].as_array().unwrap().len(), 2);
        assert_eq!(value["model"], "m");
        assert_eq!(value["usage"]["prompt_tokens"], 2);
        assert_eq!(value["usage"]["total_tokens"], 2);
    }

    #[test]
    fn histogram_observations_render_as_prometheus_histogram() {
        let m = Metrics::default();
        m.observe_latency(3);
        m.observe_latency(7);
        m.observe_ttft(1500);

        let text = m.render();
        assert!(text.contains("# TYPE novium_request_latency_ms histogram"));
        assert!(text.contains("novium_request_latency_ms_bucket{le=\"1\"} 0"));
        assert!(text.contains("novium_request_latency_ms_bucket{le=\"5\"} 1"));
        assert!(text.contains("novium_request_latency_ms_bucket{le=\"10\"} 2"));
        assert!(text.contains("novium_request_latency_ms_bucket{le=\"+Inf\"} 2"));
        assert!(text.contains("novium_request_latency_ms_sum 10"));
        assert!(text.contains("novium_request_latency_ms_count 2"));
        assert!(text.contains("# TYPE novium_time_to_first_token_ms histogram"));
        assert!(text.contains("novium_time_to_first_token_ms_bucket{le=\"1000\"} 0"));
        assert!(text.contains("novium_time_to_first_token_ms_bucket{le=\"+Inf\"} 1"));
        assert!(text.contains("novium_time_to_first_token_ms_count 1"));
    }

    #[test]
    fn api_error_serializes_with_type_and_code() {
        let err = ApiError::for_status(404, "not found");
        let value = serde_json::to_value(err).unwrap();
        assert_eq!(value["message"], "not found");
        assert_eq!(value["type"], "invalid_request_error");
        assert_eq!(value["code"], "E_SERVING_BAD_REQUEST");
        assert_eq!(value["numeric"], 5001);
        assert!(!value["remediation"].as_str().unwrap().is_empty());
        assert_eq!(value["retryable"], false);

        let server = ApiError::new("boom", "server_error", Some("E500".into()));
        let value = serde_json::to_value(server).unwrap();
        assert_eq!(value["type"], "server_error");
        assert_eq!(value["code"], "E500");

        let overridden =
            ApiError::for_status(500, "slow down").with_code(novium_errors::E_SERVING_RATE_LIMIT);
        let value = serde_json::to_value(overridden).unwrap();
        assert_eq!(value["code"], "E_SERVING_RATE_LIMIT");
        assert_eq!(value["numeric"], 5002);
        assert_eq!(value["retryable"], true);
        assert_eq!(value["type"], "rate_limit_error");
    }

    #[test]
    fn server_security_defaults_disable_hardening() {
        let security = ServerSecurity::default();
        assert!(security.auth.is_none());
        assert!(security.cors.is_none());
        assert!(security.audit.is_none());
    }
}
