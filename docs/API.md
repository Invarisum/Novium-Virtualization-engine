# NVE HTTP API Reference

`novium-virt-serve` exposes a small, dependency-free HTTP/1.1 server. All
responses are JSON unless noted, carry a per-request `X-Request-Id` header,
and use `Connection: close` (there is no keep-alive). Requests are routed by
exact path; unknown paths return `404` and known paths with the wrong method
return `405`.

Base URL in the examples below is `http://127.0.0.1:8080` (the default CLI
bind address).

## Authentication

Authentication is **opt-in** and disabled by default, so embedded use keeps
working unchanged. To require a key, configure `AuthConfig` with one or more
keys (or set `NVE_API_KEYS` to a comma-separated list and build the config with
`AuthConfig::from_env()`). The default header is `x-api-key` (case-insensitive):

```http
GET /v1/models
x-api-key: <your-key>
```

When authentication is enabled:

| Situation | Status | Error `type` | Error `code` |
| --------- | ------ | ------------ | ------------ |
| Header missing | `401` | `invalid_request_error` | `missing_api_key` |
| Key not recognized | `403` | `invalid_request_error` | `invalid_api_key` |
| Enabled but no keys configured | `503` | `server_error` | `no_api_keys_configured` |

Keys are compared in constant time across all configured values. The header
name is configurable (`AuthConfig::header_name`); `Authorization` can be used
instead of `x-api-key` when configured.

## Error Envelope

Every non-2xx response uses the same JSON envelope:

```json
{
  "error": {
    "message": "invalid request: max_tokens of 4097 exceeds the limit of 4096 tokens",
    "type": "invalid_request_error",
    "code": null,
    "request_id": "req-42"
  }
}
```

| Field | Description |
| ----- | ----------- |
| `message` | Human-readable description of the failure. |
| `type` | `invalid_request_error`, `rate_limit_error`, or `server_error`. |
| `code` | Optional stable machine-readable code (usually `null` for built-in errors, but set for auth failures). |
| `request_id` | Correlates with the `X-Request-Id` response header. |

Status → error type mapping:

| Status | Type |
| ------ | ---- |
| `400`, `404`, `405`, `408`, `413`, `431` | `invalid_request_error` |
| `429` | `rate_limit_error` |
| `500`, `501`, `503` (and any other) | `server_error` |

Status codes used by the server: `200 OK`, `400 Bad Request`, `404 Not Found`,
`405 Method Not Allowed`, `408 Request Timeout`, `413 Content Too Large`,
`429 Too Many Requests`, `431 Request Header Fields Too Large`,
`500 Internal Server Error`, `501 Not Implemented`, `503 Service Unavailable`.

## Routes

| Method | Path | Purpose |
| ------ | ---- | ------- |
| `GET` | `/v1/models` | List loaded models and build provenance |
| `POST` | `/v1/completions` | Text completion (OpenAI-compatible) |
| `POST` | `/v1/chat/completions` | Chat completion (OpenAI-compatible) |
| `POST` | `/v1/messages` | Anthropic-style messages API |
| `POST` | `/v1/embeddings` | Text embeddings |
| `POST` | `/v1/rerank` | Cohere-style reranking |
| `GET` | `/health` | Liveness |
| `GET` | `/ready` | Readiness |
| `GET` | `/build` | Embedded git/build provenance |
| `GET` | `/metrics` | Prometheus-style text metrics |
| `POST` | `/shutdown` | Trigger graceful shutdown |
| `GET` | `/ws` | WebSocket streaming (when enabled) |
| TCP | binary `NVP1` | Compact framed binary protocol (separate listener) |

### Guided decoding

`response_format` on `POST /v1/chat/completions` (and `output_format` on
`/v1/messages`) is parsed into a per-request constraint and applied during
sampling. Supported forms:

```json
{"type": "json_object"}
{"type": "json_schema", "json_schema": {"schema": { ... }}}
{"type": "regex", "pattern": "[0-9]{3}-[0-9]{2}"}
```

JSON-schema output is forced to a JSON value (an object schema forces `{`);
whitespace-only tokens are rejected. The constraint is tracked **per request**
in the batch engine, so multiple requests with different schemas do not
corrupt each other.

Equivalent CLI flags:

```powershell
nve generate --model model.gguf --guided-json-file schema.json \
  --prompt "Return a record" --temperature 0
nve generate --model model.gguf --guided-regex '[0-9]{3}-[0-9]{2}' \
  --prompt "A code: " --temperature 0
```

`--guided-json` takes the schema inline; the matcher forces a JSON value
(`{` for object schemas) and rejects whitespace-only tokens so small models do
not burn their budget emitting spaces. An all-masked step fails open with a
warning rather than silently emitting token 0. The engine's guided state uses
decoded token strings (not raw GGUF symbols), so byte-fallback tokens such as
`<0x7B>` work correctly.

### `GET /v1/models`

Returns the loaded model plus build metadata.

```json
{
  "object": "list",
  "data": [
    { "id": "model.gguf", "object": "model", "created": 1732041600,
      "owned_by": "novium", "permission": [] }
  ],
  "build": { "version": "1.0.0", "sha": "...", "branch": "...", "dirty": false },
  "build_info": { "version": "1.0.0", "sha": "...", "branch": "...", "dirty": false }
}
```

`build_info` is an alias of `build` for older clients.

### `POST /v1/completions`

Accepts a JSON body with `prompt` (string or token array), optional `model`,
`max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `stream`, `stop`
(string or array), `seed`, `logprobs`, and other sampling parameters.

```bash
curl -s http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Hello","max_tokens":32,"temperature":0.7}'
```

Response (`stream: false`):

```json
{
  "id": "cmpl-1",
  "object": "text_completion",
  "created": 1732041600,
  "model": "model.gguf",
  "choices": [
    { "index": 0, "text": " world", "finish_reason": "stop", "logprobs": null }
  ],
  "usage": { "prompt_tokens": 2, "completion_tokens": 32, "total_tokens": 34 }
}
```

### `POST /v1/chat/completions`

Accepts `messages` (array of `{role, content}`), optional `model`, `tools`,
`max_tokens`, and sampling parameters. `messages` must not be empty. Tool
definitions are rendered into the prompt and tool calls are extracted from the
generated text into `choices[0].message.tool_calls`. `<think>...</think>`
reasoning spans are split into `reasoning_content`.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"model.gguf","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

Response (`stream: false`) uses `object: "chat.completion"` and
`choices[0].message` with `role`, `content`, and optional `tool_calls` /
`reasoning_content`.

### `POST /v1/messages`

Anthropic-style buffered generation. Accepts `messages`, optional `system`,
`model`, `max_tokens`, and `tools`. Returns a `message` object:

```json
{
  "id": "msg-1",
  "type": "message",
  "role": "assistant",
  "content": [{ "type": "text", "text": "Hello!" }],
  "model": "model.gguf",
  "stop_reason": "end_turn",
  "usage": { "input_tokens": 3, "output_tokens": 8 }
}
```

### `POST /v1/embeddings`

Accepts `input` (string or array of strings), optional `model`, `dimensions`,
and `encoding_format` (float arrays are always returned). The number of inputs
must not exceed the configured batch limit.

```json
{
  "object": "list",
  "data": [
    { "object": "embedding", "index": 0, "embedding": [0.01, -0.23, 0.55] }
  ],
  "model": "model.gguf",
  "usage": { "prompt_tokens": 4, "total_tokens": 4 }
}
```

### `POST /v1/rerank`

Cohere-style reranking by cosine similarity of embeddings. Requires a non-empty
`query` and non-empty `documents`; accepts optional `model` and `top_n`.

```json
{
  "object": "rerank",
  "model": "model.gguf",
  "results": [
    { "index": 2, "relevance_score": 0.91 },
    { "index": 0, "relevance_score": 0.42 }
  ]
}
```

If the underlying generator does not support embeddings, the endpoint returns
`501` with `rerank unavailable: ...`.

### `GET /health`

Liveness probe. With a health tracker configured, returns `200` when live and
`503` otherwise with a JSON snapshot; otherwise always
`{"status":"ok"}`.

### `GET /ready`

Readiness probe. Returns `200` when the model is loaded, the health tracker is
ready, and shutdown has not been requested; otherwise `503`. After
`POST /shutdown`, `/ready` becomes `503` immediately so load balancers drain
the instance.

### `GET /build`

Returns the embedded build provenance from `novium-virt-build-info`: version,
git SHA, branch, dirty flag, and build timestamp. Same payload as the `build`
field of `/v1/models`.

### `GET /metrics`

Prometheus-style plain text (`text/plain; charset=utf-8`). Exposes request and
error counters, generated-token counter, request latency and time-to-first-token
histograms, and health/goodput statistics.

### `POST /shutdown`

Triggers graceful shutdown. Returns `{"status":"shutting_down"}`. Primarily
used on Windows where no POSIX signal handlers are installed; Kubernetes and
systemd should prefer `SIGTERM`.

### `GET /ws` — WebSocket streaming

Requires an RFC 6455 upgrade (`Upgrade: websocket`, `Connection: Upgrade`, and
`Sec-WebSocket-Key`). When WebSocket support is disabled the route returns
`404` ("websocket support is disabled"). After the handshake:

- An optional first text message (200 ms window) supplies the prompt; if
  omitted, the prompt defaults to `"Hello"`.
- Each generation event is sent as a JSON text frame:
  `{"text":"...","finish":false,"tokens":1}`.
- The stream ends with `{"done":true}`.

### Binary protocol — `NVP1`

A separate TCP listener accepts a compact framed protocol for edge/internal
clients. All multi-byte integers are big-endian:

```text
[magic: 4 bytes "NVP1"][type: u16][length: u32][payload: `length` bytes JSON]
```

| Type | Value | Direction | Payload |
| ---- | ----- | --------- | ------- |
| `GenerateReq` | `1` | client → server | `{"prompt":"...", ...GenParams}` |
| `Chunk` | `2` | server → client | `{"text":"...","finish":false,"tokens":1}` |
| `Done` | `3` | server → client | `{"tokens":<total>}` |
| `Error` | `4` | server → client | `{"message":"..."}` |

Each `GenerateReq` produces zero or more `Chunk` frames followed by one `Done`
frame, or a single `Error` frame. The maximum framed payload is 4 MiB and each
socket I/O has a 30 s timeout.

## Streaming formats

### Server-Sent Events (SSE)

When `stream: true` is set on `/v1/completions` or `/v1/chat/completions`, the
response is `Content-Type: text/event-stream` with
`Transfer-Encoding: chunked`. Each event is a `data:` line containing a JSON
chunk, terminated by `data: [DONE]`.

Chat chunks use the incremental delta shape:

```
data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1732041600,"model":"model.gguf","choices":[{"index":0,"delta":{"role":"assistant","content":"Hi"},"finish_reason":null}]}

data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1732041600,"model":"model.gguf","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

Text completion chunks use `object: "text_completion"` with a `text` field
instead of `delta`, plus optional `logprobs` when requested.

## Limits

`ServerLimits` defaults applied by the server:

| Limit | Default |
| ----- | ------- |
| Maximum request body (`max_body_bytes`) | 1 MiB (`1 << 20`) |
| Maximum admitted connections (`max_connections`) | 256 |
| Per-read socket timeout (`read_timeout_ms`) | 30,000 ms |
| Per-write socket timeout (`write_timeout_ms`) | 30,000 ms |
| Maximum prompt tokens (`max_prompt_tokens`) | 8,192 |
| Maximum `max_tokens` (`max_max_tokens`) | 4,096 |
| Maximum embedding / rerank inputs (`max_batch`) | 64 |
| Maximum HTTP header block | 64 KiB |
| Maximum binary frame payload (NVP1) | 4 MiB |

Exceeding these limits yields `413` (body), `431` (headers), `408` (read
timeout), `503` (connection cap), or `400` (token / batch validation). Rate
limiting, when configured, yields `429`.
