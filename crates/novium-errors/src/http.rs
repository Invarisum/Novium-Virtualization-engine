//! HTTP error envelope types shared by the serving layer.
//!
//! [`error_body`] turns a catalog [`ErrorCode`] into a complete, serializable
//! error response: the HTTP status plus a body containing the symbolic code,
//! the numeric code, a remediation hint and a retryability flag.

use serde::Serialize;

use crate::catalog::{code_name, describe, ErrorCode};

/// The conventional OpenAI-style `type` string for an HTTP status.
pub fn type_for_status(status: u16) -> &'static str {
    match status {
        400 | 401 | 403 | 404 | 405 | 408 | 413 | 431 => "invalid_request_error",
        429 => "rate_limit_error",
        _ => "server_error",
    }
}

/// Details of a single error, nested under the `error` key of a response body.
#[derive(Debug, Clone, Serialize)]
pub struct ErrorDetail {
    /// Symbolic code, e.g. `"E_SERVING_RATE_LIMIT"`.
    pub code: String,
    /// Numeric code from the catalog, e.g. `5002`.
    pub numeric: u16,
    /// Human-readable message for this specific occurrence.
    pub message: String,
    /// Actionable hint describing how the caller can recover.
    pub remediation: &'static str,
    /// Correlation id echoed from the `X-Request-Id` header.
    pub request_id: String,
    /// Whether retrying the request may succeed.
    pub retryable: bool,
    #[serde(rename = "type")]
    pub r#type: String,
}

/// Full error response body: `{ "error": { ... } }`.
#[derive(Debug, Clone, Serialize)]
pub struct ApiErrorBody {
    pub error: ErrorDetail,
}

/// Build an HTTP error response from a catalog code.
///
/// Returns the suggested HTTP status together with the serialized body. The
/// caller may override the status (for example when a transport layer rejects
/// a request before routing) while keeping the structured error details.
pub fn error_body(
    code: ErrorCode,
    message: impl Into<String>,
    request_id: String,
) -> (u16, ApiErrorBody) {
    let info = describe(code);
    // Use the described code so symbolic and numeric forms stay consistent
    // even for unknown codes (which fall back to E_SERVING_INTERNAL).
    let detail = ErrorDetail {
        code: code_name(info.code).to_owned(),
        numeric: info.code.0,
        message: message.into(),
        remediation: info.remediation,
        request_id,
        retryable: info.retryable,
        r#type: type_for_status(info.http_status).to_owned(),
    };
    (info.http_status, ApiErrorBody { error: detail })
}
