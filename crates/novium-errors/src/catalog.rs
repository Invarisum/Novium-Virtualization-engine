//! Machine-readable error catalog shared by the whole Novium stack.
//!
//! Every failure has a stable numeric code (`ErrorCode`) and a symbolic name
//! (`code_name`). The thousand digit identifies the [`ErrorDomain`], which
//! keeps the namespace self-describing:
//!
//! | Range | Domain |
//! | ----- | ------ |
//! | 1xxx  | [`ErrorDomain::Config`] |
//! | 2xxx  | [`ErrorDomain::Model`] |
//! | 3xxx  | [`ErrorDomain::Memory`] |
//! | 4xxx  | [`ErrorDomain::Network`] |
//! | 5xxx  | [`ErrorDomain::Serving`] |
//! | 6xxx  | [`ErrorDomain::Security`] |
//! | 7xxx  | [`ErrorDomain::Scheduler`] |
//! | 8xxx  | [`ErrorDomain::Kernel`] |
//! | 9xxx  | [`ErrorDomain::Io`] |
//!
//! [`describe`] is the single source of truth for the human-readable title,
//! the remediation hint and the suggested HTTP status of a code.

use serde::{Deserialize, Serialize};

/// Broad subsystem a failure belongs to. The discriminant maps directly to
/// the leading digit of an [`ErrorCode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ErrorDomain {
    Config,
    Model,
    Memory,
    Network,
    Serving,
    Security,
    Scheduler,
    Kernel,
    Io,
}

impl ErrorDomain {
    /// Leading digit of the numeric range owned by this domain.
    pub const fn thousands(self) -> u16 {
        match self {
            ErrorDomain::Config => 1,
            ErrorDomain::Model => 2,
            ErrorDomain::Memory => 3,
            ErrorDomain::Network => 4,
            ErrorDomain::Serving => 5,
            ErrorDomain::Security => 6,
            ErrorDomain::Scheduler => 7,
            ErrorDomain::Kernel => 8,
            ErrorDomain::Io => 9,
        }
    }
}

/// Stable numeric identifier for an error, e.g. [`E_SERVING_RATE_LIMIT`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ErrorCode(pub u16);

// -- Configuration (1xxx) ---------------------------------------------------
pub const E_CONFIG_INVALID: ErrorCode = ErrorCode(1001);
pub const E_CONFIG_MISSING: ErrorCode = ErrorCode(1002);

// -- Model (2xxx) -----------------------------------------------------------
pub const E_MODEL_BAD_MAGIC: ErrorCode = ErrorCode(2001);
pub const E_MODEL_UNSUPPORTED_VERSION: ErrorCode = ErrorCode(2002);
pub const E_MODEL_UNSUPPORTED_QUANT: ErrorCode = ErrorCode(2003);
pub const E_MODEL_MISSING_TENSOR: ErrorCode = ErrorCode(2004);
pub const E_MODEL_SHAPE: ErrorCode = ErrorCode(2005);
pub const E_MODEL_TOO_LARGE: ErrorCode = ErrorCode(2006);

// -- Memory (3xxx) ----------------------------------------------------------
pub const E_MEM_OUT_OF_BUDGET: ErrorCode = ErrorCode(3001);
pub const E_MEM_KV_EXHAUSTED: ErrorCode = ErrorCode(3002);
pub const E_MEM_SWAP_FAILED: ErrorCode = ErrorCode(3003);

// -- Network (4xxx) ---------------------------------------------------------
pub const E_NET_CONNECT: ErrorCode = ErrorCode(4001);
pub const E_NET_TIMEOUT: ErrorCode = ErrorCode(4002);
pub const E_NET_PROTOCOL: ErrorCode = ErrorCode(4003);
pub const E_NET_PEER: ErrorCode = ErrorCode(4004);

// -- Serving (5xxx) ---------------------------------------------------------
pub const E_SERVING_BAD_REQUEST: ErrorCode = ErrorCode(5001);
pub const E_SERVING_RATE_LIMIT: ErrorCode = ErrorCode(5002);
pub const E_SERVING_OVERLOAD: ErrorCode = ErrorCode(5003);
pub const E_SERVING_MODEL_NOT_READY: ErrorCode = ErrorCode(5004);
pub const E_SERVING_INTERNAL: ErrorCode = ErrorCode(5005);

// -- Security (6xxx) --------------------------------------------------------
pub const E_SECURITY_UNAUTHORIZED: ErrorCode = ErrorCode(6001);
pub const E_SECURITY_FORBIDDEN: ErrorCode = ErrorCode(6002);
pub const E_SECURITY_QUOTA: ErrorCode = ErrorCode(6003);

// -- Scheduler (7xxx) -------------------------------------------------------
pub const E_SCHED_DEADLINE: ErrorCode = ErrorCode(7001);
pub const E_SCHED_PREEMPTED: ErrorCode = ErrorCode(7002);

// -- Kernel (8xxx) ----------------------------------------------------------
pub const E_KERNEL_UNSUPPORTED: ErrorCode = ErrorCode(8001);
pub const E_KERNEL_LAUNCH: ErrorCode = ErrorCode(8002);

// -- I/O (9xxx) -------------------------------------------------------------
pub const E_IO_NOT_FOUND: ErrorCode = ErrorCode(9001);
pub const E_IO_PERMISSION: ErrorCode = ErrorCode(9002);

/// Full, serializable description of an error code.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorInfo {
    pub code: ErrorCode,
    pub domain: ErrorDomain,
    pub title: &'static str,
    pub remediation: &'static str,
    pub http_status: u16,
    pub retryable: bool,
}

/// Look up the metadata for `code`. Unknown codes fall back to the generic
/// internal-server-error entry so callers never have to handle a missing case.
pub fn describe(code: ErrorCode) -> ErrorInfo {
    match code {
        E_CONFIG_INVALID => ErrorInfo {
            code,
            domain: ErrorDomain::Config,
            title: "Invalid configuration",
            remediation: "Check the configuration file for malformed values and restart.",
            http_status: 500,
            retryable: false,
        },
        E_CONFIG_MISSING => ErrorInfo {
            code,
            domain: ErrorDomain::Config,
            title: "Missing configuration",
            remediation: "Provide the required configuration key and restart.",
            http_status: 500,
            retryable: false,
        },
        E_MODEL_BAD_MAGIC => ErrorInfo {
            code,
            domain: ErrorDomain::Model,
            title: "Bad model magic",
            remediation: "Verify the model file uses a supported format and is not corrupted.",
            http_status: 500,
            retryable: false,
        },
        E_MODEL_UNSUPPORTED_VERSION => ErrorInfo {
            code,
            domain: ErrorDomain::Model,
            title: "Unsupported model version",
            remediation: "Convert the model to a version supported by this engine.",
            http_status: 500,
            retryable: false,
        },
        E_MODEL_UNSUPPORTED_QUANT => ErrorInfo {
            code,
            domain: ErrorDomain::Model,
            title: "Unsupported quantization",
            remediation: "Re-quantize the model with a supported quantization scheme.",
            http_status: 500,
            retryable: false,
        },
        E_MODEL_MISSING_TENSOR => ErrorInfo {
            code,
            domain: ErrorDomain::Model,
            title: "Missing tensor",
            remediation: "Re-download the model; the weight file appears incomplete.",
            http_status: 500,
            retryable: false,
        },
        E_MODEL_SHAPE => ErrorInfo {
            code,
            domain: ErrorDomain::Model,
            title: "Model shape mismatch",
            remediation: "Check that the model architecture matches the configured parameters.",
            http_status: 500,
            retryable: false,
        },
        E_MODEL_TOO_LARGE => ErrorInfo {
            code,
            domain: ErrorDomain::Model,
            title: "Model too large",
            remediation: "Use a smaller model or increase the available memory budget.",
            http_status: 500,
            retryable: false,
        },
        E_MEM_OUT_OF_BUDGET => ErrorInfo {
            code,
            domain: ErrorDomain::Memory,
            title: "Memory budget exceeded",
            remediation: "Reduce batch size or context length, or raise the memory budget.",
            http_status: 503,
            retryable: false,
        },
        E_MEM_KV_EXHAUSTED => ErrorInfo {
            code,
            domain: ErrorDomain::Memory,
            title: "KV cache exhausted",
            remediation: "Retry with a shorter context or wait for active requests to finish.",
            http_status: 503,
            retryable: true,
        },
        E_MEM_SWAP_FAILED => ErrorInfo {
            code,
            domain: ErrorDomain::Memory,
            title: "Swap operation failed",
            remediation: "Check swap storage space and permissions, then retry.",
            http_status: 503,
            retryable: true,
        },
        E_NET_CONNECT => ErrorInfo {
            code,
            domain: ErrorDomain::Network,
            title: "Network connection failed",
            remediation: "Check that the remote endpoint is reachable, then retry.",
            http_status: 500,
            retryable: true,
        },
        E_NET_TIMEOUT => ErrorInfo {
            code,
            domain: ErrorDomain::Network,
            title: "Network timeout",
            remediation: "The peer did not respond in time; increase the timeout and retry.",
            http_status: 504,
            retryable: true,
        },
        E_NET_PROTOCOL => ErrorInfo {
            code,
            domain: ErrorDomain::Network,
            title: "Protocol error",
            remediation: "Check the client protocol version and the payload, then retry.",
            http_status: 500,
            retryable: false,
        },
        E_NET_PEER => ErrorInfo {
            code,
            domain: ErrorDomain::Network,
            title: "Peer error",
            remediation: "Verify that the remote peer is healthy and configured correctly.",
            http_status: 500,
            retryable: false,
        },
        E_SERVING_BAD_REQUEST => ErrorInfo {
            code,
            domain: ErrorDomain::Serving,
            title: "Bad request",
            remediation: "Check the request body and headers, then retry.",
            http_status: 400,
            retryable: false,
        },
        E_SERVING_RATE_LIMIT => ErrorInfo {
            code,
            domain: ErrorDomain::Serving,
            title: "Rate limit exceeded",
            remediation: "Wait for the rate-limit window to reset, then retry.",
            http_status: 429,
            retryable: true,
        },
        E_SERVING_OVERLOAD => ErrorInfo {
            code,
            domain: ErrorDomain::Serving,
            title: "Server overloaded",
            remediation: "Reduce the request size or retry later.",
            http_status: 413,
            retryable: true,
        },
        E_SERVING_MODEL_NOT_READY => ErrorInfo {
            code,
            domain: ErrorDomain::Serving,
            title: "Model not ready",
            remediation: "Wait for the model to finish loading, then retry.",
            http_status: 503,
            retryable: true,
        },
        E_SERVING_INTERNAL => ErrorInfo {
            code,
            domain: ErrorDomain::Serving,
            title: "Internal server error",
            remediation: "Retry later; if the problem persists, contact support.",
            http_status: 500,
            retryable: false,
        },
        E_SECURITY_UNAUTHORIZED => ErrorInfo {
            code,
            domain: ErrorDomain::Security,
            title: "Unauthorized",
            remediation: "Provide valid authentication credentials.",
            http_status: 401,
            retryable: false,
        },
        E_SECURITY_FORBIDDEN => ErrorInfo {
            code,
            domain: ErrorDomain::Security,
            title: "Forbidden",
            remediation: "Check your permissions for this resource.",
            http_status: 403,
            retryable: false,
        },
        E_SECURITY_QUOTA => ErrorInfo {
            code,
            domain: ErrorDomain::Security,
            title: "Quota exceeded",
            remediation: "Wait for the quota window to reset, then retry.",
            http_status: 429,
            retryable: true,
        },
        E_SCHED_DEADLINE => ErrorInfo {
            code,
            domain: ErrorDomain::Scheduler,
            title: "Deadline exceeded",
            remediation: "Retry with a longer timeout or a smaller request.",
            http_status: 503,
            retryable: true,
        },
        E_SCHED_PREEMPTED => ErrorInfo {
            code,
            domain: ErrorDomain::Scheduler,
            title: "Request preempted",
            remediation: "Retry the request; it was displaced by higher-priority work.",
            http_status: 503,
            retryable: true,
        },
        E_KERNEL_UNSUPPORTED => ErrorInfo {
            code,
            domain: ErrorDomain::Kernel,
            title: "Unsupported kernel operation",
            remediation: "Use an operation supported by the current backend.",
            http_status: 501,
            retryable: false,
        },
        E_KERNEL_LAUNCH => ErrorInfo {
            code,
            domain: ErrorDomain::Kernel,
            title: "Kernel launch failed",
            remediation: "Check device availability and driver state, then retry.",
            http_status: 500,
            retryable: false,
        },
        E_IO_NOT_FOUND => ErrorInfo {
            code,
            domain: ErrorDomain::Io,
            title: "Resource not found",
            remediation: "Check the path or identifier, then retry.",
            http_status: 404,
            retryable: false,
        },
        E_IO_PERMISSION => ErrorInfo {
            code,
            domain: ErrorDomain::Io,
            title: "Permission denied",
            remediation: "Check filesystem permissions for the target resource.",
            http_status: 403,
            retryable: false,
        },
        _ => ErrorInfo {
            code: E_SERVING_INTERNAL,
            domain: ErrorDomain::Serving,
            title: "Unknown error",
            remediation: "Retry later; if the problem persists, contact support.",
            http_status: 500,
            retryable: false,
        },
    }
}

/// Symbolic name of a code, e.g. `"E_SERVING_RATE_LIMIT"`.
///
/// Unknown codes use the same generic fallback as [`describe`].
pub fn code_name(code: ErrorCode) -> &'static str {
    match code {
        E_CONFIG_INVALID => "E_CONFIG_INVALID",
        E_CONFIG_MISSING => "E_CONFIG_MISSING",
        E_MODEL_BAD_MAGIC => "E_MODEL_BAD_MAGIC",
        E_MODEL_UNSUPPORTED_VERSION => "E_MODEL_UNSUPPORTED_VERSION",
        E_MODEL_UNSUPPORTED_QUANT => "E_MODEL_UNSUPPORTED_QUANT",
        E_MODEL_MISSING_TENSOR => "E_MODEL_MISSING_TENSOR",
        E_MODEL_SHAPE => "E_MODEL_SHAPE",
        E_MODEL_TOO_LARGE => "E_MODEL_TOO_LARGE",
        E_MEM_OUT_OF_BUDGET => "E_MEM_OUT_OF_BUDGET",
        E_MEM_KV_EXHAUSTED => "E_MEM_KV_EXHAUSTED",
        E_MEM_SWAP_FAILED => "E_MEM_SWAP_FAILED",
        E_NET_CONNECT => "E_NET_CONNECT",
        E_NET_TIMEOUT => "E_NET_TIMEOUT",
        E_NET_PROTOCOL => "E_NET_PROTOCOL",
        E_NET_PEER => "E_NET_PEER",
        E_SERVING_BAD_REQUEST => "E_SERVING_BAD_REQUEST",
        E_SERVING_RATE_LIMIT => "E_SERVING_RATE_LIMIT",
        E_SERVING_OVERLOAD => "E_SERVING_OVERLOAD",
        E_SERVING_MODEL_NOT_READY => "E_SERVING_MODEL_NOT_READY",
        E_SERVING_INTERNAL => "E_SERVING_INTERNAL",
        E_SECURITY_UNAUTHORIZED => "E_SECURITY_UNAUTHORIZED",
        E_SECURITY_FORBIDDEN => "E_SECURITY_FORBIDDEN",
        E_SECURITY_QUOTA => "E_SECURITY_QUOTA",
        E_SCHED_DEADLINE => "E_SCHED_DEADLINE",
        E_SCHED_PREEMPTED => "E_SCHED_PREEMPTED",
        E_KERNEL_UNSUPPORTED => "E_KERNEL_UNSUPPORTED",
        E_KERNEL_LAUNCH => "E_KERNEL_LAUNCH",
        E_IO_NOT_FOUND => "E_IO_NOT_FOUND",
        E_IO_PERMISSION => "E_IO_PERMISSION",
        _ => "E_SERVING_INTERNAL",
    }
}

/// Map an HTTP status to the catalog code used by the serving layer.
///
/// Any other 4xx/5xx status falls back to [`E_SERVING_INTERNAL`].
pub fn code_for_status(status: u16) -> ErrorCode {
    match status {
        400 | 404 | 405 | 408 | 431 => E_SERVING_BAD_REQUEST,
        401 => E_SECURITY_UNAUTHORIZED,
        403 => E_SECURITY_FORBIDDEN,
        413 => E_SERVING_OVERLOAD,
        429 => E_SERVING_RATE_LIMIT,
        501 => E_KERNEL_UNSUPPORTED,
        503 | 504 => E_SERVING_MODEL_NOT_READY,
        _ => E_SERVING_INTERNAL,
    }
}

/// Every code in the catalog, primarily useful for generating docs and for
/// exhaustive tests.
pub fn all_codes() -> Vec<ErrorCode> {
    vec![
        E_CONFIG_INVALID,
        E_CONFIG_MISSING,
        E_MODEL_BAD_MAGIC,
        E_MODEL_UNSUPPORTED_VERSION,
        E_MODEL_UNSUPPORTED_QUANT,
        E_MODEL_MISSING_TENSOR,
        E_MODEL_SHAPE,
        E_MODEL_TOO_LARGE,
        E_MEM_OUT_OF_BUDGET,
        E_MEM_KV_EXHAUSTED,
        E_MEM_SWAP_FAILED,
        E_NET_CONNECT,
        E_NET_TIMEOUT,
        E_NET_PROTOCOL,
        E_NET_PEER,
        E_SERVING_BAD_REQUEST,
        E_SERVING_RATE_LIMIT,
        E_SERVING_OVERLOAD,
        E_SERVING_MODEL_NOT_READY,
        E_SERVING_INTERNAL,
        E_SECURITY_UNAUTHORIZED,
        E_SECURITY_FORBIDDEN,
        E_SECURITY_QUOTA,
        E_SCHED_DEADLINE,
        E_SCHED_PREEMPTED,
        E_KERNEL_UNSUPPORTED,
        E_KERNEL_LAUNCH,
        E_IO_NOT_FOUND,
        E_IO_PERMISSION,
    ]
}
