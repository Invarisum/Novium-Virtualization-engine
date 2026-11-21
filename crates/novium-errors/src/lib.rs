//! Machine-readable error codes with remediation hints for the Novium stack.
//!
//! The catalog in [`catalog`] assigns every failure a stable numeric code and
//! a symbolic name; the [`http`] module turns those into structured HTTP error
//! responses. The serving layer reuses both so clients can branch on `code`
//! instead of parsing free-form messages.

pub mod catalog;
pub mod http;

#[cfg(test)]
mod tests;

pub use catalog::{
    all_codes, code_for_status, code_name, describe, ErrorCode, ErrorDomain, ErrorInfo,
};
pub use catalog::{
    E_CONFIG_INVALID, E_CONFIG_MISSING, E_IO_NOT_FOUND, E_IO_PERMISSION, E_KERNEL_LAUNCH,
    E_KERNEL_UNSUPPORTED, E_MEM_KV_EXHAUSTED, E_MEM_OUT_OF_BUDGET, E_MEM_SWAP_FAILED,
    E_MODEL_BAD_MAGIC, E_MODEL_MISSING_TENSOR, E_MODEL_SHAPE, E_MODEL_TOO_LARGE,
    E_MODEL_UNSUPPORTED_QUANT, E_MODEL_UNSUPPORTED_VERSION, E_NET_CONNECT, E_NET_PEER,
    E_NET_PROTOCOL, E_NET_TIMEOUT, E_SCHED_DEADLINE, E_SCHED_PREEMPTED, E_SECURITY_FORBIDDEN,
    E_SECURITY_QUOTA, E_SECURITY_UNAUTHORIZED, E_SERVING_BAD_REQUEST, E_SERVING_INTERNAL,
    E_SERVING_MODEL_NOT_READY, E_SERVING_OVERLOAD, E_SERVING_RATE_LIMIT,
};
pub use http::{error_body, type_for_status, ApiErrorBody, ErrorDetail};
