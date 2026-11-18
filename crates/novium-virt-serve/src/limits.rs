//! Resource limits and request validation for the HTTP serving layer.
//!
//! Every value has a conservative production default. [`ServerLimits::validate`]
//! should be called once when a server is configured so that a nonsensical
//! configuration fails fast instead of at request time.

use anyhow::{ensure, Result};

/// Hardening limits applied by the HTTP server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServerLimits {
    /// Maximum accepted request body size, in bytes.
    pub max_body_bytes: usize,
    /// Maximum number of simultaneously admitted connections.
    pub max_connections: usize,
    /// Per-read timeout on the client socket, in milliseconds.
    pub read_timeout_ms: u64,
    /// Per-response timeout on the client socket, in milliseconds.
    pub write_timeout_ms: u64,
    /// Maximum number of prompt tokens accepted by a completion request.
    pub max_prompt_tokens: usize,
    /// Maximum `max_tokens` value accepted by a completion request.
    pub max_max_tokens: usize,
    /// Maximum number of inputs accepted by a single embeddings request.
    pub max_batch: usize,
}

impl Default for ServerLimits {
    fn default() -> Self {
        Self {
            max_body_bytes: 1 << 20, // 1 MiB
            max_connections: 256,
            read_timeout_ms: 30_000,
            write_timeout_ms: 30_000,
            max_prompt_tokens: 8192,
            max_max_tokens: 4096,
            max_batch: 64,
        }
    }
}

impl ServerLimits {
    /// Validate that the configured values are usable.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.max_body_bytes > 0,
            "max_body_bytes must be greater than zero"
        );
        ensure!(
            self.max_connections > 0,
            "max_connections must be greater than zero"
        );
        ensure!(
            self.read_timeout_ms > 0,
            "read_timeout_ms must be greater than zero"
        );
        ensure!(
            self.write_timeout_ms > 0,
            "write_timeout_ms must be greater than zero"
        );
        ensure!(
            self.max_prompt_tokens > 0,
            "max_prompt_tokens must be greater than zero"
        );
        ensure!(
            self.max_max_tokens > 0,
            "max_max_tokens must be greater than zero"
        );
        ensure!(self.max_batch > 0, "max_batch must be greater than zero");
        Ok(())
    }
}

/// Validate the token-related fields of a generation request against `limits`.
///
/// A `None` value means "not specified by the client" and is therefore always
/// acceptable; only explicit values are checked.
pub fn validate_request(
    prompt_tokens: Option<usize>,
    max_tokens: Option<usize>,
    limits: &ServerLimits,
) -> Result<()> {
    if let Some(tokens) = prompt_tokens {
        ensure!(
            tokens <= limits.max_prompt_tokens,
            "prompt has {} tokens which exceeds the limit of {} tokens",
            tokens,
            limits.max_prompt_tokens
        );
    }
    if let Some(tokens) = max_tokens {
        ensure!(
            tokens <= limits.max_max_tokens,
            "max_tokens of {} exceeds the limit of {} tokens",
            tokens,
            limits.max_max_tokens
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_documented_values() {
        let l = ServerLimits::default();
        assert_eq!(l.max_body_bytes, 1 << 20);
        assert_eq!(l.max_connections, 256);
        assert_eq!(l.read_timeout_ms, 30_000);
        assert_eq!(l.write_timeout_ms, 30_000);
        assert_eq!(l.max_prompt_tokens, 8192);
        assert_eq!(l.max_max_tokens, 4096);
        assert_eq!(l.max_batch, 64);
        assert!(l.validate().is_ok());
    }

    #[test]
    fn validate_rejects_zero_values() {
        let mut l = ServerLimits::default();
        l.max_connections = 0;
        let err = l.validate().unwrap_err();
        assert!(err.to_string().contains("max_connections"));
    }

    #[test]
    fn validate_request_enforces_token_limits() {
        let l = ServerLimits::default();
        assert!(validate_request(Some(10), Some(20), &l).is_ok());
        assert!(validate_request(None, None, &l).is_ok());

        let err = validate_request(Some(8193), None, &l).unwrap_err();
        assert!(err.to_string().contains("prompt"));
        assert!(err.to_string().contains("8192"));

        let err = validate_request(None, Some(4097), &l).unwrap_err();
        assert!(err.to_string().contains("max_tokens"));
        assert!(err.to_string().contains("4096"));
    }
}
