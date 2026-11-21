//! API-key authentication for the HTTP layer.
//!
//! Authentication is opt-in: [`AuthConfig::default`] is disabled so embedding
//! applications keep working unchanged. Set `NVE_API_KEYS` (comma separated)
//! and call [`AuthConfig::from_env`], or pass an explicit [`AuthConfig`] to a
//! hardened server constructor, to require a key on every request.

use std::env;

/// Authentication settings used by the HTTP layer.
#[derive(Debug, Clone)]
pub struct AuthConfig {
    /// When `false`, [`authorize`] accepts every request.
    pub enabled: bool,
    /// Accepted API key values (the header value must match one of these).
    pub api_keys: Vec<String>,
    /// Header used to carry the key. Defaults to `x-api-key`.
    pub header_name: String,
}

/// Why authorization failed, paired with the HTTP status to return.
///
/// A missing credential is a `401` (the client must authenticate), while a
/// present but wrong credential is a `403` (the server understood it but
/// refuses it). Keeping the two distinct makes misconfiguration diagnosable
/// without leaking which key was expected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AuthFailure {
    pub reason: &'static str,
    pub code: u16,
}

impl AuthConfig {
    /// Build an enabled configuration that accepts any of `keys` in the
    /// `x-api-key` header.
    pub fn new(keys: Vec<String>) -> Self {
        Self {
            enabled: true,
            api_keys: keys,
            header_name: "x-api-key".to_owned(),
        }
    }

    /// Read configuration from `NVE_API_KEYS` (comma separated).
    ///
    /// Authentication is enabled only when at least one non-empty key is
    /// present, so an unset or blank environment variable cannot lock a
    /// server out by accident.
    pub fn from_env() -> Self {
        let keys: Vec<String> = env::var("NVE_API_KEYS")
            .unwrap_or_default()
            .split(',')
            .map(|key| key.trim().to_owned())
            .filter(|key| !key.is_empty())
            .collect();
        let mut config = Self::new(keys.clone());
        config.enabled = !keys.is_empty();
        config
    }
}

impl Default for AuthConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            api_keys: Vec::new(),
            header_name: "x-api-key".to_owned(),
        }
    }
}

/// Authorize a request from its (lower-cased) header list.
///
/// The comparison is constant-time-ish: every byte of both the supplied value
/// and each configured key is examined, with no early exit on mismatch. All
/// configured keys are checked so the amount of work does not reveal which
/// key matched.
pub fn authorize(config: &AuthConfig, headers: &[(String, String)]) -> Result<(), AuthFailure> {
    if !config.enabled {
        return Ok(());
    }
    if config.api_keys.is_empty() {
        // An enabled configuration with no keys must fail closed, but it is a
        // configuration problem rather than a client authentication problem.
        return Err(AuthFailure {
            reason: "no_api_keys_configured",
            code: 503,
        });
    }

    let provided = headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(&config.header_name))
        .ok_or(AuthFailure {
            reason: "missing_api_key",
            code: 401,
        })?;

    let mut matched = false;
    for key in &config.api_keys {
        matched |= constant_time_eq(provided.1.as_bytes(), key.as_bytes());
    }
    if matched {
        Ok(())
    } else {
        Err(AuthFailure {
            reason: "invalid_api_key",
            code: 403,
        })
    }
}

/// Compare two byte slices without short-circuiting on the first difference.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max = a.len().max(b.len());
    for i in 0..max {
        let left = a.get(i).copied().unwrap_or(0);
        let right = b.get(i).copied().unwrap_or(0);
        diff |= (left ^ right) as usize;
    }
    diff == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), (*value).to_owned()))
            .collect()
    }

    #[test]
    fn disabled_config_accepts_anything() {
        let config = AuthConfig::default();
        assert!(authorize(&config, &[]).is_ok());
        assert!(authorize(&config, &headers(&[("x-api-key", "whatever")])).is_ok());
    }

    #[test]
    fn missing_and_invalid_keys_are_distinguished() {
        let config = AuthConfig::new(vec!["secret".to_owned()]);
        let missing = authorize(&config, &headers(&[("host", "localhost")])).unwrap_err();
        assert_eq!(missing.code, 401);
        assert_eq!(missing.reason, "missing_api_key");

        let invalid = authorize(&config, &headers(&[("x-api-key", "wrong")])).unwrap_err();
        assert_eq!(invalid.code, 403);
        assert_eq!(invalid.reason, "invalid_api_key");
    }

    #[test]
    fn valid_key_is_accepted_case_insensitively() {
        let config = AuthConfig::new(vec!["alpha".to_owned(), "beta".to_owned()]);
        assert!(authorize(&config, &headers(&[("X-API-KEY", "beta")])).is_ok());
        assert!(authorize(&config, &headers(&[("x-api-key", "alpha")])).is_ok());
    }

    #[test]
    fn enabled_config_without_keys_fails_closed() {
        let config = AuthConfig::new(Vec::new());
        let failure = authorize(&config, &[]).unwrap_err();
        assert_eq!(failure.code, 503);
    }

    #[test]
    fn custom_header_name_is_honored() {
        let mut config = AuthConfig::new(vec!["k".to_owned()]);
        config.header_name = "authorization".to_owned();
        assert!(authorize(&config, &headers(&[("authorization", "k")])).is_ok());
        assert!(authorize(&config, &headers(&[("x-api-key", "k")])).is_err());
    }

    #[test]
    fn byte_comparison_handles_length_and_content_differences() {
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"abcd"));
        assert!(constant_time_eq(b"", b""));
    }
}
