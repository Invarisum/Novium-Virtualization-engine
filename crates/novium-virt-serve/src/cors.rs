//! Cross-Origin Resource Sharing (CORS) configuration and response headers.
//!
//! The server never blindly reflects an `Origin` header. Only origins listed
//! in [`CorsConfig::allowed_origins`] (or an explicit `*`) can produce an
//! `Access-Control-Allow-Origin` header. The default configuration is
//! restrictive: no origins are allowed.

use std::env;

/// CORS policy for the HTTP layer.
#[derive(Debug, Clone)]
pub struct CorsConfig {
    /// Exact origins allowed to read responses, e.g. `https://example.com`.
    pub allowed_origins: Vec<String>,
    /// Whether browsers may send credentials with cross-origin requests.
    pub allow_credentials: bool,
    /// Value of `Access-Control-Max-Age` for preflight responses, in seconds.
    pub max_age: u64,
}

impl CorsConfig {
    /// Read allowed origins from `NVE_CORS_ORIGINS` (comma separated).
    /// Credentials stay disabled and the preflight cache is ten minutes.
    pub fn from_env() -> Self {
        let allowed_origins: Vec<String> = env::var("NVE_CORS_ORIGINS")
            .unwrap_or_default()
            .split(',')
            .map(|origin| origin.trim().to_owned())
            .filter(|origin| !origin.is_empty())
            .collect();
        Self {
            allowed_origins,
            allow_credentials: false,
            max_age: 600,
        }
    }
}

impl Default for CorsConfig {
    fn default() -> Self {
        Self {
            allowed_origins: Vec::new(),
            allow_credentials: false,
            max_age: 600,
        }
    }
}

/// Build the CORS headers for a response to `origin`.
///
/// An origin is echoed back only when it appears in the allowlist. A wildcard
/// entry is honoured only when credentials are disabled, because browsers
/// forbid `Access-Control-Allow-Origin: *` together with credentials. An
/// unrecognised origin produces no allow-origin header (and a `Vary: Origin`
/// hint for caches), never a reflected value.
pub fn cors_headers(config: &CorsConfig, origin: Option<&str>) -> Vec<(String, String)> {
    let mut headers: Vec<(String, String)> = Vec::new();

    let wildcard =
        config.allowed_origins.iter().any(|allowed| allowed == "*") && !config.allow_credentials;
    if wildcard {
        headers.push(("access-control-allow-origin".to_owned(), "*".to_owned()));
        return headers;
    }

    match origin {
        Some(origin)
            if config
                .allowed_origins
                .iter()
                .any(|allowed| allowed.eq_ignore_ascii_case(origin)) =>
        {
            headers.push(("access-control-allow-origin".to_owned(), origin.to_owned()));
            headers.push(("vary".to_owned(), "Origin".to_owned()));
            if config.allow_credentials {
                headers.push((
                    "access-control-allow-credentials".to_owned(),
                    "true".to_owned(),
                ));
            }
            headers.push((
                "access-control-max-age".to_owned(),
                config.max_age.to_string(),
            ));
        }
        Some(_) => {
            // Tell caches the response depends on the Origin without
            // revealing whether the origin was allowed.
            headers.push(("vary".to_owned(), "Origin".to_owned()));
        }
        None => {}
    }

    headers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restrictive_default_reflects_nothing() {
        let config = CorsConfig::default();
        let headers = cors_headers(&config, Some("https://evil.example"));
        assert!(!headers
            .iter()
            .any(|(name, _)| name == "access-control-allow-origin"));
        assert!(headers.iter().any(|(name, _)| name == "vary"));
    }

    #[test]
    fn unlisted_origin_is_never_reflected() {
        let config = CorsConfig {
            allowed_origins: vec!["https://good.example".to_owned()],
            ..CorsConfig::default()
        };
        let headers = cors_headers(&config, Some("https://evil.example"));
        assert!(!headers
            .iter()
            .any(|(name, _)| name == "access-control-allow-origin"));
        assert!(headers.iter().any(|(name, _)| name == "vary"));
    }

    #[test]
    fn listed_origin_is_echoed_with_optional_credentials() {
        let mut config = CorsConfig {
            allowed_origins: vec!["https://good.example".to_owned()],
            ..CorsConfig::default()
        };
        let headers = cors_headers(&config, Some("https://good.example"));
        assert_eq!(headers[0].1, "https://good.example");
        assert!(!headers
            .iter()
            .any(|(name, _)| name == "access-control-allow-credentials"));

        config.allow_credentials = true;
        config.max_age = 120;
        let headers = cors_headers(&config, Some("https://good.example"));
        assert!(headers
            .iter()
            .any(|(name, value)| name == "access-control-allow-credentials" && value == "true"));
        assert!(headers
            .iter()
            .any(|(name, value)| name == "access-control-max-age" && value == "120"));
    }

    #[test]
    fn wildcard_is_used_only_without_credentials() {
        let config = CorsConfig {
            allowed_origins: vec!["*".to_owned()],
            ..CorsConfig::default()
        };
        let headers = cors_headers(&config, Some("https://anything.example"));
        assert_eq!(headers[0].1, "*");
        assert!(!headers.iter().any(|(name, _)| name == "vary"));

        let with_credentials = CorsConfig {
            allow_credentials: true,
            ..config
        };
        let headers = cors_headers(&with_credentials, Some("https://anything.example"));
        assert!(!headers
            .iter()
            .any(|(name, _)| name == "access-control-allow-origin"));
        assert!(headers.iter().any(|(name, _)| name == "vary"));
    }
}
