//! Contract tests for the error catalog and HTTP envelope.

use std::collections::HashSet;

use super::*;

#[test]
fn every_catalog_code_has_non_empty_metadata() {
    let codes = all_codes();
    assert_eq!(
        codes.len(),
        29,
        "catalog size changed; update this expectation"
    );

    for code in codes {
        let info = describe(code);
        assert!(!info.title.is_empty(), "code {code:?} has no title");
        assert!(
            !info.remediation.is_empty(),
            "code {code:?} has no remediation hint"
        );
        assert_eq!(info.code, code, "describe() changed the code");
        assert!(
            (400..=599).contains(&info.http_status),
            "code {code:?} has an unexpected HTTP status"
        );

        let name = code_name(code);
        assert!(
            name.starts_with("E_"),
            "code {code:?} has a non-symbolic name: {name}"
        );
    }
}

#[test]
fn numeric_ranges_match_domains() {
    for code in all_codes() {
        let info = describe(code);
        assert_eq!(
            code.0 / 1000,
            info.domain.thousands(),
            "domain/range mismatch for {code:?}"
        );
        assert!(
            (1000..=9999).contains(&code.0),
            "code {code:?} is outside 1xxx-9xxx"
        );
    }

    assert_eq!(describe(E_CONFIG_INVALID).domain, ErrorDomain::Config);
    assert_eq!(describe(E_MODEL_BAD_MAGIC).domain, ErrorDomain::Model);
    assert_eq!(describe(E_MEM_OUT_OF_BUDGET).domain, ErrorDomain::Memory);
    assert_eq!(describe(E_NET_CONNECT).domain, ErrorDomain::Network);
    assert_eq!(describe(E_SERVING_BAD_REQUEST).domain, ErrorDomain::Serving);
    assert_eq!(
        describe(E_SECURITY_UNAUTHORIZED).domain,
        ErrorDomain::Security
    );
    assert_eq!(describe(E_SCHED_DEADLINE).domain, ErrorDomain::Scheduler);
    assert_eq!(describe(E_KERNEL_UNSUPPORTED).domain, ErrorDomain::Kernel);
    assert_eq!(describe(E_IO_NOT_FOUND).domain, ErrorDomain::Io);
}

#[test]
fn catalog_codes_are_unique() {
    let unique: HashSet<u16> = all_codes().iter().map(|c| c.0).collect();
    assert_eq!(unique.len(), all_codes().len());
}

#[test]
fn http_status_mapping_is_stable() {
    assert_eq!(describe(E_SERVING_BAD_REQUEST).http_status, 400);
    assert_eq!(describe(E_SERVING_RATE_LIMIT).http_status, 429);
    assert_eq!(describe(E_SERVING_OVERLOAD).http_status, 413);
    assert_eq!(describe(E_SERVING_MODEL_NOT_READY).http_status, 503);
    assert_eq!(describe(E_SERVING_INTERNAL).http_status, 500);
    assert_eq!(describe(E_KERNEL_UNSUPPORTED).http_status, 501);
    assert_eq!(describe(E_IO_NOT_FOUND).http_status, 404);
    assert_eq!(describe(E_SECURITY_UNAUTHORIZED).http_status, 401);

    assert_eq!(code_for_status(400), E_SERVING_BAD_REQUEST);
    assert_eq!(code_for_status(404), E_SERVING_BAD_REQUEST);
    assert_eq!(code_for_status(405), E_SERVING_BAD_REQUEST);
    assert_eq!(code_for_status(413), E_SERVING_OVERLOAD);
    assert_eq!(code_for_status(429), E_SERVING_RATE_LIMIT);
    assert_eq!(code_for_status(500), E_SERVING_INTERNAL);
    assert_eq!(code_for_status(501), E_KERNEL_UNSUPPORTED);
    assert_eq!(code_for_status(503), E_SERVING_MODEL_NOT_READY);
    assert_eq!(code_for_status(418), E_SERVING_INTERNAL);
}

#[test]
fn retryable_flags_are_set_for_transient_failures() {
    assert!(describe(E_SERVING_RATE_LIMIT).retryable);
    assert!(describe(E_SERVING_OVERLOAD).retryable);
    assert!(describe(E_SERVING_MODEL_NOT_READY).retryable);
    assert!(describe(E_MEM_KV_EXHAUSTED).retryable);
    assert!(describe(E_NET_TIMEOUT).retryable);
    assert!(describe(E_SCHED_PREEMPTED).retryable);
    assert!(!describe(E_SERVING_BAD_REQUEST).retryable);
    assert!(!describe(E_SERVING_INTERNAL).retryable);
    assert!(!describe(E_MODEL_BAD_MAGIC).retryable);
}

#[test]
fn error_info_serializes() {
    let info = describe(E_SERVING_RATE_LIMIT);
    let value = serde_json::to_value(&info).unwrap();
    assert_eq!(value["code"], 5002);
    assert_eq!(value["domain"], "Serving");
    assert_eq!(value["http_status"], 429);
    assert_eq!(value["retryable"], true);
    assert!(value["title"].as_str().unwrap().contains("Rate limit"));
    assert!(value["remediation"].as_str().unwrap().len() > 0);
}

#[test]
fn error_body_serializes_full_envelope() {
    let (status, body) = error_body(E_SERVING_RATE_LIMIT, "slow down", "req-42".into());
    assert_eq!(status, 429);

    let value = serde_json::to_value(&body).unwrap();
    assert_eq!(value["error"]["code"], "E_SERVING_RATE_LIMIT");
    assert_eq!(value["error"]["numeric"], 5002);
    assert_eq!(value["error"]["message"], "slow down");
    assert_eq!(
        value["error"]["remediation"],
        "Wait for the rate-limit window to reset, then retry."
    );
    assert_eq!(value["error"]["request_id"], "req-42");
    assert_eq!(value["error"]["retryable"], true);
    assert_eq!(value["error"]["type"], "rate_limit_error");
}

#[test]
fn unknown_codes_fall_back_to_internal() {
    let unknown = ErrorCode(9999);
    let info = describe(unknown);
    assert_eq!(info.code, E_SERVING_INTERNAL);
    assert_eq!(info.domain, ErrorDomain::Serving);
    assert_eq!(info.http_status, 500);
    assert!(!info.title.is_empty());
    assert!(!info.remediation.is_empty());
    assert_eq!(code_name(unknown), "E_SERVING_INTERNAL");

    let (status, body) = error_body(unknown, "unexpected", "req-x".into());
    assert_eq!(status, 500);
    let value = serde_json::to_value(&body).unwrap();
    assert_eq!(value["error"]["code"], "E_SERVING_INTERNAL");
    assert_eq!(value["error"]["numeric"], 5005);
    assert_eq!(value["error"]["type"], "server_error");
}
