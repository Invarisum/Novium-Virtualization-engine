//! Contract tests for the metrics and tracing primitives.

use std::collections::HashSet;
use std::sync::Arc;
use std::thread;

use super::*;

fn metric_value(rendered: &str, key: &str) -> f64 {
    rendered
        .lines()
        .find_map(|line| {
            line.strip_prefix(key)
                .map(|rest| rest.trim().parse::<f64>().unwrap())
        })
        .unwrap()
}

#[test]
fn histogram_buckets_are_cumulative_and_sorted() {
    let mut histogram = Histogram::new(vec![2.5, 0.5, 1.0, 2.5, f64::NAN, f64::INFINITY]);
    assert_eq!(
        histogram.bucket_count(),
        3,
        "non-finite and duplicate bounds pruned"
    );
    assert!(histogram.is_empty());

    for value in [0.2, 0.5, 1.0, 2.0, 3.0, f64::NAN] {
        histogram.observe(value);
    }

    assert_eq!(histogram.len(), 5, "non-finite observations ignored");
    assert!(!histogram.is_empty());
    assert!((histogram.sum() - 6.7).abs() < 1e-9);

    let rendered = histogram.render("latency", "request latency in seconds");
    assert!((metric_value(&rendered, "latency_bucket{le=\"0.5\"} ") - 2.0).abs() < 1e-9);
    assert!((metric_value(&rendered, "latency_bucket{le=\"1\"} ") - 3.0).abs() < 1e-9);
    assert!((metric_value(&rendered, "latency_bucket{le=\"2.5\"} ") - 4.0).abs() < 1e-9);
    assert!((metric_value(&rendered, "latency_bucket{le=\"+Inf\"} ") - 5.0).abs() < 1e-9);
    assert!((metric_value(&rendered, "latency_count ") - 5.0).abs() < 1e-9);
    assert!((metric_value(&rendered, "latency_sum ") - 6.7).abs() < 1e-9);
}

#[test]
fn histogram_render_follows_prometheus_exposition() {
    let mut histogram = Histogram::new(vec![1.0]);
    histogram.observe(0.5);

    let rendered = histogram.render("request_duration", "duration of requests");
    let lines: Vec<&str> = rendered.lines().collect();

    assert_eq!(lines[0], "# HELP request_duration duration of requests");
    assert_eq!(lines[1], "# TYPE request_duration histogram");
    assert!(lines[2].starts_with("request_duration_bucket{le=\"1\"} "));
    assert!(lines[3].starts_with("request_duration_bucket{le=\"+Inf\"} "));
    assert!(lines[4].starts_with("request_duration_sum "));
    assert!(lines[5].starts_with("request_duration_count "));
    assert_eq!(lines.len(), 6);
}

#[test]
fn histogram_quantile_interpolates_and_clamps() {
    let mut histogram = Histogram::new(vec![1.0, 2.0, 4.0, 8.0]);
    assert_eq!(histogram.quantile(0.5), 0.0, "empty histogram");

    for value in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] {
        histogram.observe(value);
    }

    assert!((histogram.quantile(0.0) - 0.0).abs() < 1e-9);
    assert!((histogram.quantile(0.25) - 2.0).abs() < 1e-9);
    assert!((histogram.quantile(0.5) - 4.0).abs() < 1e-9);
    assert!((histogram.quantile(1.0) - 8.0).abs() < 1e-9);
    assert!((histogram.quantile(-3.0) - histogram.quantile(0.0)).abs() < 1e-9);
    assert!((histogram.quantile(9.0) - histogram.quantile(1.0)).abs() < 1e-9);

    // A rank that lands in the implicit +Inf bucket reports the largest
    // finite bound instead of returning infinity.
    histogram.observe(100.0);
    assert!((histogram.quantile(1.0) - 8.0).abs() < 1e-9);
}

#[test]
fn counter_vec_counts_and_renders_sorted_labels() {
    let counter = CounterVec::new();
    assert!(counter.is_empty());

    counter.inc("code=\"500\",method=\"GET\"");
    counter.inc("code=\"200\",method=\"GET\"");
    counter.inc_by("code=\"200\",method=\"GET\"", 4);

    assert_eq!(counter.len(), 2);
    assert_eq!(counter.get("code=\"200\",method=\"GET\""), 5);
    assert_eq!(counter.get("code=\"500\",method=\"GET\""), 1);
    assert_eq!(counter.get("never-seen"), 0);

    let rendered = counter.render("requests", "total requests");
    assert!(rendered.starts_with("# HELP requests total requests\n"));
    assert!(rendered.contains("# TYPE requests counter\n"));
    let first = rendered.find("code=\"200\"").unwrap();
    let second = rendered.find("code=\"500\"").unwrap();
    assert!(first < second, "label sets must render in sorted order");
    assert!(rendered.contains("requests{code=\"200\",method=\"GET\"} 5\n"));
    assert!(rendered.contains("requests{code=\"500\",method=\"GET\"} 1\n"));
}

#[test]
fn counter_vec_is_safe_under_concurrent_increments() {
    let counter = Arc::new(CounterVec::new());
    let mut handles = Vec::new();

    for _ in 0..8 {
        let counter = Arc::clone(&counter);
        handles.push(thread::spawn(move || {
            for _ in 0..500 {
                counter.inc("worker=\"all\"");
            }
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }

    assert_eq!(counter.get("worker=\"all\""), 8 * 500);
    let rendered = counter.render("ops", "operations");
    assert!(rendered.contains("ops{worker=\"all\"} 4000\n"));
}

#[test]
fn traceparent_is_parsed_in_w3c_format() {
    let headers = vec![(
        "TraceParent".to_owned(),
        "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01".to_owned(),
    )];
    let context = TraceContext::from_headers(&headers);

    assert_eq!(
        context.trace_id(),
        0x4bf9_2f35_77b3_4da6_a3ce_929d_0e0e_4736
    );
    assert_eq!(context.parent(), Some(0x00f0_67aa_0ba9_02b7));
    assert_ne!(context.span_id(), 0);
    assert_ne!(context.span_id(), context.parent().unwrap());

    let outgoing = context.to_headers();
    assert_eq!(outgoing.len(), 1);
    assert_eq!(outgoing[0].0, "traceparent");
    assert_eq!(
        outgoing[0].1,
        format!(
            "00-{:032x}-{:016x}-01",
            context.trace_id(),
            context.span_id()
        )
    );
}

#[test]
fn propagated_context_keeps_trace_id_and_new_parent() {
    let original = TraceContext::new();
    let headers = original.to_headers();
    let downstream = TraceContext::from_headers(&headers);

    assert_eq!(downstream.trace_id(), original.trace_id());
    assert_eq!(downstream.parent(), Some(original.span_id()));
    assert_ne!(downstream.span_id(), original.span_id());
}

#[test]
fn request_id_fallback_is_stable_and_malformed_traceparent_is_ignored() {
    let request_id = vec![
        ("x-request-id".to_owned(), "req-42".to_owned()),
        (
            "traceparent".to_owned(),
            "00-not-a-trace-id-00f067aa0ba902b7-01".to_owned(),
        ),
    ];
    let first = TraceContext::from_headers(&request_id);
    let second = TraceContext::from_headers(&request_id);

    assert_ne!(first.trace_id(), 0);
    assert_eq!(first.trace_id(), second.trace_id(), "hash must be stable");
    assert_eq!(first.parent(), None);
    assert_ne!(first.span_id(), second.span_id());
}

#[test]
fn child_context_shares_trace_and_points_at_parent_span() {
    let parent = TraceContext::new();
    let child = parent.child();

    assert_eq!(child.trace_id(), parent.trace_id());
    assert_eq!(child.parent(), Some(parent.span_id()));
    assert_ne!(child.span_id(), parent.span_id());
}

#[test]
fn generated_ids_are_unique() {
    let contexts: Vec<TraceContext> = (0..64).map(|_| TraceContext::new()).collect();
    let trace_ids: HashSet<u128> = contexts.iter().map(TraceContext::trace_id).collect();
    let span_ids: HashSet<u64> = contexts.iter().map(TraceContext::span_id).collect();

    assert_eq!(trace_ids.len(), contexts.len());
    assert_eq!(span_ids.len(), contexts.len());
    assert!(contexts.iter().all(|context| context.parent().is_none()));
}

#[test]
fn context_serializes_to_json() {
    let root = TraceContext::new();
    let json = root.to_json();
    assert!(json.starts_with('{') && json.ends_with('}'));
    assert!(json.contains(&format!("\"trace_id\":\"{:032x}\"", root.trace_id())));
    assert!(json.contains(&format!("\"span_id\":\"{:016x}\"", root.span_id())));
    assert!(json.contains("\"parent\":null"));

    let child = root.child();
    let child_json = child.to_json();
    assert!(child_json.contains(&format!("\"parent\":\"{:016x}\"", root.span_id())));
}

#[test]
fn span_timer_produces_a_matching_event() {
    let context = TraceContext::new();
    let timer = SpanTimer::with_context("inference", &context);
    assert_eq!(timer.name(), "inference");

    let event = timer.finish();
    assert_eq!(event.name, "inference");
    assert_eq!(event.trace_id, context.trace_id());
    assert_eq!(event.span_id, context.span_id());
    assert!(event.duration_ms >= 0.0);

    let standalone = SpanTimer::new("standalone");
    assert_eq!(standalone.finish().name, "standalone");
}
