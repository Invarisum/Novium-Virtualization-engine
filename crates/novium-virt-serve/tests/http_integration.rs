//! Live HTTP smoke test against run_server with a mock generator.

use novium_virt_serve::{run_server, GenParams, StreamEvent, TextGenerator};
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::mpsc;

struct Mock;

impl TextGenerator for Mock {
    fn model_name(&self) -> &str {
        "mock-model"
    }
    fn generate_stream(
        &self,
        _prompt: String,
        _params: GenParams,
    ) -> anyhow::Result<mpsc::UnboundedReceiver<StreamEvent>> {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(StreamEvent {
            text: "hi".into(),
            finish: false,
            tokens: 1,
            logprob: None,
        })
        .unwrap();
        tx.send(StreamEvent {
            text: String::new(),
            finish: true,
            tokens: 1,
            logprob: None,
        })
        .unwrap();
        Ok(rx)
    }
}

fn free_port() -> u16 {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap().port()
}

async fn request(port: u16, raw: &str) -> String {
    let mut s = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
    s.write_all(raw.as_bytes()).await.unwrap();
    let mut buf = Vec::new();
    s.read_to_end(&mut buf).await.unwrap();
    String::from_utf8_lossy(&buf).into_owned()
}

#[tokio::test]
async fn health_models_and_completion() {
    let port = free_port();
    let addr = format!("127.0.0.1:{}", port);
    tokio::spawn(async move { run_server(Arc::new(Mock), &addr).await.unwrap() });
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    let health = request(
        port,
        "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(
        health.contains("200 OK") && health.contains("\"status\":\"ok\""),
        "{health}"
    );

    let models = request(
        port,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert!(models.contains("mock-model"), "{models}");

    let body = r#"{"model":"mock-model","prompt":"hello","max_tokens":4}"#;
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(), body
    );
    let resp = request(port, &req).await;
    assert!(
        resp.contains("200 OK") && resp.contains("\"text\":\"hi\""),
        "{resp}"
    );
}
