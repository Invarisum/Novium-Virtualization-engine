//! Compact binary protocol (`NVP1`) for edge and internal clients.
//!
//! Frame layout, all multi-byte integers big-endian:
//!
//! ```text
//! [magic: 4 bytes "NVP1"][type: u16][length: u32][payload: `length` bytes JSON]
//! ```
//!
//! A client sends a `GenerateReq` frame and receives a stream of `Chunk`
//! frames followed by a single `Done` frame (or an `Error` frame).

use std::io::ErrorKind;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, ensure, Result};
use serde::Deserialize;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc::UnboundedReceiver;
use tokio::time::timeout;

use crate::shutdown::ShutdownSignal;
use crate::{GenParams, StreamEvent, TextGenerator};

/// Frame magic: `NVP1`.
pub const MAGIC: &[u8; 4] = b"NVP1";
/// Client request carrying a JSON generation request.
pub const MSG_GENERATE_REQ: u16 = 1;
/// Server reply carrying one generated chunk.
pub const MSG_CHUNK: u16 = 2;
/// Server reply marking the end of a stream.
pub const MSG_DONE: u16 = 3;
/// Server reply carrying an error message.
pub const MSG_ERROR: u16 = 4;

const HEADER_LEN: usize = 10;
/// Maximum framed payload accepted on the wire (4 MiB).
pub const MAX_FRAME_SIZE: usize = 4 * 1024 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(30);

// ---------------------------------------------------------------------------
// Framing
// ---------------------------------------------------------------------------

/// Encode one frame: `[magic][type u16 BE][length u32 BE][payload]`.
pub fn encode(msg_type: u16, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_LEN + payload.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&msg_type.to_be_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

/// Decode one frame, returning its type and a borrowed slice of its payload.
pub fn decode(frame: &[u8]) -> Result<(u16, &[u8])> {
    ensure!(frame.len() >= HEADER_LEN, "frame shorter than header");
    ensure!(&frame[..4] == &MAGIC[..], "bad NVP1 magic");
    let msg_type = u16::from_be_bytes([frame[4], frame[5]]);
    let len = u32::from_be_bytes([frame[6], frame[7], frame[8], frame[9]]) as usize;
    ensure!(len <= MAX_FRAME_SIZE, "frame payload too large");
    ensure!(frame.len() >= HEADER_LEN + len, "frame payload truncated");
    Ok((msg_type, &frame[HEADER_LEN..HEADER_LEN + len]))
}

// ---------------------------------------------------------------------------
// Request model
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct GenerateRequest {
    prompt: String,
    #[serde(flatten)]
    params: GenParams,
}

// ---------------------------------------------------------------------------
// Wire I/O
// ---------------------------------------------------------------------------

/// Read one complete frame. `Ok(None)` means a clean client disconnect.
async fn read_frame(socket: &mut TcpStream) -> Result<Option<(u16, Vec<u8>)>> {
    let mut header = [0u8; HEADER_LEN];
    match timeout(IO_TIMEOUT, socket.read_exact(&mut header)).await {
        Err(_) => bail!("binary read timeout"),
        Ok(Err(err)) if err.kind() == ErrorKind::UnexpectedEof => return Ok(None),
        Ok(Err(err)) => return Err(err.into()),
        Ok(Ok(_)) => {}
    }

    ensure!(&header[..4] == &MAGIC[..], "bad NVP1 magic");
    let msg_type = u16::from_be_bytes([header[4], header[5]]);
    let len = u32::from_be_bytes([header[6], header[7], header[8], header[9]]) as usize;
    ensure!(len <= MAX_FRAME_SIZE, "frame payload too large");

    let mut body = vec![0u8; len];
    timeout(IO_TIMEOUT, socket.read_exact(&mut body)).await??;
    Ok(Some((msg_type, body)))
}

async fn send_frame(socket: &mut TcpStream, msg_type: u16, payload: &[u8]) -> Result<()> {
    let frame = encode(msg_type, payload);
    timeout(IO_TIMEOUT, socket.write_all(&frame)).await??;
    Ok(())
}

async fn stream_reply(
    socket: &mut TcpStream,
    rx: &mut UnboundedReceiver<StreamEvent>,
) -> Result<()> {
    let mut total_tokens = 0usize;
    while let Some(event) = rx.recv().await {
        total_tokens += event.tokens;
        let body = json!({
            "text": event.text,
            "finish": event.finish,
            "tokens": event.tokens,
        })
        .to_string();
        send_frame(socket, MSG_CHUNK, body.as_bytes()).await?;
        if event.finish {
            break;
        }
    }
    let done = json!({ "tokens": total_tokens }).to_string();
    send_frame(socket, MSG_DONE, done.as_bytes()).await?;
    Ok(())
}

async fn send_error(socket: &mut TcpStream, message: impl std::fmt::Display) -> Result<()> {
    let body = json!({ "message": message.to_string() }).to_string();
    send_frame(socket, MSG_ERROR, body.as_bytes()).await
}

// ---------------------------------------------------------------------------
// Serving
// ---------------------------------------------------------------------------

/// Serve a single NVP1 connection: every `GenerateReq` produces a stream of
/// `Chunk` frames followed by `Done` (or a single `Error` on failure).
pub async fn serve_connection(
    mut socket: TcpStream,
    generator: Arc<dyn TextGenerator>,
) -> Result<()> {
    loop {
        let (msg_type, payload) = match read_frame(&mut socket).await? {
            Some(frame) => frame,
            None => return Ok(()),
        };

        if msg_type != MSG_GENERATE_REQ {
            send_error(&mut socket, "unexpected message type").await?;
            continue;
        }

        let request: GenerateRequest = match serde_json::from_slice(&payload) {
            Ok(request) => request,
            Err(err) => {
                send_error(&mut socket, format!("invalid request: {err}")).await?;
                continue;
            }
        };

        let mut rx = match generator.generate_stream(request.prompt, request.params) {
            Ok(rx) => rx,
            Err(err) => {
                send_error(&mut socket, format!("generation failed: {err}")).await?;
                continue;
            }
        };

        if let Err(err) = stream_reply(&mut socket, &mut rx).await {
            tracing::debug!("binary stream failed: {err}");
            return Err(err);
        }
    }
}

/// Accept NVP1 connections on an already-bound listener until `shutdown` fires.
pub(crate) async fn serve_listener(
    listener: TcpListener,
    generator: Arc<dyn TextGenerator>,
    mut shutdown: ShutdownSignal,
) -> Result<()> {
    loop {
        tokio::select! {
            _ = shutdown.changed() => {
                if shutdown.is_shutdown() {
                    break;
                }
            }
            accepted = listener.accept() => {
                let (socket, peer) = accepted?;
                let generator = Arc::clone(&generator);
                tokio::spawn(async move {
                    if let Err(err) = serve_connection(socket, generator).await {
                        tracing::warn!("binary connection from {peer} failed: {err:#}");
                    }
                });
            }
        }
    }
    Ok(())
}

/// Bind `listener_addr` and serve the binary protocol indefinitely.
pub async fn serve_binary(listener_addr: &str, generator: Arc<dyn TextGenerator>) -> Result<()> {
    let listener = TcpListener::bind(listener_addr).await?;
    tracing::info!("NVP1 binary server listening on {}", listener.local_addr()?);
    serve_listener(listener, generator, ShutdownSignal::new()).await
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_encode_decode_round_trip() {
        let payload = br#"{"prompt":"hi"}"#;
        let frame = encode(MSG_GENERATE_REQ, payload);
        assert_eq!(&frame[..4], &MAGIC[..]);
        assert_eq!(frame.len(), HEADER_LEN + payload.len());

        let (kind, decoded) = decode(&frame).unwrap();
        assert_eq!(kind, MSG_GENERATE_REQ);
        assert_eq!(decoded, &payload[..]);
    }

    #[test]
    fn frame_header_uses_big_endian_length() {
        let frame = encode(MSG_CHUNK, b"abc");
        assert_eq!(&frame[4..6], &MSG_CHUNK.to_be_bytes()[..]);
        assert_eq!(&frame[6..10], &3u32.to_be_bytes()[..]);
    }

    #[test]
    fn decode_rejects_bad_magic_and_truncation() {
        let mut frame = encode(MSG_CHUNK, b"abc");
        frame[0] = b'X';
        assert!(decode(&frame).is_err());

        let frame = encode(MSG_CHUNK, b"abc");
        assert!(decode(&frame[..frame.len() - 1]).is_err());
        assert!(decode(&frame[..5]).is_err());
        assert!(decode(b"").is_err());
    }

    #[tokio::test]
    async fn generate_request_streams_chunks_then_done() {
        use tokio::sync::mpsc;

        struct Gen;
        impl TextGenerator for Gen {
            fn model_name(&self) -> &str {
                "gen"
            }
            fn generate_stream(
                &self,
                _prompt: String,
                _params: GenParams,
            ) -> Result<UnboundedReceiver<StreamEvent>> {
                let (tx, rx) = mpsc::unbounded_channel();
                tx.send(StreamEvent {
                    text: "hi".into(),
                    finish: true,
                    tokens: 1,
                    logprob: None,
                })
                .unwrap();
                Ok(rx)
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let generator: Arc<dyn TextGenerator> = Arc::new(Gen);
        let server = tokio::spawn(serve_listener(listener, generator, ShutdownSignal::new()));

        let mut client = TcpStream::connect(addr).await.unwrap();
        let request = br#"{"prompt":"hello"}"#;
        client
            .write_all(&encode(MSG_GENERATE_REQ, request))
            .await
            .unwrap();

        let (kind, chunk) = read_frame(&mut client).await.unwrap().unwrap();
        assert_eq!(kind, MSG_CHUNK);
        let chunk: serde_json::Value = serde_json::from_slice(&chunk).unwrap();
        assert_eq!(chunk["text"], "hi");

        let (kind, done) = read_frame(&mut client).await.unwrap().unwrap();
        assert_eq!(kind, MSG_DONE);
        let done: serde_json::Value = serde_json::from_slice(&done).unwrap();
        assert_eq!(done["tokens"], 1);

        server.abort();
    }
}
