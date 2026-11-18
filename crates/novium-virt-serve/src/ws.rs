//! Minimal RFC 6455 WebSocket support built directly on `tokio::net::TcpStream`.
//!
//! Only what the serving layer needs is implemented: the HTTP upgrade
//! handshake, text frames and the common control frames (ping/pong/close).
//! SHA-1 and Base64 are implemented here so no extra dependency is required.

use std::time::Duration;

use anyhow::{anyhow, bail, ensure, Result};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::timeout;

/// Magic GUID appended to the client key by every RFC 6455 server.
const GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const HEADER_TERM: &[u8] = b"\r\n\r\n";
const MAX_HEADER: usize = 64 * 1024;
const IO_TIMEOUT: Duration = Duration::from_secs(30);

/// Largest payload (in bytes) accepted for a single WebSocket frame (1 MiB).
pub const MAX_FRAME_SIZE: usize = 1 << 20;

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

// ---------------------------------------------------------------------------
// SHA-1 (pure std)
// ---------------------------------------------------------------------------

/// Compute the SHA-1 digest of `data`.
pub fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [
        0x6745_2301,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 80];
    for chunk in msg.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
        for (i, &word) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(word);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }

    let mut out = [0u8; 20];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Base64 (pure std)
// ---------------------------------------------------------------------------

/// Standard Base64 encoding with `=` padding.
pub fn base64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity((data.len() + 2) / 3 * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64[((n >> 18) & 0x3F) as usize] as char);
        out.push(B64[((n >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64[((n >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64[(n & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Decode standard Base64, ignoring whitespace and trailing padding.
pub fn base64_decode(input: &str) -> Result<Vec<u8>> {
    let mut values = Vec::with_capacity(input.len());
    for byte in input.bytes() {
        if byte == b'=' {
            break;
        }
        if byte.is_ascii_whitespace() {
            continue;
        }
        let pos = B64
            .iter()
            .position(|&c| c == byte)
            .ok_or_else(|| anyhow!("invalid base64 character"))?;
        values.push(pos as u8);
    }
    ensure!(values.len() % 4 != 1, "invalid base64 length");

    let mut out = Vec::with_capacity(values.len() / 4 * 3);
    let mut i = 0;
    while i + 4 <= values.len() {
        let n = ((values[i] as u32) << 18)
            | ((values[i + 1] as u32) << 12)
            | ((values[i + 2] as u32) << 6)
            | values[i + 3] as u32;
        out.push((n >> 16) as u8);
        out.push((n >> 8) as u8);
        out.push(n as u8);
        i += 4;
    }
    match values.len() - i {
        2 => {
            let n = ((values[i] as u32) << 18) | ((values[i + 1] as u32) << 12);
            out.push((n >> 16) as u8);
        }
        3 => {
            let n = ((values[i] as u32) << 18)
                | ((values[i + 1] as u32) << 12)
                | ((values[i + 2] as u32) << 6);
            out.push((n >> 16) as u8);
            out.push((n >> 8) as u8);
        }
        1 => bail!("invalid base64 length"),
        _ => {}
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Handshake
// ---------------------------------------------------------------------------

fn compute_accept(key: &str) -> Result<String> {
    ensure!(
        base64_decode(key)?.len() == 16,
        "Sec-WebSocket-Key must decode to 16 bytes"
    );
    let mut input = key.as_bytes().to_vec();
    input.extend_from_slice(GUID.as_bytes());
    Ok(base64_encode(&sha1(&input)))
}

/// Build the raw HTTP `101 Switching Protocols` response bytes for `key`.
pub fn handshake_response(key: &str) -> Result<Vec<u8>> {
    let accept = compute_accept(key)?;
    Ok(format!(
        "HTTP/1.1 101 Switching Protocols\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Accept: {}\r\n\r\n",
        accept
    )
    .into_bytes())
}

/// Read an HTTP upgrade request from `stream` and return the raw `101`
/// response bytes. The caller is responsible for writing them to the socket.
pub async fn accept_handshake(stream: &mut TcpStream) -> Result<Vec<u8>> {
    let mut buf = Vec::with_capacity(2048);
    let mut tmp = [0u8; 1024];
    let header_end = loop {
        if let Some(pos) = find_subslice(&buf, HEADER_TERM) {
            break pos + HEADER_TERM.len();
        }
        ensure!(
            buf.len() <= MAX_HEADER,
            "websocket handshake headers too large"
        );
        let n = timeout(IO_TIMEOUT, stream.read(&mut tmp)).await??;
        ensure!(n > 0, "websocket handshake closed before headers completed");
        buf.extend_from_slice(&tmp[..n]);
    };

    let text = std::str::from_utf8(&buf[..header_end])?;
    let key = parse_header(text, "sec-websocket-key")
        .ok_or_else(|| anyhow!("missing Sec-WebSocket-Key header"))?;
    handshake_response(key)
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_header<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    for line in text.split("\r\n") {
        if let Some((n, v)) = line.split_once(':') {
            if n.trim().eq_ignore_ascii_case(name) {
                return Some(v.trim());
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Frame codec
// ---------------------------------------------------------------------------

/// Build the (unmasked) text frame header for a payload of `len` bytes.
fn encode_text_header(len: usize) -> Vec<u8> {
    let mut header = Vec::with_capacity(10);
    header.push(0x81); // FIN + text opcode
    if len < 126 {
        header.push(len as u8);
    } else if len <= u16::MAX as usize {
        header.push(126);
        header.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        header.push(127);
        header.extend_from_slice(&(len as u64).to_be_bytes());
    }
    header
}

/// Send an unmasked WebSocket text frame.
pub async fn send_text(stream: &mut TcpStream, text: &str) -> Result<()> {
    let payload = text.as_bytes();
    ensure!(payload.len() <= MAX_FRAME_SIZE, "websocket frame too large");
    let header = encode_text_header(payload.len());

    let write = async {
        stream.write_all(&header).await?;
        stream.write_all(payload).await?;
        stream.flush().await
    };
    timeout(IO_TIMEOUT, write).await??;
    Ok(())
}

/// Receive one text frame, answering pings and ignoring pongs. Client frames
/// are required to be masked and are unmasked before use. Control frames never
/// surface as text.
pub async fn recv_text(stream: &mut TcpStream) -> Result<String> {
    loop {
        let (fin, opcode, masked, len, mask) = read_frame_header(stream).await?;
        ensure!(fin, "fragmented websocket frames are not supported");

        let mut payload = vec![0u8; len];
        timeout(IO_TIMEOUT, stream.read_exact(&mut payload)).await??;
        ensure!(masked, "unmasked websocket frame from client");
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte ^= mask[i % 4];
        }

        match opcode {
            0x1 => return Ok(String::from_utf8(payload)?),
            0x8 => bail!("websocket close frame received"),
            0x9 => {
                send_pong(stream, &payload).await?;
            }
            0xA => {}
            other => bail!("unsupported websocket opcode: {other:#x}"),
        }
    }
}

async fn read_frame_header(stream: &mut TcpStream) -> Result<(bool, u8, bool, usize, [u8; 4])> {
    let mut head = [0u8; 2];
    timeout(IO_TIMEOUT, stream.read_exact(&mut head)).await??;
    ensure!(head[0] & 0x70 == 0, "reserved websocket bits are set");

    let fin = head[0] & 0x80 != 0;
    let opcode = head[0] & 0x0F;
    let masked = head[1] & 0x80 != 0;
    let mut len = (head[1] & 0x7F) as usize;

    if len == 126 {
        let mut ext = [0u8; 2];
        timeout(IO_TIMEOUT, stream.read_exact(&mut ext)).await??;
        len = u16::from_be_bytes(ext) as usize;
    } else if len == 127 {
        let mut ext = [0u8; 8];
        timeout(IO_TIMEOUT, stream.read_exact(&mut ext)).await??;
        let raw = u64::from_be_bytes(ext);
        ensure!(raw <= MAX_FRAME_SIZE as u64, "websocket frame too large");
        len = raw as usize;
    }
    ensure!(len <= MAX_FRAME_SIZE, "websocket frame too large");

    let mut mask = [0u8; 4];
    if masked {
        timeout(IO_TIMEOUT, stream.read_exact(&mut mask)).await??;
    }
    Ok((fin, opcode, masked, len, mask))
}

async fn send_pong(stream: &mut TcpStream, payload: &[u8]) -> Result<()> {
    ensure!(payload.len() <= MAX_FRAME_SIZE, "pong payload too large");
    let mut frame = Vec::with_capacity(2 + payload.len());
    frame.push(0x8A); // FIN + pong opcode
    if payload.len() < 126 {
        frame.push(payload.len() as u8);
    } else {
        frame.push(126);
        frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    }
    let write = async {
        stream.write_all(&frame).await?;
        stream.write_all(payload).await
    };
    timeout(IO_TIMEOUT, write).await??;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn masked_frame(opcode: u8, payload: &[u8], mask: &[u8; 4]) -> Vec<u8> {
        let mut frame = vec![0x80 | opcode, 0x80 | payload.len() as u8];
        frame.extend_from_slice(mask);
        for (i, b) in payload.iter().enumerate() {
            frame.push(b ^ mask[i % 4]);
        }
        frame
    }

    #[test]
    fn sha1_known_vectors() {
        assert_eq!(hex(&sha1(b"")), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(
            hex(&sha1(b"abc")),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
    }

    #[test]
    fn base64_known_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"Hello"), "SGVsbG8=");
        assert_eq!(base64_decode("Zg==").unwrap().as_slice(), &b"f"[..]);
        assert_eq!(base64_decode("Zm9v").unwrap().as_slice(), &b"foo"[..]);
        assert_eq!(base64_decode("SGVsbG8=").unwrap().as_slice(), &b"Hello"[..]);
        assert!(base64_decode("not*base64").is_err());
    }

    #[test]
    fn websocket_accept_key_matches_rfc_example() {
        let key = "dGhlIHNhbXBsZSBub25jZQ==";
        assert_eq!(compute_accept(key).unwrap(), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
        let response = String::from_utf8(handshake_response(key).unwrap()).unwrap();
        assert!(response.contains("101 Switching Protocols"));
        assert!(response.contains("s3pPLMBiTxaQ9kYGzzhZRbK+xOo="));
    }

    #[test]
    fn frame_header_encodes_all_length_tiers() {
        assert_eq!(encode_text_header(5), vec![0x81, 0x05]);
        assert_eq!(encode_text_header(125), vec![0x81, 125]);
        assert_eq!(encode_text_header(126), vec![0x81, 126, 0x00, 0x7E]);
        assert_eq!(encode_text_header(300), vec![0x81, 126, 0x01, 0x2C]);
        let big = encode_text_header(70_000);
        assert_eq!(big[0], 0x81);
        assert_eq!(big[1], 127);
        assert_eq!(big.len(), 10);
        assert_eq!(u64::from_be_bytes(big[2..10].try_into().unwrap()), 70_000);
    }

    #[tokio::test]
    async fn masked_text_frame_round_trip_over_tcp() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let text = recv_text(&mut sock).await.unwrap();
            assert_eq!(text, "hello");
            send_text(&mut sock, "world").await.unwrap();
        });

        let mut client = TcpStream::connect(addr).await.unwrap();
        let mask = [9, 8, 7, 6];
        client
            .write_all(&masked_frame(0x1, b"hello", &mask))
            .await
            .unwrap();

        let mut head = [0u8; 2];
        client.read_exact(&mut head).await.unwrap();
        assert_eq!(head[0], 0x81);
        assert_eq!(head[1] & 0x7F, 5);
        let mut body = vec![0u8; 5];
        client.read_exact(&mut body).await.unwrap();
        assert_eq!(&body[..], &b"world"[..]);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn ping_is_answered_and_text_still_received() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let text = recv_text(&mut sock).await.unwrap();
            assert_eq!(text, "hello");
        });

        let mut client = TcpStream::connect(addr).await.unwrap();
        let mask = [1, 2, 3, 4];
        client
            .write_all(&masked_frame(0x9, b"ping", &mask))
            .await
            .unwrap();
        client
            .write_all(&masked_frame(0x1, b"hello", &mask))
            .await
            .unwrap();

        let mut head = [0u8; 2];
        client.read_exact(&mut head).await.unwrap();
        assert_eq!(head[0], 0x8A); // pong
        let mut body = vec![0u8; (head[1] & 0x7F) as usize];
        client.read_exact(&mut body).await.unwrap();
        assert_eq!(&body[..], &b"ping"[..]);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn accept_handshake_reads_key_from_stream() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            accept_handshake(&mut sock).await.unwrap()
        });

        let mut client = TcpStream::connect(addr).await.unwrap();
        client
            .write_all(
                b"GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n\
                  Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
            )
            .await
            .unwrap();
        let response = server.await.unwrap();
        assert!(response.starts_with(b"HTTP/1.1 101 Switching Protocols"));
    }
}
