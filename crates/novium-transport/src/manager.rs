//! Transport manager: link registry, routing decisions and real framed TCP
//! transfer for IP-capable links.

use crate::link::{LinkKind, LinkProfile};
use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

/// Maximum accepted frame length (1 GiB); guards against bogus length prefixes.
const MAX_FRAME: u64 = 1 << 30;
/// Reserved length prefix used to ask a `serve` loop to shut down.
const SHUTDOWN_FRAME: u64 = u64::MAX;
const IO_TIMEOUT: Duration = Duration::from_secs(30);

/// A registered link plus the address used to reach it.
#[derive(Debug, Clone)]
pub struct LinkEndpoint {
    pub profile: LinkProfile,
    pub addr: String,
}

/// Registry of available links and entry point for framed transfers.
#[derive(Debug, Default)]
pub struct TransportManager {
    links: Vec<LinkEndpoint>,
}

impl TransportManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, link: LinkEndpoint) {
        self.links.push(link);
    }

    pub fn links(&self) -> &[LinkEndpoint] {
        &self.links
    }

    /// Link with the lowest estimated transfer time for `bytes`.
    pub fn best_for(&self, bytes: u64) -> Option<&LinkEndpoint> {
        self.links.iter().min_by(|a, b| {
            let ta = a.profile.transfer_ms(bytes);
            let tb = b.profile.transfer_ms(bytes);
            ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
        })
    }

    pub fn by_kind(&self, kind: LinkKind) -> Vec<&LinkEndpoint> {
        self.links
            .iter()
            .filter(|l| l.profile.kind == kind)
            .collect()
    }

    /// Remove all links whose profile name matches `name`. Returns `true`
    /// when at least one link was removed.
    pub fn remove(&mut self, name: &str) -> bool {
        let before = self.links.len();
        self.links.retain(|l| l.profile.name != name);
        before != self.links.len()
    }

    /// Start a framed responder on an IP-based link.
    ///
    /// The bind address is taken from `profile.name` when that string is a
    /// socket address (e.g. `127.0.0.1:0`), otherwise from a previously
    /// registered endpoint with the same profile name, otherwise
    /// `127.0.0.1:0`. Each frame is an 8-byte little-endian length followed by
    /// that many payload bytes; the handler's result is framed the same way.
    /// Non-IP links deliberately fail instead of pretending to work.
    pub fn serve(
        &mut self,
        profile: LinkProfile,
        handler: impl Fn(Vec<u8>) -> Result<Vec<u8>> + Send + Sync + 'static,
    ) -> Result<(u16, std::thread::JoinHandle<()>)> {
        if !profile.ip_based {
            bail!(
                "link kind '{}' requires a platform bridge for framed transfer; no IP transport available",
                profile.kind
            );
        }

        let bind_addr = self.bind_addr(&profile);
        let listener = TcpListener::bind(&bind_addr)
            .with_context(|| format!("bind transport listener on {bind_addr}"))?;
        let local = listener.local_addr()?;
        let port = local.port();
        let local_string = local.to_string();

        // Keep the registry in sync so callers can discover the real port
        // when port 0 was requested.
        if let Some(endpoint) = self
            .links
            .iter_mut()
            .find(|l| l.profile.name == profile.name || l.addr == bind_addr)
        {
            endpoint.addr = local_string;
            endpoint.profile = profile.clone();
        }

        let handler: Arc<dyn Fn(Vec<u8>) -> Result<Vec<u8>> + Send + Sync> = Arc::new(handler);
        let thread_name = format!("nve-transport-{}", profile.name);
        let handle = std::thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                for stream in listener.incoming() {
                    match stream {
                        Ok(stream) => {
                            if !handle_client(stream, handler.clone()) {
                                break;
                            }
                        }
                        Err(err) => {
                            tracing::warn!(error = %err, "transport accept failed");
                        }
                    }
                }
                tracing::debug!("transport accept loop stopped");
            })
            .context("spawn transport accept loop")?;

        Ok((port, handle))
    }

    /// Send one framed request to `endpoint` and return the framed reply.
    pub fn send(&self, endpoint: &LinkEndpoint, data: &[u8]) -> Result<Vec<u8>> {
        if !endpoint.profile.ip_based {
            bail!(
                "link kind '{}' requires a platform bridge for framed transfer; no IP transport available",
                endpoint.profile.kind
            );
        }
        if data.len() as u64 > MAX_FRAME {
            bail!("payload of {} bytes exceeds frame limit", data.len());
        }

        let mut stream = TcpStream::connect(&endpoint.addr)
            .with_context(|| format!("connect to transport {}", endpoint.addr))?;
        stream.set_read_timeout(Some(IO_TIMEOUT))?;
        stream.set_write_timeout(Some(IO_TIMEOUT))?;

        write_frame(&mut stream, data)?;
        let len = read_frame_len(&mut stream)?;
        if len > MAX_FRAME {
            bail!("reply frame of {len} bytes exceeds frame limit");
        }
        let mut reply = vec![0u8; len as usize];
        stream.read_exact(&mut reply)?;
        Ok(reply)
    }

    /// Ask the responder at `addr` to stop accepting (test / shutdown helper).
    pub fn shutdown(addr: &str) -> Result<()> {
        let mut stream = TcpStream::connect(addr)
            .with_context(|| format!("connect to transport {addr} for shutdown"))?;
        stream.write_all(&SHUTDOWN_FRAME.to_le_bytes())?;
        stream.flush()?;
        Ok(())
    }

    /// Build endpoints from `NVE_LINKS`:
    /// `kind=addr,bandwidth_gbps,latency_us;...`
    ///
    /// Falls back to a single loopback endpoint when the variable is unset,
    /// empty or has no valid entries.
    pub fn from_env() -> Self {
        let spec = match std::env::var("NVE_LINKS") {
            Ok(spec) => spec,
            Err(_) => return Self::loopback_default(),
        };

        let mut manager = Self::new();
        let mut name_counts: HashMap<LinkKind, usize> = HashMap::new();

        for (index, entry) in spec.split(';').enumerate() {
            let entry = entry.trim();
            if entry.is_empty() {
                continue;
            }
            let (kind_text, rest) = match entry.split_once('=') {
                Some(parts) => parts,
                None => {
                    tracing::warn!(entry, "ignoring malformed NVE_LINKS entry");
                    continue;
                }
            };
            let kind = match LinkKind::from_str(kind_text.trim()) {
                Ok(kind) => kind,
                Err(err) => {
                    tracing::warn!(entry, error = %err, "ignoring NVE_LINKS entry");
                    continue;
                }
            };
            let fields: Vec<&str> = rest.split(',').map(str::trim).collect();
            if fields.len() < 3 {
                tracing::warn!(entry, "ignoring NVE_LINKS entry: expected addr,bw,latency");
                continue;
            }
            let bandwidth_gbps = match fields[1].parse::<f64>() {
                Ok(value) => value,
                Err(err) => {
                    tracing::warn!(entry, error = %err, "invalid bandwidth in NVE_LINKS");
                    continue;
                }
            };
            let latency_us = match fields[2].parse::<f64>() {
                Ok(value) => value,
                Err(err) => {
                    tracing::warn!(entry, error = %err, "invalid latency in NVE_LINKS");
                    continue;
                }
            };

            let count = name_counts.entry(kind).or_insert(0);
            let name = if *count == 0 {
                kind.to_string()
            } else {
                format!("{kind}#{index}")
            };
            *count += 1;

            manager.add(LinkEndpoint {
                profile: LinkProfile::new(kind, name, bandwidth_gbps, latency_us),
                addr: fields[0].to_string(),
            });
        }

        if manager.links.is_empty() {
            Self::loopback_default()
        } else {
            manager
        }
    }

    fn loopback_default() -> Self {
        let mut manager = Self::new();
        manager.add(LinkEndpoint {
            profile: LinkProfile::for_kind(LinkKind::Loopback, "loopback"),
            addr: "127.0.0.1:9999".to_string(),
        });
        manager
    }

    /// Resolve a bind address from the profile name, registered endpoints, or
    /// a loopback default.
    fn bind_addr(&self, profile: &LinkProfile) -> String {
        let name = profile.name.trim();
        if name.parse::<SocketAddr>().is_ok() {
            return name.to_string();
        }
        if let Some(endpoint) = self.links.iter().find(|l| l.profile.name == profile.name) {
            return endpoint.addr.clone();
        }
        "127.0.0.1:0".to_string()
    }
}

fn read_frame_len<R: Read>(reader: &mut R) -> std::io::Result<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn write_frame<W: Write>(writer: &mut W, data: &[u8]) -> std::io::Result<()> {
    writer.write_all(&(data.len() as u64).to_le_bytes())?;
    writer.write_all(data)?;
    writer.flush()
}

/// Serve one client until EOF, error or shutdown frame. `false` means the
/// accept loop should stop; `true` means keep accepting.
fn handle_client(
    mut stream: TcpStream,
    handler: Arc<dyn Fn(Vec<u8>) -> Result<Vec<u8>> + Send + Sync>,
) -> bool {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));

    loop {
        let len = match read_frame_len(&mut stream) {
            Ok(len) => len,
            Err(err) => {
                if err.kind() != std::io::ErrorKind::UnexpectedEof {
                    tracing::debug!(error = %err, "transport frame header read ended");
                }
                return true;
            }
        };

        if len == SHUTDOWN_FRAME {
            return false;
        }
        if len > MAX_FRAME {
            tracing::warn!(len, "rejecting oversized transport frame");
            return true;
        }

        let mut payload = vec![0u8; len as usize];
        if let Err(err) = stream.read_exact(&mut payload) {
            tracing::warn!(error = %err, "transport payload read failed");
            return true;
        }

        let reply = match handler(payload) {
            Ok(reply) => reply,
            Err(err) => {
                tracing::warn!(error = %err, "transport handler failed");
                Vec::new()
            }
        };
        if let Err(err) = write_frame(&mut stream, &reply) {
            tracing::warn!(error = %err, "transport reply write failed");
            return true;
        }
    }
}
