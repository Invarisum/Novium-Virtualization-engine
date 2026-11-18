//! Link taxonomy and profile math for the Novium transport layer.
//!
//! A [`LinkProfile`] captures the static characteristics of a physical or
//! logical link. It is used both to drive real framed transfers (for the
//! IP-based kinds) and to make routing decisions without opening a socket.

use std::str::FromStr;

/// Media / interconnect a transport link can use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum LinkKind {
    Ethernet,
    UsbC,
    Usb,
    Thunderbolt,
    Wifi,
    Qsfp,
    Rdma,
    Loopback,
    Virtual,
}

impl std::fmt::Display for LinkKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            LinkKind::Ethernet => "ethernet",
            LinkKind::UsbC => "usbc",
            LinkKind::Usb => "usb",
            LinkKind::Thunderbolt => "thunderbolt",
            LinkKind::Wifi => "wifi",
            LinkKind::Qsfp => "qsfp",
            LinkKind::Rdma => "rdma",
            LinkKind::Loopback => "loopback",
            LinkKind::Virtual => "virtual",
        };
        f.write_str(s)
    }
}

impl FromStr for LinkKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalized = s
            .trim()
            .to_ascii_lowercase()
            .replace(|c| matches!(c, '-' | '_' | ' '), "");
        let kind = match normalized.as_str() {
            "ethernet" | "eth" => LinkKind::Ethernet,
            "usbc" | "usbtypec" => LinkKind::UsbC,
            "usb" => LinkKind::Usb,
            "thunderbolt" | "tbt" | "tb" => LinkKind::Thunderbolt,
            "wifi" | "wireless" | "80211" => LinkKind::Wifi,
            "qsfp" | "qsfp28" | "optical" => LinkKind::Qsfp,
            "rdma" | "infiniband" | "ib" => LinkKind::Rdma,
            "loopback" | "lo" | "localhost" => LinkKind::Loopback,
            "virtual" | "veth" => LinkKind::Virtual,
            other => anyhow::bail!("unknown link kind: {other}"),
        };
        Ok(kind)
    }
}

/// Static characteristics of a transport link.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LinkProfile {
    pub kind: LinkKind,
    pub name: String,
    pub bandwidth_gbps: f64,
    pub latency_us: f64,
    pub mtu: usize,
    pub reliable: bool,
    /// Whether this link can carry the 8-byte length-prefixed TCP framing
    /// implemented by the transport manager without a platform bridge.
    pub ip_based: bool,
}

impl LinkProfile {
    /// Build a profile, filling in MTU / reliability / IP capabilities from
    /// the link kind.
    pub fn new(
        kind: LinkKind,
        name: impl Into<String>,
        bandwidth_gbps: f64,
        latency_us: f64,
    ) -> Self {
        let mtu = match kind {
            LinkKind::Qsfp | LinkKind::Rdma => 9000,
            LinkKind::Loopback | LinkKind::Virtual => 65536,
            _ => 1500,
        };
        let reliable = !matches!(kind, LinkKind::Wifi);
        let ip_based = matches!(
            kind,
            LinkKind::Ethernet
                | LinkKind::Wifi
                | LinkKind::Rdma
                | LinkKind::Loopback
                | LinkKind::Virtual
        );
        Self {
            kind,
            name: name.into(),
            bandwidth_gbps,
            latency_us,
            mtu,
            reliable,
            ip_based,
        }
    }

    /// Build a profile using the [`typical`] bandwidth / latency for `kind`.
    pub fn for_kind(kind: LinkKind, name: impl Into<String>) -> Self {
        let (bandwidth_gbps, latency_us) = typical(kind);
        Self::new(kind, name, bandwidth_gbps, latency_us)
    }

    /// Estimated one-way transfer time in milliseconds: fixed latency plus
    /// serialization time at the link's bandwidth.
    pub fn transfer_ms(&self, bytes: u64) -> f64 {
        let latency_ms = self.latency_us.max(0.0) / 1000.0;
        let bandwidth = self.bandwidth_gbps.max(f64::MIN_POSITIVE);
        let serialization_ms = (bytes as f64 * 8.0) / (bandwidth * 1_000_000_000.0) * 1000.0;
        latency_ms + serialization_ms
    }

    /// Heuristic quality score; higher is better (more bandwidth, less
    /// latency).
    pub fn score(&self) -> f64 {
        self.bandwidth_gbps.max(0.0) / (self.latency_us.max(0.0) + 1.0)
    }
}

/// Every supported link kind, in a stable order.
pub const PROFILES: &[LinkKind] = &[
    LinkKind::Ethernet,
    LinkKind::UsbC,
    LinkKind::Usb,
    LinkKind::Thunderbolt,
    LinkKind::Wifi,
    LinkKind::Qsfp,
    LinkKind::Rdma,
    LinkKind::Loopback,
    LinkKind::Virtual,
];

/// Typical `(bandwidth_gbps, latency_us)` for a link kind.
pub fn typical(kind: LinkKind) -> (f64, f64) {
    match kind {
        LinkKind::Ethernet => (10.0, 50.0),
        LinkKind::UsbC => (20.0, 80.0),
        LinkKind::Usb => (0.48, 500.0),
        LinkKind::Thunderbolt => (40.0, 30.0),
        LinkKind::Wifi => (1.5, 2000.0),
        LinkKind::Qsfp => (100.0, 10.0),
        LinkKind::Rdma => (200.0, 2.0),
        LinkKind::Loopback => (100.0, 1.0),
        LinkKind::Virtual => (1000.0, 0.0),
    }
}
