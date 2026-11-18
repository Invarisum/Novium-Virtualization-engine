//! Tests for link profile math, routing and real framed loopback transfer.

use super::*;
use std::ffi::OsString;

struct EnvGuard(Option<OsString>);

impl EnvGuard {
    fn set(key: &str, value: &str) -> Self {
        let key = key.to_string();
        let previous = std::env::var_os(&key);
        std::env::set_var(&key, value);
        Self(previous)
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        let key = "NVE_LINKS";
        match &self.0 {
            Some(value) => std::env::set_var(key, value),
            None => std::env::remove_var(key),
        }
    }
}

#[test]
fn profile_math_and_typicals() {
    assert_eq!(PROFILES.len(), 9);
    assert_eq!(typical(LinkKind::Ethernet), (10.0, 50.0));
    assert_eq!(typical(LinkKind::UsbC), (20.0, 80.0));
    assert_eq!(typical(LinkKind::Usb), (0.48, 500.0));
    assert_eq!(typical(LinkKind::Thunderbolt), (40.0, 30.0));
    assert_eq!(typical(LinkKind::Wifi), (1.5, 2000.0));
    assert_eq!(typical(LinkKind::Qsfp), (100.0, 10.0));
    assert_eq!(typical(LinkKind::Rdma), (200.0, 2.0));
    assert_eq!(typical(LinkKind::Loopback), (100.0, 1.0));
    assert_eq!(typical(LinkKind::Virtual), (1000.0, 0.0));

    let eth = LinkProfile::new(LinkKind::Ethernet, "eth0", 10.0, 50.0);
    assert_eq!(eth.mtu, 1500);
    assert!(eth.ip_based);
    // 0.05 ms latency + 1 MB serialized at 10 Gbps = 0.8 ms.
    let expected = 0.05 + (1_000_000.0 * 8.0) / (10.0 * 1e9) * 1000.0;
    assert!((eth.transfer_ms(1_000_000) - expected).abs() < 1e-9);
    assert!((eth.transfer_ms(0) - 0.05).abs() < 1e-9);

    let wifi = LinkProfile::for_kind(LinkKind::Wifi, "wlan0");
    assert!(!wifi.reliable);
    assert!(eth.score() > wifi.score());
    assert!(LinkProfile::for_kind(LinkKind::Rdma, "rdma").score() > eth.score());
}

#[test]
fn best_for_differs_by_payload_size() {
    let mut manager = TransportManager::new();
    // Low latency, modest bandwidth.
    manager.add(LinkEndpoint {
        profile: LinkProfile::new(LinkKind::Loopback, "lowlat", 1.0, 1.0),
        addr: "127.0.0.1:1".to_string(),
    });
    // High latency, high bandwidth.
    manager.add(LinkEndpoint {
        profile: LinkProfile::new(LinkKind::Loopback, "hibw", 100.0, 1000.0),
        addr: "127.0.0.1:2".to_string(),
    });

    assert_eq!(manager.best_for(16).unwrap().profile.name, "lowlat");
    assert_eq!(manager.best_for(100_000_000).unwrap().profile.name, "hibw");
    assert_eq!(manager.by_kind(LinkKind::Loopback).len(), 2);
    assert_eq!(manager.by_kind(LinkKind::Wifi).len(), 0);

    assert!(manager.remove("lowlat"));
    assert!(!manager.remove("lowlat"));
    assert_eq!(manager.best_for(16).unwrap().profile.name, "hibw");
}

#[test]
fn from_env_parses_and_falls_back() {
    {
        let _guard = EnvGuard::set(
            "NVE_LINKS",
            "ethernet=127.0.0.1:0,10,50;rdma=10.0.0.1:4791,200,2;garbage-entry",
        );
        let manager = TransportManager::from_env();
        assert_eq!(manager.links().len(), 2);
        assert_eq!(manager.links()[0].profile.kind, LinkKind::Ethernet);
        assert_eq!(manager.links()[0].profile.name, "ethernet");
        assert_eq!(manager.links()[0].addr, "127.0.0.1:0");
        assert_eq!(manager.links()[0].profile.bandwidth_gbps, 10.0);
        assert_eq!(manager.links()[0].profile.latency_us, 50.0);
        assert_eq!(manager.links()[1].profile.kind, LinkKind::Rdma);
        assert_eq!(manager.links()[1].profile.bandwidth_gbps, 200.0);
        assert_eq!(manager.by_kind(LinkKind::Rdma).len(), 1);
    }

    let _guard = EnvGuard::set("NVE_LINKS", "not-a-link-spec");
    let manager = TransportManager::from_env();
    assert_eq!(manager.links().len(), 1);
    assert_eq!(manager.links()[0].addr, "127.0.0.1:9999");
    assert_eq!(manager.links()[0].profile.kind, LinkKind::Loopback);
}

#[test]
fn loopback_roundtrip_including_large_frame() {
    let mut manager = TransportManager::new();
    let profile = LinkProfile::new(LinkKind::Loopback, "127.0.0.1:0", 100.0, 1.0);
    let (port, handle) = manager
        .serve(profile, |data| {
            let mut reply = data;
            reply.reverse();
            Ok(reply)
        })
        .expect("serve loopback");
    assert_ne!(port, 0);

    let endpoint = LinkEndpoint {
        profile: LinkProfile::for_kind(LinkKind::Loopback, "client"),
        addr: format!("127.0.0.1:{port}"),
    };

    let small = manager.send(&endpoint, b"hello transport").unwrap();
    let mut expected = b"hello transport".to_vec();
    expected.reverse();
    assert_eq!(small, expected);

    let big: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
    let reply = manager.send(&endpoint, &big).unwrap();
    assert_eq!(reply.len(), big.len());
    let mut expected_big = big.clone();
    expected_big.reverse();
    assert_eq!(reply, expected_big);

    TransportManager::shutdown(&endpoint.addr).unwrap();
    handle.join().expect("accept loop thread");
}

#[test]
fn non_ip_links_report_platform_bridge_required() {
    let usb = LinkProfile::for_kind(LinkKind::UsbC, "usb-c");
    assert!(!usb.ip_based);

    let mut manager = TransportManager::new();
    let err = manager
        .serve(usb.clone(), |data| Ok(data))
        .expect_err("serve must reject non-IP links");
    assert!(err.to_string().to_lowercase().contains("platform bridge"));

    let endpoint = LinkEndpoint {
        profile: usb,
        addr: "not-used".to_string(),
    };
    let err = manager
        .send(&endpoint, b"payload")
        .expect_err("send must reject non-IP links");
    assert!(err.to_string().to_lowercase().contains("platform bridge"));

    for kind in [LinkKind::Usb, LinkKind::Thunderbolt, LinkKind::Qsfp] {
        assert!(!LinkProfile::for_kind(kind, "bridge").ip_based);
    }
}
