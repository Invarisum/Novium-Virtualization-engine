//! Transport abstraction for the Novium virtualization engine.
//!
//! Provides link profiles for routing decisions and real 8-byte length-
//! prefixed TCP framing for IP-capable links. Non-IP links (USB, USB-C,
//! Thunderbolt, QSFP) report that a platform bridge is required instead of
//! silently faking a transfer.

pub mod link;
pub mod manager;

#[cfg(test)]
mod tests;

pub use link::{typical, LinkKind, LinkProfile, PROFILES};
pub use manager::{LinkEndpoint, TransportManager};
