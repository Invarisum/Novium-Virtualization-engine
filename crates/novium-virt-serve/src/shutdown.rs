//! Graceful-shutdown primitives and connection admission control.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use tokio::sync::watch;

/// A clonable signal that is `true` once shutdown has been requested.
///
/// Watch receivers observe changes without blocking, so the accept loop can
/// race `changed()` against `accept()` and stop promptly.
#[derive(Clone)]
pub struct ShutdownSignal {
    rx: watch::Receiver<bool>,
    tx: Arc<watch::Sender<bool>>,
}

impl ShutdownSignal {
    /// Create a fresh, not-yet-triggered signal.
    pub fn new() -> Self {
        let (tx, rx) = watch::channel(false);
        Self {
            rx,
            tx: Arc::new(tx),
        }
    }

    /// Whether shutdown has been requested.
    pub fn is_shutdown(&self) -> bool {
        *self.rx.borrow()
    }

    /// Request shutdown (idempotent).
    pub fn trigger(&self) {
        let _ = self.tx.send(true);
    }

    /// Wait for the signal value to change.
    pub async fn changed(&mut self) {
        // Ignores the error returned when the sender is dropped; in that case
        // callers can still inspect `is_shutdown()`.
        let _ = self.rx.changed().await;
    }
}

impl Default for ShutdownSignal {
    fn default() -> Self {
        Self::new()
    }
}

/// Install Unix signal handlers that trigger `sig` on Ctrl-C or SIGTERM.
#[cfg(unix)]
pub async fn install_signal_handlers(sig: ShutdownSignal) {
    use tokio::signal::unix::{signal, SignalKind};

    let mut term = match signal(SignalKind::terminate()) {
        Ok(stream) => stream,
        Err(err) => {
            tracing::warn!("failed to install SIGTERM handler: {err}");
            return;
        }
    };

    tokio::select! {
        _ = tokio::signal::ctrl_c() => {
            tracing::info!("received Ctrl-C, shutting down");
        }
        _ = term.recv() => {
            tracing::info!("received SIGTERM, shutting down");
        }
    }
    sig.trigger();
}

/// Windows has no POSIX signals. Shutdown is triggered manually instead — via
/// the `POST /shutdown` management route or by the embedding application
/// calling [`ShutdownSignal::trigger`] (e.g. from a CLI command).
#[cfg(not(unix))]
pub async fn install_signal_handlers(sig: ShutdownSignal) {
    let _ = sig;
    // Intentionally a no-op: the signal can be triggered at any time by the
    // caller, and there is no OS signal to wait for here.
}

/// RAII permit for one admitted connection. Dropping it releases the slot.
pub struct ConnectionGuard<'a> {
    inflight: &'a AtomicUsize,
}

impl Drop for ConnectionGuard<'_> {
    fn drop(&mut self) {
        self.inflight.fetch_sub(1, Ordering::Release);
    }
}

/// Try to admit one connection, failing when `max` slots are in use.
pub fn try_admit(inflight: &AtomicUsize, max: usize) -> Option<ConnectionGuard<'_>> {
    let mut current = inflight.load(Ordering::Acquire);
    loop {
        if current >= max {
            return None;
        }
        match inflight.compare_exchange_weak(
            current,
            current + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return Some(ConnectionGuard { inflight }),
            Err(observed) => current = observed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signal_triggers_and_is_cloneable() {
        let signal = ShutdownSignal::new();
        assert!(!signal.is_shutdown());
        let clone = signal.clone();
        clone.trigger();
        assert!(signal.is_shutdown());
        assert!(clone.is_shutdown());
        // Triggering twice is harmless.
        signal.trigger();
        assert!(signal.is_shutdown());
    }

    #[test]
    fn connection_guard_caps_and_releases() {
        let inflight = AtomicUsize::new(0);
        {
            let first = try_admit(&inflight, 1).expect("first slot");
            assert_eq!(inflight.load(Ordering::Relaxed), 1);
            assert!(try_admit(&inflight, 1).is_none());
            drop(first);
        }
        assert_eq!(inflight.load(Ordering::Relaxed), 0);
        assert!(try_admit(&inflight, 1).is_some());
    }
}
