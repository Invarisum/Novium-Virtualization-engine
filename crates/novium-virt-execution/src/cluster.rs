//! Cross-node cluster session for the execution engine.
//!
//! A [`ClusterSession`] mounts the RDMA crate's collective-operation handler on
//! this rank's endpoint so that tensor-parallel collectives (all-reduce /
//! all-gather) can run from *inside* the inference graph rather than as
//! standalone transport demos.
//!
//! # Environment
//!
//! * `NVE_PEERS` — comma-separated `host:port` list of all ranks. The index of
//!   a rank in this list is its collective rank.
//! * `NVE_RANK` — this process's rank (defaults to `0`).
//! * `NVE_RDMA_ENDPOINT` — the address this rank should listen on. Defaults to
//!   `NVE_PEERS[NVE_RANK]`.
//!
//! # Note
//!
//! The coordinator state used by the collectives is single-use per rank: a
//! session is intended for one collective round (one inference step's matmul).
//! Create a fresh session for subsequent, independent collective rounds.

use anyhow::Result;
use novium_virt_rdma::collectives::CollState;
use novium_virt_rdma::serve_tcp;
use std::sync::Arc;
use std::thread::JoinHandle;

/// Static description of this rank's place in the cluster.
#[derive(Debug, Clone)]
pub struct ClusterConfig {
    /// All peers, indexed by collective rank. `peers[rank]` is this rank.
    pub peers: Vec<String>,
    /// This process's rank (index into `peers`).
    pub rank: usize,
    /// Address this rank listens on for collective requests.
    pub endpoint: String,
}

impl ClusterConfig {
    /// Build a configuration from the environment (see the module docs).
    pub fn from_env() -> Self {
        let peers: Vec<String> = std::env::var("NVE_PEERS")
            .unwrap_or_default()
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect();

        let rank: usize = std::env::var("NVE_RANK")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0);

        let endpoint = std::env::var("NVE_RDMA_ENDPOINT")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .or_else(|| peers.get(rank).cloned())
            .unwrap_or_default();

        Self {
            peers,
            rank,
            endpoint,
        }
    }
}

/// Whether distributed/cluster mode is requested via the environment.
///
/// Returns `true` when `NVE_PEERS` lists at least one peer or
/// `NVE_RDMA_ENDPOINT` is set to a non-empty value.
pub fn is_enabled() -> bool {
    let peers_set = std::env::var("NVE_PEERS")
        .map(|v| v.split(',').any(|p| !p.trim().is_empty()))
        .unwrap_or(false);
    let endpoint_set = std::env::var("NVE_RDMA_ENDPOINT")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false);
    peers_set || endpoint_set
}

/// A live collective server for this rank.
///
/// Keeping the value alive keeps the accept-loop thread (and therefore the
/// listening socket) running for the duration of the collective.
pub struct ClusterSession {
    pub config: ClusterConfig,
    /// Accept-loop thread for the mounted collective handler. The leading
    /// underscore marks it as a resource we intentionally keep but never read.
    _server: Option<JoinHandle<()>>,
}

impl ClusterSession {
    /// Build a session without mounting a server. Useful for tests or for ranks
    /// that share an externally managed collective coordinator.
    pub fn without_server(config: ClusterConfig) -> Self {
        Self {
            config,
            _server: None,
        }
    }

    /// Mount a collective handler on `config.endpoint` and return the session.
    ///
    /// When there are zero or one peers there is nobody to exchange messages
    /// with, so no server is started and collectives degrade to an identity
    /// operation (see `matmul_distributed`).
    pub fn start(config: ClusterConfig) -> Result<Self> {
        if config.peers.len() <= 1 {
            return Ok(Self {
                config,
                _server: None,
            });
        }

        let state = Arc::new(CollState::new(config.peers.len()));
        let (_port, server) = serve_tcp(&config.endpoint, CollState::handler(state))?;
        Ok(Self {
            config,
            _server: Some(server),
        })
    }

    /// Stop this session.
    ///
    /// Dropping the `JoinHandle` detaches the accept-loop thread rather than
    /// joining it: the loop blocks in `accept()` and has no shutdown signal, so
    /// joining would hang. The listening socket is owned by that thread and is
    /// released on process exit. For a clean shutdown of a long-lived process,
    /// prefer letting the OS reclaim the socket at exit.
    pub fn stop(self) {
        // Consuming `self` drops `_server` (detaching the thread). See docs.
    }
}
