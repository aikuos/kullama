//! `kullama-tunnel`: secure remote phone & desktop access without Tailscale.
//!
//! Supports three modes:
//! 1. **Cloudflare Tunnel (default remote):** `cloudflared` Quick Tunnel or named custom-domain tunnel.
//! 2. **Pure-Rust Private Tunnel:** self-hosted HMAC-SHA256 authenticated reverse TCP relay
//!    (`kullama relay` on a VPS + `kullama serve --tunnel private` behind NAT/CGNAT).
//! 3. **Offline LAN:** direct local Wi-Fi IP with bearer token and terminal QR pairing.

pub mod cloudflare;
pub mod lan;
pub mod pairing;
pub mod private_relay;
pub mod qr;
pub mod token;

use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum TunnelError {
    #[error("cloudflared binary not found in PATH (install cloudflared or use --tunnel private)")]
    CloudflaredMissing,
    #[error("tunnel failed to start: {0}")]
    Startup(String),
    #[error("relay authentication failed")]
    AuthFailed,
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, TunnelError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TunnelKind {
    None,
    Cloudflare,
    Private,
    Lan,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TunnelInfo {
    pub kind: TunnelKind,
    pub public_url: String,
    pub pairing_url: String,
}

/// Active background tunnel process/task. Dropping shuts down the tunnel cleanly.
pub struct ActiveTunnel {
    pub info: TunnelInfo,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
}

impl ActiveTunnel {
    pub fn new(info: TunnelInfo, shutdown: Option<tokio::sync::oneshot::Sender<()>>) -> Self {
        Self { info, shutdown }
    }

    pub fn shutdown(mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}

impl Drop for ActiveTunnel {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
    }
}
