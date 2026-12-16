//! Default remote transport: Cloudflare Tunnel (`cloudflared`).
//!
//! Supports:
//! - **Quick Tunnel** (default, zero Cloudflare account needed):
//!   `cloudflared tunnel --url http://127.0.0.1:<port> --no-autoupdate`
//!   Automatically extracts the assigned `https://*.trycloudflare.com` URL.
//! - **Named Persistent Tunnel** (e.g. `llm.example.com`):
//!   `cloudflared tunnel run --token <token>`

use std::process::Stdio;
use std::time::Duration;

use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::oneshot;
use tracing::{info, warn};

use crate::pairing::build_pairing_url;
use crate::{ActiveTunnel, Result, TunnelError, TunnelInfo, TunnelKind};

#[derive(Debug, Clone, Default)]
pub struct CloudflareConfig {
    /// Optional Cloudflare tunnel token for a named persistent tunnel (e.g. `llm.example.com`).
    /// When `None`, launches a zero-config Quick Tunnel (`*.trycloudflare.com`).
    pub tunnel_token: Option<String>,
    /// Public hostname associated with `tunnel_token` (e.g. `https://llm.example.com`).
    pub hostname: Option<String>,
    /// Path to `cloudflared` binary (defaults to searching `PATH`).
    pub binary: Option<String>,
}

/// Check whether `cloudflared` is available on the host.
pub fn find_cloudflared(override_bin: Option<&str>) -> Option<String> {
    if let Some(b) = override_bin {
        return Some(b.to_string());
    }
    for candidate in [
        "cloudflared",
        "/run/current-system/sw/bin/cloudflared",
        "/usr/local/bin/cloudflared",
    ] {
        if std::process::Command::new(candidate)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok()
        {
            return Some(candidate.to_string());
        }
    }
    None
}

pub async fn start_cloudflare_tunnel(
    local_port: u16,
    bearer_token: Option<&str>,
    cfg: CloudflareConfig,
) -> Result<ActiveTunnel> {
    let bin = find_cloudflared(cfg.binary.as_deref()).ok_or(TunnelError::CloudflaredMissing)?;

    let mut cmd = Command::new(&bin);
    let named_url = if let Some(tok) = cfg.tunnel_token.as_deref() {
        cmd.arg("tunnel")
            .arg("--no-autoupdate")
            .arg("run")
            .arg("--token")
            .arg(tok);
        let host = cfg
            .hostname
            .clone()
            .unwrap_or_else(|| format!("http://127.0.0.1:{local_port}"));
        Some(
            if host.starts_with("http://") || host.starts_with("https://") {
                host
            } else {
                format!("https://{host}")
            },
        )
    } else {
        cmd.arg("tunnel")
            .arg("--no-autoupdate")
            .arg("--url")
            .arg(format!("http://127.0.0.1:{local_port}"));
        None
    };

    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| TunnelError::Startup(format!("failed to spawn {bin}: {e}")))?;

    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| TunnelError::Startup("cloudflared stderr unavailable".into()))?;

    let (url_tx, url_rx) = oneshot::channel::<String>();
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

    tokio::spawn(async move {
        let mut reader = BufReader::new(stderr).lines();
        let mut url_tx = Some(url_tx);
        loop {
            tokio::select! {
                _ = &mut shutdown_rx => {
                    info!("shutting down cloudflared tunnel");
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    break;
                }
                line = reader.next_line() => {
                    match line {
                        Ok(Some(l)) => {
                            if let Some(found) = extract_trycloudflare_url(&l) {
                                if let Some(tx) = url_tx.take() {
                                    let _ = tx.send(found);
                                }
                            }
                        }
                        Ok(None) => {
                            warn!("cloudflared process exited");
                            break;
                        }
                        Err(e) => {
                            warn!(error = %e, "cloudflared stderr read error");
                            break;
                        }
                    }
                }
            }
        }
    });

    let public_url = if let Some(u) = named_url {
        u
    } else {
        tokio::time::timeout(Duration::from_secs(25), url_rx)
            .await
            .map_err(|_| {
                TunnelError::Startup("timed out waiting for trycloudflare.com URL".into())
            })?
            .map_err(|_| TunnelError::Startup("cloudflared exited before publishing URL".into()))?
    };

    let pairing_url = build_pairing_url(&public_url, bearer_token);
    Ok(ActiveTunnel::new(
        TunnelInfo {
            kind: TunnelKind::Cloudflare,
            public_url,
            pairing_url,
        },
        Some(shutdown_tx),
    ))
}

fn extract_trycloudflare_url(line: &str) -> Option<String> {
    let idx = line.find("https://")?;
    let tail = &line[idx..];
    let url: String = tail
        .chars()
        .take_while(|c| !c.is_whitespace() && *c != '|' && *c != '"' && *c != '\'')
        .collect();
    if url.contains(".trycloudflare.com") {
        Some(url)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_quick_tunnel_url() {
        let sample = "2026-12-16 INF |  https://copper-falcon-demo.trycloudflare.com  |";
        assert_eq!(
            extract_trycloudflare_url(sample).as_deref(),
            Some("https://copper-falcon-demo.trycloudflare.com")
        );
    }
}
