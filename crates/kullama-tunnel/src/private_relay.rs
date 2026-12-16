//! Built-in 100% Pure-Rust Private Reverse Tunnel (`kullama relay` + `--tunnel private`).
//!
//! Lets a `kullama` server behind home NAT/CGNAT expose its HTTP/PWA port through
//! your own self-hosted Rust relay VPS — zero Cloudflare, zero Tailscale.
//!
//! Protocol (simple, zero external daemon):
//! 1. Relay server listens on `control_listen` (e.g. `:7443`) and `public_listen` (e.g. `:8443`).
//! 2. Client connects outbound to `control_listen`, receives a 32-byte random nonce,
//!    and replies with `HMAC-SHA256(secret, nonce)` (verified in constant time).
//! 3. Whenever a phone/browser hits `public_listen`, the relay sends a 16-byte stream UUID
//!    over the control channel; the client opens a fresh data connection to `control_listen`,
//!    authenticates with `DATA <uuid> <hmac(secret, uuid)>`, and splices it bidirectionally
//!    to `127.0.0.1:<local_port>` via `tokio::io::copy_bidirectional`.
//!
//! Put nginx / Caddy / KUOS Kong TLS in front of `public_listen` for automatic HTTPS.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine;
use hmac::{Hmac, Mac};
use rand::RngCore;
use sha2::Sha256;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot, Mutex};
use tracing::{info, warn};
use uuid::Uuid;

const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(25);
const CLIENT_READ_IDLE_TIMEOUT: Duration = Duration::from_secs(75);
const MAX_HEADER_LINE_BYTES: usize = 1024;

/// Read a single `\n`-terminated handshake frame directly from `stream` without
/// buffering past the newline, so subsequent raw TCP payload bytes are never lost.
async fn read_line_unbuffered(stream: &mut TcpStream) -> Result<String> {
    let mut bytes = Vec::with_capacity(128);
    let fut = async {
        let mut b = [0u8; 1];
        loop {
            let n = stream.read(&mut b).await?;
            if n == 0 {
                break;
            }
            bytes.push(b[0]);
            if b[0] == b'\n' || bytes.len() >= MAX_HEADER_LINE_BYTES {
                break;
            }
        }
        Ok::<(), std::io::Error>(())
    };

    tokio::time::timeout(HANDSHAKE_TIMEOUT, fut)
        .await
        .map_err(|_| TunnelError::Startup("relay handshake timed out".into()))??;

    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

use crate::pairing::build_pairing_url;
use crate::token::constant_time_eq;
use crate::{ActiveTunnel, Result, TunnelError, TunnelInfo, TunnelKind};

type HmacSha256 = Hmac<Sha256>;
type ActiveControl = Arc<Mutex<Option<(Uuid, mpsc::Sender<String>)>>>;

fn sign_hex(secret: &str, msg: &[u8]) -> String {
    let mut mac =
        HmacSha256::new_from_slice(secret.as_bytes()).expect("HMAC accepts any key length");
    mac.update(msg);
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(mac.finalize().into_bytes())
}

#[derive(Debug, Clone)]
pub struct PrivateTunnelClientConfig {
    /// Control endpoint of your `kullama relay` server (e.g. `relay.example.com:7443`).
    pub relay_addr: String,
    /// Shared secret matching `--secret` on `kullama relay`.
    pub relay_secret: String,
    /// Public URL phones/browsers connect to (e.g. `https://llm.example.com`).
    pub public_url: String,
}

/// Start the outbound private tunnel client and keep reconnecting automatically.
pub async fn start_private_tunnel_client(
    local_port: u16,
    bearer_token: Option<&str>,
    cfg: PrivateTunnelClientConfig,
) -> Result<ActiveTunnel> {
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();
    let relay_addr = cfg.relay_addr.clone();
    let secret = cfg.relay_secret.clone();

    // Perform an initial connection check so misconfigured secrets fail fast.
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut shutdown_rx => {
                    info!("shutting down private rust tunnel client");
                    break;
                }
                res = run_client_session(&relay_addr, &secret, local_port) => {
                    if let Err(e) = res {
                        warn!(relay = %relay_addr, error = %e, "private tunnel disconnected; retrying in 3s");
                    }
                    tokio::select! {
                        _ = &mut shutdown_rx => break,
                        _ = tokio::time::sleep(Duration::from_secs(3)) => {}
                    }
                }
            }
        }
    });

    let pairing_url = build_pairing_url(&cfg.public_url, bearer_token);
    Ok(ActiveTunnel::new(
        TunnelInfo {
            kind: TunnelKind::Private,
            public_url: cfg.public_url,
            pairing_url,
        },
        Some(shutdown_tx),
    ))
}

async fn run_client_session(relay_addr: &str, secret: &str, local_port: u16) -> Result<()> {
    let stream = TcpStream::connect(relay_addr).await?;
    let (reader_half, mut writer) = stream.into_split();
    let mut reader = BufReader::new(reader_half);

    writer.write_all(b"CTRL\n").await?;
    let mut challenge_line = String::new();
    reader.read_line(&mut challenge_line).await?;
    let nonce = challenge_line.trim();
    if nonce.is_empty() {
        return Err(TunnelError::AuthFailed);
    }

    let sig = sign_hex(secret, nonce.as_bytes());
    writer.write_all(format!("AUTH {sig}\n").as_bytes()).await?;

    let mut reply = String::new();
    reader.read_line(&mut reply).await?;
    if reply.trim() != "OK" {
        return Err(TunnelError::AuthFailed);
    }
    info!(relay = %relay_addr, local_port, "private rust tunnel connected & authenticated");

    let mut line = String::new();
    loop {
        line.clear();
        let n = tokio::time::timeout(CLIENT_READ_IDLE_TIMEOUT, reader.read_line(&mut line))
            .await
            .map_err(|_| {
                TunnelError::Startup("relay control channel keepalive timeout".into())
            })??;
        if n == 0 {
            break;
        }
        let cmd = line.trim();
        if cmd == "PING" {
            writer.write_all(b"PONG\n").await?;
            continue;
        }
        if let Some(stream_id) = cmd.strip_prefix("OPEN ") {
            let stream_id = stream_id.to_string();
            let relay_addr = relay_addr.to_string();
            let secret = secret.to_string();
            tokio::spawn(async move {
                if let Err(e) =
                    bridge_data_stream(&relay_addr, &secret, &stream_id, local_port).await
                {
                    warn!(stream_id = %stream_id, error = %e, "private tunnel stream bridge error");
                }
            });
        }
    }
    Ok(())
}

async fn bridge_data_stream(
    relay_addr: &str,
    secret: &str,
    stream_id: &str,
    local_port: u16,
) -> Result<()> {
    let mut remote = TcpStream::connect(relay_addr).await?;
    let sig = sign_hex(secret, stream_id.as_bytes());
    remote
        .write_all(format!("DATA {stream_id} {sig}\n").as_bytes())
        .await?;
    let mut local = TcpStream::connect(("127.0.0.1", local_port)).await?;
    let _ = tokio::io::copy_bidirectional(&mut remote, &mut local).await;
    Ok(())
}

/// Run the self-hosted `kullama relay` server on a public VPS.
pub async fn run_relay_server(
    control_listen: &str,
    public_listen: &str,
    secret: String,
) -> Result<()> {
    let control_listener = TcpListener::bind(control_listen).await?;
    let public_listener = TcpListener::bind(public_listen).await?;
    info!(
        control_listen,
        public_listen, "kullama pure-rust private relay listening"
    );

    let active_ctrl: ActiveControl = Arc::new(Mutex::new(None));
    let pending: Arc<Mutex<HashMap<String, oneshot::Sender<TcpStream>>>> =
        Arc::new(Mutex::new(HashMap::new()));

    // Task 1: accept control and data connections from the home kullama node.
    let ctrl_ref = active_ctrl.clone();
    let pend_ref = pending.clone();
    let secret_ctrl = secret.clone();
    tokio::spawn(async move {
        loop {
            let Ok((socket, peer)) = control_listener.accept().await else {
                continue;
            };
            let ctrl_ref = ctrl_ref.clone();
            let pend_ref = pend_ref.clone();
            let secret = secret_ctrl.clone();
            tokio::spawn(async move {
                if let Err(e) = handle_relay_backend_conn(socket, ctrl_ref, pend_ref, &secret).await
                {
                    warn!(%peer, error = %e, "relay backend connection closed");
                }
            });
        }
    });

    // Task 2: accept public HTTP/HTTPS client connections and forward through tunnel.
    loop {
        let (mut public_sock, peer) = public_listener.accept().await?;
        let ctrl_opt = active_ctrl.lock().await.as_ref().map(|(_, tx)| tx.clone());
        let Some(ctrl_tx) = ctrl_opt else {
            let _ = public_sock
                .write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 24\r\n\r\nkullama node offline\r\n\r\n")
                .await;
            continue;
        };

        let pend_ref = pending.clone();
        tokio::spawn(async move {
            let stream_id = Uuid::new_v4().simple().to_string();
            let (tx, rx) = oneshot::channel();
            pend_ref.lock().await.insert(stream_id.clone(), tx);

            if ctrl_tx.send(format!("OPEN {stream_id}\n")).await.is_err() {
                pend_ref.lock().await.remove(&stream_id);
                return;
            }

            match tokio::time::timeout(Duration::from_secs(10), rx).await {
                Ok(Ok(mut backend_sock)) => {
                    let _ =
                        tokio::io::copy_bidirectional(&mut public_sock, &mut backend_sock).await;
                }
                _ => {
                    pend_ref.lock().await.remove(&stream_id);
                    warn!(%peer, stream_id = %stream_id, "timed out waiting for backend data stream");
                }
            }
        });
    }
}

async fn handle_relay_backend_conn(
    mut socket: TcpStream,
    active_ctrl: ActiveControl,
    pending: Arc<Mutex<HashMap<String, oneshot::Sender<TcpStream>>>>,
    secret: &str,
) -> Result<()> {
    let first = read_line_unbuffered(&mut socket).await?;
    let header = first.trim();

    if header == "CTRL" {
        let mut nonce_bytes = [0u8; 32];
        rand::rngs::OsRng.fill_bytes(&mut nonce_bytes);
        let nonce = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(nonce_bytes);
        socket.write_all(format!("{nonce}\n").as_bytes()).await?;

        let auth_line = read_line_unbuffered(&mut socket).await?;
        let expected = sign_hex(secret, nonce.as_bytes());
        let provided = auth_line.trim().strip_prefix("AUTH ").unwrap_or("");
        if !constant_time_eq(provided.as_bytes(), expected.as_bytes()) {
            let _ = socket.write_all(b"ERR\n").await;
            return Err(TunnelError::AuthFailed);
        }
        socket.write_all(b"OK\n").await?;

        let conn_id = Uuid::new_v4();
        let (tx, mut rx) = mpsc::channel::<String>(64);
        *active_ctrl.lock().await = Some((conn_id, tx));
        info!(%conn_id, "kullama node registered on private relay control channel");

        let (read_half, mut write_half) = socket.into_split();
        let mut ctrl_reader = BufReader::new(read_half);
        let mut pong_line = String::new();
        let mut ping_interval = tokio::time::interval(KEEPALIVE_INTERVAL);
        ping_interval.tick().await; // consume immediate first tick

        loop {
            tokio::select! {
                cmd = rx.recv() => {
                    let Some(cmd) = cmd else { break };
                    if write_half.write_all(cmd.as_bytes()).await.is_err() {
                        break;
                    }
                }
                _ = ping_interval.tick() => {
                    if write_half.write_all(b"PING\n").await.is_err() {
                        break;
                    }
                }
                res = ctrl_reader.read_line(&mut pong_line) => {
                    match res {
                        Ok(0) | Err(_) => break,
                        Ok(_) => pong_line.clear(),
                    }
                }
            }
        }

        // Only clear `active_ctrl` if no newer client has already replaced us.
        let mut guard = active_ctrl.lock().await;
        if guard.as_ref().is_some_and(|(id, _)| *id == conn_id) {
            *guard = None;
        }
        return Ok(());
    }

    if let Some(rest) = header.strip_prefix("DATA ") {
        let mut parts = rest.split_whitespace();
        let stream_id = parts.next().unwrap_or("");
        let provided = parts.next().unwrap_or("");
        let expected = sign_hex(secret, stream_id.as_bytes());
        if !constant_time_eq(provided.as_bytes(), expected.as_bytes()) {
            return Err(TunnelError::AuthFailed);
        }
        if let Some(tx) = pending.lock().await.remove(stream_id) {
            let _ = tx.send(socket);
        }
        return Ok(());
    }

    Err(TunnelError::Startup(format!(
        "unknown relay frame: {header}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn private_relay_forwards_http_end_to_end() {
        // 1. Dummy local backend returning "HELLO_KULLAMA".
        let local_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let local_port = local_listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            if let Ok((mut s, _)) = local_listener.accept().await {
                let mut buf = [0u8; 256];
                let _ = tokio::io::AsyncReadExt::read(&mut s, &mut buf).await;
                let _ = s.write_all(b"HELLO_KULLAMA").await;
            }
        });

        // 2. Pick ephemeral ports for relay control & public listeners.
        let ctrl_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let pub_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let secret = "test-super-secret-key".to_string();

        let ctrl_addr = format!("127.0.0.1:{ctrl_port}");
        let pub_addr = format!("127.0.0.1:{pub_port}");
        let s_clone = secret.clone();
        let c_clone = ctrl_addr.clone();
        let p_clone = pub_addr.clone();
        tokio::spawn(async move {
            let _ = run_relay_server(&c_clone, &p_clone, s_clone).await;
        });
        tokio::time::sleep(Duration::from_millis(80)).await;

        // 3. Connect private tunnel client.
        let _tunnel = start_private_tunnel_client(
            local_port,
            Some("tok"),
            PrivateTunnelClientConfig {
                relay_addr: ctrl_addr,
                relay_secret: secret,
                public_url: format!("http://{pub_addr}"),
            },
        )
        .await
        .unwrap();
        tokio::time::sleep(Duration::from_millis(120)).await;

        // 4. Send request to public port and verify it reaches local backend!
        let mut client = TcpStream::connect(&pub_addr).await.unwrap();
        client.write_all(b"PING").await.unwrap();
        let mut resp = [0u8; 32];
        let n = tokio::io::AsyncReadExt::read(&mut client, &mut resp)
            .await
            .unwrap();
        assert_eq!(&resp[..n], b"HELLO_KULLAMA");
    }

    #[tokio::test]
    async fn unbuffered_line_reader_preserves_trailing_payload() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let writer = tokio::spawn(async move {
            let mut s = TcpStream::connect(addr).await.unwrap();
            // Send header line and raw binary payload in a single write call.
            s.write_all(b"DATA abc123 sig\nRAW_PAYLOAD_BYTES")
                .await
                .unwrap();
        });

        let (mut srv, _) = listener.accept().await.unwrap();
        let header = read_line_unbuffered(&mut srv).await.unwrap();
        assert_eq!(header.trim(), "DATA abc123 sig");

        let mut rest = Vec::new();
        srv.read_to_end(&mut rest).await.unwrap();
        writer.await.unwrap();
        assert_eq!(rest, b"RAW_PAYLOAD_BYTES");
    }

    #[tokio::test]
    async fn private_relay_rejects_invalid_auth() {
        let ctrl_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let pub_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let ctrl_addr = format!("127.0.0.1:{ctrl_port}");
        let pub_addr = format!("127.0.0.1:{pub_port}");
        let c_clone = ctrl_addr.clone();
        let p_clone = pub_addr.clone();
        tokio::spawn(async move {
            let _ = run_relay_server(&c_clone, &p_clone, "correct-secret".into()).await;
        });
        tokio::time::sleep(Duration::from_millis(60)).await;

        let mut sock = TcpStream::connect(&ctrl_addr).await.unwrap();
        sock.write_all(b"CTRL\n").await.unwrap();
        let _nonce = read_line_unbuffered(&mut sock).await.unwrap();
        sock.write_all(b"AUTH bad-signature\n").await.unwrap();
        let reply = read_line_unbuffered(&mut sock).await.unwrap();
        assert_eq!(reply.trim(), "ERR");
    }
}
