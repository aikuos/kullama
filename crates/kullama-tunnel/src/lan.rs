//! Offline LAN IP discovery for local Wi-Fi phone pairing (no internet or Tailscale).

use std::net::{IpAddr, Ipv4Addr};

use crate::pairing::build_pairing_url;
use crate::{ActiveTunnel, TunnelInfo, TunnelKind};

pub fn detect_lan_ipv4s() -> Vec<(String, Ipv4Addr)> {
    let Ok(ifaces) = if_addrs::get_if_addrs() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for iface in ifaces {
        if iface.is_loopback() {
            continue;
        }
        if let IpAddr::V4(ip) = iface.ip() {
            // Skip link-local 169.254.x.x and docker bridge interfaces if better LAN exists.
            if ip.is_link_local() {
                continue;
            }
            out.push((iface.name, ip));
        }
    }
    // Prefer RFC1918 LAN addresses over container virtual bridges.
    out.sort_by_key(|(name, ip)| {
        let is_virtual = name.starts_with("docker")
            || name.starts_with("br-")
            || name.starts_with("veth")
            || name.starts_with("virbr");
        (is_virtual, !ip.is_private())
    });
    out
}

pub fn lan_tunnel_info(port: u16, bearer_token: Option<&str>) -> ActiveTunnel {
    let ip = detect_lan_ipv4s()
        .first()
        .map(|(_, ip)| ip.to_string())
        .unwrap_or_else(|| "127.0.0.1".to_string());
    let public_url = format!("http://{ip}:{port}");
    let pairing_url = build_pairing_url(&public_url, bearer_token);
    ActiveTunnel::new(
        TunnelInfo {
            kind: TunnelKind::Lan,
            public_url,
            pairing_url,
        },
        None,
    )
}
