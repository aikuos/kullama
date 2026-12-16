//! Phone PWA pairing URLs & terminal QR card rendering.
//!
//! Uses a URL fragment (`#token=...`) so the bearer token is parsed client-side
//! by the Phone PWA and never transmitted in HTTP query strings or proxy logs.

use std::io::IsTerminal;

use crate::qr;

/// Build a phone-ready PWA URL that auto-pairs on scan without leaking the token
/// into server/proxy query logs.
pub fn build_pairing_url(base_url: &str, token: Option<&str>) -> String {
    let base = base_url.trim_end_matches('/');
    match token {
        Some(t) if !t.is_empty() => format!("{base}/ui#token={t}"),
        _ => format!("{base}/ui"),
    }
}

/// Format a printable terminal card with the URL and scannable QR code.
pub fn format_pairing_card(mode_label: &str, base_url: &str, token: Option<&str>) -> String {
    let url = build_pairing_url(base_url, token);
    let ansi = std::io::stdout().is_terminal();
    let qr_block = qr::render(&url, ansi).unwrap_or_else(|e| format!("(QR unavailable: {e})\n"));
    let mut s = String::new();
    s.push_str("\n┌──────────────────────────────────────────────────────────────┐\n");
    s.push_str(&format!("│ kullama Phone Pairing ({mode_label})\n"));
    s.push_str(&format!("│ Public URL : {base_url}/ui\n"));
    s.push_str("│ Auth       : Bearer token embedded in QR fragment (#token=…)\n");
    s.push_str("└──────────────────────────────────────────────────────────────┘\n");
    s.push_str(&qr_block);
    s.push_str("Scan with your phone camera -> opens kullama PWA & auto-pairs.\n");
    s
}
