//! Terminal QR codes using Unicode half blocks (two modules per character).
//! Adapted from `mullama` (MIT License, Copyright 2024-2026 Dipankar Sarkar).

use qrcode::{Color, EcLevel, QrCode};

const ANSI_BLACK_ON_WHITE: &str = "\x1b[38;5;16;48;5;231m";
const QUIET_ZONE: usize = 2;

pub fn render(data: &str, ansi: bool) -> Result<String, String> {
    let code = QrCode::with_error_correction_level(data.as_bytes(), EcLevel::L)
        .map_err(|e| format!("QR encoding failed: {e}"))?;
    Ok(render_modules(&code.to_colors(), code.width(), ansi))
}

pub fn render_modules(colors: &[Color], width: usize, ansi: bool) -> String {
    let size = width + 2 * QUIET_ZONE;
    let dark = |x: usize, y: usize| -> bool {
        if x < QUIET_ZONE || y < QUIET_ZONE {
            return false;
        }
        let (x, y) = (x - QUIET_ZONE, y - QUIET_ZONE);
        x < width && y < width && colors[y * width + x] == Color::Dark
    };
    let mut out = String::new();
    for y in (0..size).step_by(2) {
        if ansi {
            out.push_str(ANSI_BLACK_ON_WHITE);
        }
        for x in 0..size {
            let ch = match (dark(x, y), dark(x, y + 1)) {
                (true, true) => '█',
                (true, false) => '▀',
                (false, true) => '▄',
                (false, false) => ' ',
            };
            out.push(ch);
        }
        if ansi {
            out.push_str("\x1b[0m");
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_qr_cleanly() {
        let out = render("https://demo.trycloudflare.com/ui#token=abc", false).unwrap();
        assert!(out.lines().count() > 10);
        assert!(out.contains('█'));
    }
}
