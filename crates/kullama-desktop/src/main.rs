//! Native 120fps Desktop UI for `kullama` powered by `https://github.com/aikuos/gpui`.
//!
//! Connects to a running `kullama serve` daemon (`KULLAMA_SERVER_URL`, default
//! `http://127.0.0.1:11435`) and renders a GPU-accelerated model switcher,
//! status header (GPU / tunnel / backend), and chat feed with zero Electron/JS.

use gpui::{
    div, prelude::*, px, rgb, size, App, Application, Bounds, Context, SharedString, Window,
    WindowBounds, WindowOptions,
};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
struct ModelsResp {
    #[serde(default)]
    data: Vec<ModelRow>,
}

#[derive(Clone, Debug, Deserialize)]
struct ModelRow {
    id: String,
    #[serde(default)]
    size_bytes: u64,
}

#[derive(Clone, Debug, Deserialize)]
struct StatusResp {
    #[serde(default)]
    backend: String,
    #[serde(default)]
    discovered_count: usize,
}

struct KullamaDesktop {
    server_url: SharedString,
    status_line: SharedString,
    models: Vec<ModelRow>,
    selected_model: SharedString,
    messages: Vec<(SharedString, SharedString)>,
}

impl KullamaDesktop {
    fn new(server_url: String) -> Self {
        let client = reqwest::blocking::Client::new();
        let status_line = client
            .get(format!("{server_url}/v1/kullama/status"))
            .send()
            .ok()
            .and_then(|r| r.json::<StatusResp>().ok())
            .map(|s| format!("Connected · backend={} · {} GGUFs", s.backend, s.discovered_count))
            .unwrap_or_else(|| format!("Waiting for kullama serve at {server_url}"));

        let models = client
            .get(format!("{server_url}/v1/models"))
            .send()
            .ok()
            .and_then(|r| r.json::<ModelsResp>().ok())
            .map(|m| m.data)
            .unwrap_or_default();

        let selected_model = models
            .first()
            .map(|m| SharedString::from(m.id.clone()))
            .unwrap_or_else(|| SharedString::from("demo"));

        Self {
            server_url: SharedString::from(server_url),
            status_line: SharedString::from(status_line),
            models,
            selected_model,
            messages: vec![(
                SharedString::from("assistant"),
                SharedString::from(
                    "Welcome to kullama Desktop (aikuos/gpui · 100% Rust). Select a local GGUF model on the left or run `kullama serve --tunnel cloudflare` to pair your phone.",
                ),
            )],
        }
    }
}

impl Render for KullamaDesktop {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let sidebar_items = self.models.iter().map(|m| {
            let gb = format!("{:.1} GB", m.size_bytes as f64 / 1e9);
            let is_active = m.id == self.selected_model.as_ref();
            div()
                .px_3()
                .py_2()
                .rounded_md()
                .bg(if is_active { rgb(0x1e3a6d) } else { rgb(0x141b29) })
                .text_color(rgb(0xe6edf7))
                .text_sm()
                .child(format!("{} ({gb})", m.id))
        });

        let chat_items = self.messages.iter().map(|(role, content)| {
            let is_user = role.as_ref() == "user";
            div()
                .p_3()
                .rounded_lg()
                .bg(if is_user { rgb(0x1e3a6d) } else { rgb(0x141b29) })
                .text_color(rgb(0xe6edf7))
                .child(content.clone())
        });

        div()
            .flex()
            .size_full()
            .bg(rgb(0x0b0f17))
            .text_color(rgb(0xe6edf7))
            // Left sidebar: discovered models
            .child(
                div()
                    .w(px(280.0))
                    .h_full()
                    .bg(rgb(0x0f1522))
                    .border_r_1()
                    .border_color(rgb(0x243047))
                    .p_4()
                    .flex()
                    .flex_col()
                    .gap_2()
                    .child(
                        div()
                            .text_lg()
                            .font_weight(gpui::FontWeight::BOLD)
                            .child("kullama"),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(0x8fa2c0))
                            .child(self.server_url.clone()),
                    )
                    .child(
                        div()
                            .mt_3()
                            .text_xs()
                            .text_color(rgb(0x8fa2c0))
                            .child("AUTO-DISCOVERED GGUF MODELS"),
                    )
                    .children(sidebar_items),
            )
            // Main column: status header + chat feed
            .child(
                div()
                    .flex_1()
                    .h_full()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .px_5()
                            .py_3()
                            .bg(rgb(0x141b29))
                            .border_b_1()
                            .border_color(rgb(0x243047))
                            .flex()
                            .justify_between()
                            .child(format!("Model: {}", self.selected_model))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(0x8fa2c0))
                                    .child(self.status_line.clone()),
                            ),
                    )
                    .child(
                        div()
                            .flex_1()
                            .p_5()
                            .flex()
                            .flex_col()
                            .gap_3()
                            .children(chat_items),
                    ),
            )
    }
}

fn main() {
    let server_url = std::env::var("KULLAMA_SERVER_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:11435".to_string());

    Application::new().run(move |cx: &mut App| {
        let bounds = Bounds::centered(None, size(px(1100.0), px(720.0)), cx);
        let url = server_url.clone();
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            },
            move |_, cx| cx.new(|_| KullamaDesktop::new(url.clone())),
        )
        .expect("failed to open kullama-desktop window");
    });
}
