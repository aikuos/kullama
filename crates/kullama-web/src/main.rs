//! 100% Rust Dioxus 0.7 Phone PWA for `kullama`.
//! Build with: `cd crates/kullama-web && dx build --release --platform web`

use dioxus::prelude::*;
use gloo_net::http::Request;
use gloo_storage::{LocalStorage, Storage};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct UiMessage {
    role: String,
    content: String,
}

#[derive(Clone, Debug, Deserialize)]
struct ModelsList {
    data: Vec<ModelItem>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
struct ModelItem {
    id: String,
    #[serde(default)]
    size_bytes: u64,
}

fn main() {
    dioxus::launch(App);
}

#[component]
fn App() -> Element {
    let mut token = use_signal(|| {
        // Capture `#token=...` from scanned QR URL fragment and persist locally.
        if let Some(win) = web_sys::window() {
            if let Ok(hash) = win.location().hash() {
                if let Some(tok) = hash.strip_prefix("#token=") {
                    let _ = LocalStorage::set("kullama_token", tok);
                    if let Ok(hist) = win.history() {
                        let _ = hist.replace_state_with_url(&wasm_bindgen::JsValue::NULL, "", Some("/ui"));
                    }
                    return tok.to_string();
                }
            }
        }
        LocalStorage::get::<String>("kullama_token").unwrap_or_default()
    });
    let mut models = use_signal(Vec::<ModelItem>::new);
    let mut selected_model = use_signal(|| String::from("demo"));
    let mut messages = use_signal(Vec::<UiMessage>::new);
    let mut input = use_signal(String::new);
    let mut busy = use_signal(|| false);

    use_effect(move || {
        let tok = token();
        spawn(async move {
            let mut req = Request::get("/v1/models");
            if !tok.is_empty() {
                req = req.header("Authorization", &format!("Bearer {tok}"));
            }
            if let Ok(resp) = req.send().await {
                if let Ok(list) = resp.json::<ModelsList>().await {
                    if let Some(first) = list.data.first() {
                        selected_model.set(first.id.clone());
                    }
                    models.set(list.data);
                }
            }
        });
    });

    let send_message = move |_| {
        let text = input().trim().to_string();
        if text.is_empty() || busy() {
            return;
        }
        input.set(String::new());
        busy.set(true);
        messages.write().push(UiMessage {
            role: "user".into(),
            content: text,
        });
        let history = messages();
        let model = selected_model();
        let tok = token();
        spawn(async move {
            let body = serde_json::json!({
                "model": model,
                "messages": history,
                "stream": false
            });
            let mut req = Request::post("/v1/chat/completions");
            if !tok.is_empty() {
                req = req.header("Authorization", &format!("Bearer {tok}"));
            }
            let reply = match req.json(&body) {
                Ok(b) => match b.send().await {
                    Ok(r) => r
                        .json::<serde_json::Value>()
                        .await
                        .ok()
                        .and_then(|v| v["choices"][0]["message"]["content"].as_str().map(|s| s.to_string()))
                        .unwrap_or_else(|| "(empty response)".into()),
                    Err(e) => format!("Network error: {e}"),
                },
                Err(e) => format!("Request error: {e}"),
            };
            messages.write().push(UiMessage {
                role: "assistant".into(),
                content: reply,
            });
            busy.set(false);
        });
    };

    rsx! {
        div { class: "kullama-app", style: "display:flex;flex-direction:column;height:100dvh;background:#0b0f17;color:#e6edf7;font-family:system-ui,sans-serif;",
            header { style: "display:flex;justify-content:space-between;align-items:center;padding:12px 16px;background:#141b29;border-bottom:1px solid #243047;",
                h1 { style: "margin:0;font-size:16px;", "kullama (Dioxus PWA)" }
                select {
                    style: "background:#0b0f17;color:#e6edf7;border:1px solid #243047;border-radius:8px;padding:6px 10px;",
                    value: "{selected_model}",
                    onchange: move |e| selected_model.set(e.value()),
                    for m in models() {
                        option { value: "{m.id}", "{m.id}" }
                    }
                }
            }
            main { style: "flex:1;overflow-y:auto;padding:16px;display:flex;flex-direction:column;gap:10px;",
                for msg in messages() {
                    div {
                        style: if msg.role == "user" {
                            "align-self:flex-end;background:#1e3a6d;padding:10px 14px;border-radius:12px;max-width:85%;"
                        } else {
                            "align-self:flex-start;background:#141b29;border:1px solid #243047;padding:10px 14px;border-radius:12px;max-width:85%;"
                        },
                        "{msg.content}"
                    }
                }
            }
            footer { style: "display:flex;gap:8px;padding:12px 16px;background:#141b29;border-top:1px solid #243047;",
                input {
                    style: "flex:1;background:#0b0f17;color:#e6edf7;border:1px solid #243047;border-radius:10px;padding:10px 12px;",
                    placeholder: "Message local LLM...",
                    value: "{input}",
                    oninput: move |e| input.set(e.value()),
                }
                button {
                    style: "background:#4f8cff;color:#fff;border:none;border-radius:10px;padding:10px 16px;font-weight:600;",
                    disabled: busy(),
                    onclick: send_message,
                    if busy() { "..." } else { "Send" }
                }
            }
        }
    }
}
