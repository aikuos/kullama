//! `kullama-server`: OpenAI + Anthropic + Ollama + Whisper STT + Piper TTS
//! Axum daemon with lossless multimodal worker proxying, embedded Phone PWA,
//! and constant-time bearer auth.

pub mod pwa;

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Multipart, Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::Utc;
use futures::StreamExt;
use kullama_core::{
    ChatMessage, ChatRequest, EmbeddingRequest, MessageContent, ModelManager, RequestLease,
};
use kullama_tunnel::token::constant_time_eq;
use kullama_tunnel::TunnelInfo;
use serde::Deserialize;
use serde_json::json;
use tokio::sync::RwLock;
use tower_http::cors::{Any, CorsLayer};

#[derive(Clone)]
pub struct AppState {
    pub manager: Arc<ModelManager>,
    pub api_key: Option<String>,
    pub tunnel: Arc<RwLock<Option<TunnelInfo>>>,
    pub serve_ui: bool,
    pub http_client: reqwest::Client,
}

impl AppState {
    pub fn new(
        manager: Arc<ModelManager>,
        api_key: Option<String>,
        tunnel: Arc<RwLock<Option<TunnelInfo>>>,
        serve_ui: bool,
    ) -> Self {
        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(900))
            .build()
            .expect("reqwest proxy client");
        Self {
            manager,
            api_key,
            tunnel,
            serve_ui,
            http_client,
        }
    }
}

pub fn build_router(state: AppState) -> Router {
    let api = Router::new()
        // OpenAI-compatible routes (+ LocalAI non-/v1 compatibility aliases)
        .route("/v1/models", get(openai_models))
        .route("/models", get(openai_models))
        .route("/v1/chat/completions", post(openai_chat_completions))
        .route("/chat/completions", post(openai_chat_completions))
        .route("/v1/completions", post(openai_completions))
        .route("/completions", post(openai_completions))
        .route("/v1/embeddings", post(openai_embeddings))
        .route("/embeddings", post(openai_embeddings))
        // OpenAI Audio routes: Whisper STT + Piper TTS
        .route("/v1/audio/transcriptions", post(audio_transcriptions))
        .route("/audio/transcriptions", post(audio_transcriptions))
        .route("/v1/audio/speech", post(audio_speech))
        .route("/audio/speech", post(audio_speech))
        .route("/tts", post(audio_speech))
        // Anthropic-compatible route (Claude Code / Anthropic SDKs)
        .route("/v1/messages", post(anthropic_messages))
        // Ollama-compatible routes
        .route("/api/tags", get(ollama_tags))
        .route("/api/ps", get(ollama_ps))
        .route("/api/chat", post(ollama_chat))
        .route("/api/generate", post(ollama_generate))
        // KUOS / kullama management routes
        .route("/v1/kullama/status", get(kullama_status))
        .route("/v1/kullama/discover", post(kullama_discover))
        .route("/v1/kullama/models/load", post(kullama_load_model))
        .route("/v1/kullama/models/unload", post(kullama_unload_model))
        .layer(middleware::from_fn_with_state(state.clone(), bearer_auth));

    let mut root = Router::new()
        .route("/health", get(health))
        .route("/readyz", get(health))
        .merge(api);

    if state.serve_ui {
        root = root
            .route("/", get(redirect_ui))
            .route("/ui", get(ui_index))
            .route("/ui/", get(ui_index))
            .route("/manifest.webmanifest", get(ui_manifest))
            .route("/sw.js", get(ui_sw));
    }

    root.layer(DefaultBodyLimit::max(100 * 1024 * 1024)) // 100 MiB for audio & vision uploads
        .layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any),
        )
        .with_state(state)
}

async fn bearer_auth(
    State(state): State<AppState>,
    req: Request<Body>,
    next: Next,
) -> Result<Response, StatusCode> {
    let Some(expected) = state.api_key.as_deref() else {
        return Ok(next.run(req).await);
    };

    let provided = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| {
            s.strip_prefix("Bearer ")
                .or_else(|| s.strip_prefix("bearer "))
        })
        .or_else(|| req.headers().get("x-api-key").and_then(|v| v.to_str().ok()));

    match provided {
        Some(tok) if constant_time_eq(tok.as_bytes(), expected.as_bytes()) => {
            Ok(next.run(req).await)
        }
        _ => Err(StatusCode::UNAUTHORIZED),
    }
}

async fn health() -> impl IntoResponse {
    Json(json!({ "status": "ok", "service": "kullama" }))
}

async fn redirect_ui() -> impl IntoResponse {
    (StatusCode::TEMPORARY_REDIRECT, [(header::LOCATION, "/ui")])
}

async fn ui_index() -> impl IntoResponse {
    Html(pwa::INDEX_HTML)
}

async fn ui_manifest() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "application/manifest+json")],
        pwa::MANIFEST_JSON,
    )
}

async fn ui_sw() -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "application/javascript")],
        pwa::SERVICE_WORKER_JS,
    )
}

async fn kullama_status(State(state): State<AppState>) -> impl IntoResponse {
    let discovered = state.manager.list_discovered().await;
    let loaded = state.manager.list_loaded().await;
    let used_vram_mb = state.manager.used_vram_mb().await;
    let tunnel = state.tunnel.read().await.clone();
    Json(json!({
        "service": "kullama",
        "version": env!("CARGO_PKG_VERSION"),
        "backend": state.manager.backend_name(),
        "hardware": state.manager.hardware(),
        "vram_budget_mb": state.manager.vram_budget_mb(),
        "used_vram_mb": used_vram_mb,
        "discovered_count": discovered.len(),
        "loaded_models": loaded,
        "tunnel": tunnel,
    }))
}

async fn kullama_discover(State(state): State<AppState>) -> impl IntoResponse {
    let models = state.manager.refresh_discovery().await;
    Json(json!({ "ok": true, "count": models.len(), "models": models }))
}

#[derive(Deserialize)]
struct ModelActionReq {
    model: String,
}

async fn kullama_load_model(
    State(state): State<AppState>,
    Json(body): Json<ModelActionReq>,
) -> impl IntoResponse {
    match state.manager.resolve_profile(&body.model).await {
        Ok(p) => match state.manager.ensure_loaded(&p).await {
            Ok(()) => (StatusCode::OK, Json(json!({ "ok": true, "model": p.id }))).into_response(),
            Err(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "ok": false, "error": e.to_string() })),
            )
                .into_response(),
        },
        Err(e) => (
            StatusCode::NOT_FOUND,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn kullama_unload_model(
    State(state): State<AppState>,
    Json(body): Json<ModelActionReq>,
) -> impl IntoResponse {
    match state.manager.unload(&body.model).await {
        Ok(()) => (
            StatusCode::OK,
            Json(json!({ "ok": true, "model": body.model })),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "ok": false, "error": e.to_string() })),
        )
            .into_response(),
    }
}

async fn openai_models(State(state): State<AppState>) -> impl IntoResponse {
    let discovered = state.manager.list_discovered().await;
    let now = Utc::now().timestamp();
    let data: Vec<_> = discovered
        .into_iter()
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                "created": now,
                "owned_by": format!("kullama:{}", m.source),
                "size_bytes": m.size_bytes,
                "quantization": m.quantization,
            })
        })
        .collect();
    Json(json!({ "object": "list", "data": data }))
}

/// Losslessly proxy an OpenAI JSON request (preserving multimodal vision/audio,
/// tools, reasoning_effort, response_format, and SSE streaming) to a live
/// `llama-server` worker while holding `lease` until the stream finishes.
async fn proxy_worker_json(
    client: &reqwest::Client,
    worker_url: &str,
    path: &str,
    mut body: serde_json::Value,
    canonical_model: &str,
    default_no_thinking: bool,
    lease: RequestLease,
) -> Response {
    if let Some(obj) = body.as_object_mut() {
        obj.insert("model".to_string(), json!(canonical_model));
        if default_no_thinking
            && path == "/v1/chat/completions"
            && !obj.contains_key("reasoning_effort")
        {
            obj.insert("reasoning_effort".to_string(), json!("none"));
        }
    }
    let url = format!("{}{}", worker_url.trim_end_matches('/'), path);
    let resp = match client.post(&url).json(&body).send().await {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "error": { "message": format!("worker proxy error: {e}"), "type": "api_error" } })),
            )
                .into_response();
        }
    };

    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
    let content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();

    let stream = resp.bytes_stream().map(move |res| {
        let _keep_lease = &lease;
        res.map_err(|e| std::io::Error::other(e.to_string()))
    });
    let body = Body::from_stream(stream);
    (status, [(header::CONTENT_TYPE, content_type)], body).into_response()
}

async fn openai_chat_completions(
    State(state): State<AppState>,
    Json(raw): Json<serde_json::Value>,
) -> Response {
    let model_name = raw
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if model_name.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": { "message": "missing required field 'model'", "type": "invalid_request_error" } })),
        )
            .into_response();
    }

    // Fast lossless passthrough when backed by a live `llama-server` / OpenAI worker.
    match state.manager.acquire_worker_lease(&model_name).await {
        Ok((profile, Some(worker_url), lease)) => {
            return proxy_worker_json(
                &state.http_client,
                &worker_url,
                "/v1/chat/completions",
                raw,
                &profile.id,
                profile.reasoning_budget == Some(0),
                lease,
            )
            .await;
        }
        Ok((_, None, _lease)) => {}
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": { "message": e.to_string(), "type": "api_error" } })),
            )
                .into_response();
        }
    }

    let req: ChatRequest = match serde_json::from_value(raw) {
        Ok(r) => r,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": { "message": e.to_string(), "type": "invalid_request_error" } })),
            )
                .into_response();
        }
    };

    if req.stream {
        match state.manager.chat_stream(req).await {
            Ok(stream) => {
                let created = Utc::now().timestamp();
                let sse_stream = stream.map(move |item| -> Result<Event, Infallible> {
                    match item {
                        Ok(chunk) => {
                            let payload = json!({
                                "id": chunk.id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": chunk.model,
                                "choices": [{
                                    "index": 0,
                                    "delta": { "content": chunk.delta },
                                    "finish_reason": chunk.finish_reason,
                                }],
                            });
                            Ok(Event::default().data(payload.to_string()))
                        }
                        Err(e) => Ok(
                            Event::default().data(json!({ "error": e.to_string() }).to_string())
                        ),
                    }
                });
                let done = futures::stream::once(async { Ok(Event::default().data("[DONE]")) });
                Sse::new(sse_stream.chain(done))
                    .keep_alive(KeepAlive::default())
                    .into_response()
            }
            Err(e) => (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": { "message": e.to_string(), "type": "api_error" } })),
            )
                .into_response(),
        }
    } else {
        match state.manager.chat(req).await {
            Ok(resp) => Json(json!({
                "id": resp.id,
                "object": "chat.completion",
                "created": Utc::now().timestamp(),
                "model": resp.model,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": resp.content },
                    "finish_reason": resp.finish_reason,
                }],
                "usage": resp.usage,
                "timings": resp.timings,
            }))
            .into_response(),
            Err(e) => (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": { "message": e.to_string(), "type": "api_error" } })),
            )
                .into_response(),
        }
    }
}

async fn openai_completions(
    State(state): State<AppState>,
    Json(raw): Json<serde_json::Value>,
) -> Response {
    let model_name = raw.get("model").and_then(|v| v.as_str()).unwrap_or("");
    match state.manager.acquire_worker_lease(model_name).await {
        Ok((profile, Some(worker_url), lease)) => {
            proxy_worker_json(
                &state.http_client,
                &worker_url,
                "/v1/completions",
                raw,
                &profile.id,
                false,
                lease,
            )
            .await
        }
        Ok((_, None, _lease)) => {
            let prompt = raw.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
            match state
                .manager
                .chat(ChatRequest {
                    model: model_name.to_string(),
                    messages: vec![ChatMessage {
                        role: "user".into(),
                        content: MessageContent::Text(prompt.to_string()),
                    }],
                    max_tokens: raw.get("max_tokens").and_then(|v| v.as_u64()).map(|n| n as u32),
                    temperature: raw.get("temperature").and_then(|v| v.as_f64()).map(|f| f as f32),
                    top_p: None,
                    stream: false,
                    stop: None,
                    lora: None,
                })
                .await
            {
                Ok(resp) => Json(json!({
                    "id": resp.id,
                    "object": "text_completion",
                    "created": Utc::now().timestamp(),
                    "model": resp.model,
                    "choices": [{ "text": resp.content, "index": 0, "finish_reason": resp.finish_reason }],
                    "usage": resp.usage,
                }))
                .into_response(),
                Err(e) => (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": { "message": e.to_string() } })),
                )
                    .into_response(),
            }
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": { "message": e.to_string() } })),
        )
            .into_response(),
    }
}

async fn openai_embeddings(
    State(state): State<AppState>,
    Json(raw): Json<serde_json::Value>,
) -> Response {
    let model_name = raw.get("model").and_then(|v| v.as_str()).unwrap_or("");
    match state.manager.acquire_worker_lease(model_name).await {
        Ok((profile, Some(worker_url), lease)) => {
            return proxy_worker_json(
                &state.http_client,
                &worker_url,
                "/v1/embeddings",
                raw,
                &profile.id,
                false,
                lease,
            )
            .await;
        }
        Ok((_, None, _lease)) => {}
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": { "message": e.to_string() } })),
            )
                .into_response();
        }
    }

    let inputs: Vec<String> = match raw.get("input") {
        Some(serde_json::Value::String(s)) => vec![s.clone()],
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    };
    match state
        .manager
        .embeddings(EmbeddingRequest {
            model: model_name.to_string(),
            input: inputs,
        })
        .await
    {
        Ok(res) => {
            let data: Vec<_> = res
                .embeddings
                .into_iter()
                .enumerate()
                .map(|(i, e)| json!({ "object": "embedding", "index": i, "embedding": e }))
                .collect();
            Json(json!({
                "object": "list",
                "model": res.model,
                "data": data,
                "usage": { "prompt_tokens": res.prompt_tokens, "total_tokens": res.prompt_tokens }
            }))
            .into_response()
        }
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": { "message": e.to_string() } })),
        )
            .into_response(),
    }
}

/// OpenAI `/v1/audio/transcriptions` (multipart upload -> ffmpeg 16kHz mono -> whisper-cli).
async fn audio_transcriptions(State(state): State<AppState>, mut multipart: Multipart) -> Response {
    let mut model = String::from("whisper-1");
    let mut language: Option<String> = None;
    let mut response_format = String::from("json");
    let mut filename = String::from("audio.wav");
    let mut audio_bytes: Option<Vec<u8>> = None;

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => {
                if let Some(fname) = field.file_name() {
                    filename = fname.to_string();
                }
                match field.bytes().await {
                    Ok(b) => audio_bytes = Some(b.to_vec()),
                    Err(e) => {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(json!({ "error": { "message": format!("failed to read audio upload: {e}") } })),
                        )
                            .into_response();
                    }
                }
            }
            "model" => {
                if let Ok(t) = field.text().await {
                    if !t.trim().is_empty() {
                        model = t.trim().to_string();
                    }
                }
            }
            "language" => {
                if let Ok(t) = field.text().await {
                    if !t.trim().is_empty() {
                        language = Some(t.trim().to_string());
                    }
                }
            }
            "response_format" => {
                if let Ok(t) = field.text().await {
                    if !t.trim().is_empty() {
                        response_format = t.trim().to_string();
                    }
                }
            }
            _ => {}
        }
    }

    let Some(bytes) = audio_bytes else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": { "message": "missing required multipart field 'file'" } })),
        )
            .into_response();
    };

    match state
        .manager
        .transcribe(&model, &bytes, &filename, language.as_deref())
        .await
    {
        Ok(text) => {
            if response_format == "text" {
                (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
                    text,
                )
                    .into_response()
            } else {
                Json(json!({ "text": text })).into_response()
            }
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": { "message": e.to_string() } })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
struct SpeechReq {
    #[serde(default = "default_tts_model")]
    model: String,
    input: String,
}

fn default_tts_model() -> String {
    "tts-da".to_string()
}

/// OpenAI `/v1/audio/speech` & LocalAI `/tts` -> Piper TTS returning `audio/wav`.
async fn audio_speech(State(state): State<AppState>, Json(req): Json<SpeechReq>) -> Response {
    match state.manager.synthesize(&req.model, &req.input).await {
        Ok(wav_bytes) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "audio/wav")],
            wav_bytes,
        )
            .into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": { "message": e.to_string() } })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum AnthropicSystem {
    Text(String),
    Blocks(Vec<serde_json::Value>),
}

impl AnthropicSystem {
    fn into_text(self) -> String {
        match self {
            Self::Text(s) => s,
            Self::Blocks(blocks) => blocks
                .into_iter()
                .filter_map(|b| {
                    b.get("text")
                        .and_then(|t| t.as_str())
                        .map(|s| s.to_string())
                })
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

#[derive(Deserialize)]
struct AnthropicReq {
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    system: Option<AnthropicSystem>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
}

fn anthropic_to_openai_tools(tools: &[serde_json::Value]) -> Vec<serde_json::Value> {
    tools
        .iter()
        .filter_map(|t| {
            let name = t.get("name")?.as_str()?;
            let description = t.get("description").and_then(|d| d.as_str()).unwrap_or("");
            let parameters = t
                .get("input_schema")
                .cloned()
                .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
            Some(json!({
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                }
            }))
        })
        .collect()
}

fn anthropic_messages_to_openai(
    system: Option<String>,
    messages: &[ChatMessage],
) -> Vec<serde_json::Value> {
    let mut out = Vec::new();
    if let Some(sys) = system {
        if !sys.is_empty() {
            out.push(json!({ "role": "system", "content": sys }));
        }
    }
    for msg in messages {
        match &msg.content {
            MessageContent::Text(t) => {
                out.push(json!({ "role": msg.role, "content": t }));
            }
            MessageContent::Parts(parts) => {
                let mut text_buf = Vec::new();
                let mut tool_calls = Vec::new();
                let mut tool_results = Vec::new();
                for p in parts {
                    match p.get("type").and_then(|v| v.as_str()) {
                        Some("text") => {
                            if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                text_buf.push(t.to_string());
                            }
                        }
                        Some("tool_use") => {
                            let id = p
                                .get("id")
                                .and_then(|v| v.as_str())
                                .unwrap_or("call_0")
                                .to_string();
                            let name = p
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let input = p.get("input").cloned().unwrap_or_else(|| json!({}));
                            tool_calls.push(json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": input.to_string(),
                                }
                            }));
                        }
                        Some("tool_result") => {
                            let tool_use_id = p
                                .get("tool_use_id")
                                .and_then(|v| v.as_str())
                                .unwrap_or("call_0");
                            let content = match p.get("content") {
                                Some(serde_json::Value::String(s)) => s.clone(),
                                Some(other) => other.to_string(),
                                None => String::new(),
                            };
                            tool_results.push(json!({
                                "role": "tool",
                                "tool_call_id": tool_use_id,
                                "content": content,
                            }));
                        }
                        _ => {}
                    }
                }
                if !tool_calls.is_empty() {
                    out.push(json!({
                        "role": msg.role,
                        "content": if text_buf.is_empty() { serde_json::Value::Null } else { json!(text_buf.join("\n")) },
                        "tool_calls": tool_calls,
                    }));
                } else if !text_buf.is_empty() {
                    out.push(json!({ "role": msg.role, "content": text_buf.join("\n") }));
                }
                out.extend(tool_results);
            }
        }
    }
    out
}

async fn anthropic_messages(
    State(state): State<AppState>,
    Json(req): Json<AnthropicReq>,
) -> Response {
    let sys_text = req.system.map(AnthropicSystem::into_text);

    // If tools are provided and a live OpenAI/llama-server worker is available, bridge
    // Anthropic tool_use <-> OpenAI tool_calls directly (non-streaming).
    if !req.stream {
        if let Some(tools) = req.tools.as_ref().filter(|t| !t.is_empty()) {
            if let Ok((profile, Some(worker_url), _lease)) =
                state.manager.acquire_worker_lease(&req.model).await
            {
                let oa_messages = anthropic_messages_to_openai(sys_text.clone(), &req.messages);
                let mut oa_body = json!({
                    "model": profile.id,
                    "messages": oa_messages,
                    "tools": anthropic_to_openai_tools(tools),
                    "stream": false,
                    "max_tokens": req.max_tokens.unwrap_or(1024),
                });
                if let Some(temp) = req.temperature {
                    oa_body["temperature"] = json!(temp);
                }
                if let Some(tp) = req.top_p {
                    oa_body["top_p"] = json!(tp);
                }
                if let Some(stops) = &req.stop_sequences {
                    oa_body["stop"] = json!(stops);
                }
                if let Some(tc) = &req.tool_choice {
                    if let Some(kind) = tc.get("type").and_then(|v| v.as_str()) {
                        match kind {
                            "auto" => oa_body["tool_choice"] = json!("auto"),
                            "any" => oa_body["tool_choice"] = json!("required"),
                            "tool" => {
                                if let Some(name) = tc.get("name").and_then(|v| v.as_str()) {
                                    oa_body["tool_choice"] = json!({
                                        "type": "function",
                                        "function": { "name": name }
                                    });
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let url = format!("{}/v1/chat/completions", worker_url.trim_end_matches('/'));
                if let Ok(resp) = state.http_client.post(&url).json(&oa_body).send().await {
                    if resp.status().is_success() {
                        if let Ok(v) = resp.json::<serde_json::Value>().await {
                            let msg = &v["choices"][0]["message"];
                            let mut content_blocks = Vec::new();
                            if let Some(txt) = msg["content"].as_str() {
                                if !txt.is_empty() {
                                    content_blocks.push(json!({ "type": "text", "text": txt }));
                                }
                            }
                            let mut has_tools = false;
                            if let Some(tcs) = msg["tool_calls"].as_array() {
                                for tc in tcs {
                                    has_tools = true;
                                    let id = tc["id"].as_str().unwrap_or("toolu_0");
                                    let name = tc["function"]["name"].as_str().unwrap_or("");
                                    let args_str =
                                        tc["function"]["arguments"].as_str().unwrap_or("{}");
                                    let input: serde_json::Value = serde_json::from_str(args_str)
                                        .unwrap_or_else(|_| json!({}));
                                    content_blocks.push(json!({
                                        "type": "tool_use",
                                        "id": id,
                                        "name": name,
                                        "input": input,
                                    }));
                                }
                            }
                            if content_blocks.is_empty() {
                                content_blocks.push(json!({ "type": "text", "text": "" }));
                            }
                            let stop_reason = if has_tools { "tool_use" } else { "end_turn" };
                            return Json(json!({
                                "id": format!("msg_{}", uuid::Uuid::new_v4().simple()),
                                "type": "message",
                                "role": "assistant",
                                "model": profile.id,
                                "content": content_blocks,
                                "stop_reason": stop_reason,
                                "usage": {
                                    "input_tokens": v["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
                                    "output_tokens": v["usage"]["completion_tokens"].as_u64().unwrap_or(0),
                                }
                            }))
                            .into_response();
                        }
                    }
                }
            }
        }
    }

    let mut messages = Vec::new();
    if let Some(sys) = sys_text {
        if !sys.is_empty() {
            messages.push(ChatMessage {
                role: "system".to_string(),
                content: MessageContent::Text(sys),
            });
        }
    }
    messages.extend(req.messages);

    let chat_req = ChatRequest {
        model: req.model.clone(),
        messages,
        max_tokens: req.max_tokens.or(Some(1024)),
        temperature: req.temperature,
        top_p: req.top_p,
        stream: req.stream,
        stop: req.stop_sequences,
        lora: None,
    };

    if req.stream {
        match state.manager.chat_stream(chat_req).await {
            Ok(stream) => {
                let msg_id = format!("msg_{}", uuid::Uuid::new_v4().simple());
                let model = req.model;
                let start = futures::stream::iter(vec![
                    Ok::<Event, Infallible>(
                        Event::default()
                            .event("message_start")
                            .data(
                                json!({
                                    "type": "message_start",
                                    "message": {
                                        "id": msg_id,
                                        "type": "message",
                                        "role": "assistant",
                                        "model": model,
                                        "content": [],
                                        "stop_reason": null,
                                        "usage": { "input_tokens": 0, "output_tokens": 0 }
                                    }
                                })
                                .to_string(),
                            ),
                    ),
                    Ok(
                        Event::default()
                            .event("content_block_start")
                            .data(
                                json!({
                                    "type": "content_block_start",
                                    "index": 0,
                                    "content_block": { "type": "text", "text": "" }
                                })
                                .to_string(),
                            ),
                    ),
                ]);

                let deltas = stream.filter_map(|item| async move {
                    match item {
                        Ok(chunk) if !chunk.delta.is_empty() => Some(Ok::<Event, Infallible>(
                            Event::default().event("content_block_delta").data(
                                json!({
                                    "type": "content_block_delta",
                                    "index": 0,
                                    "delta": { "type": "text_delta", "text": chunk.delta }
                                })
                                .to_string(),
                            ),
                        )),
                        Ok(_) => None,
                        Err(e) => Some(Ok(Event::default().event("error").data(
                            json!({
                                "type": "error",
                                "error": { "type": "api_error", "message": e.to_string() }
                            })
                            .to_string(),
                        ))),
                    }
                });

                let finish = futures::stream::iter(vec![
                    Ok::<Event, Infallible>(
                        Event::default()
                            .event("content_block_stop")
                            .data(json!({ "type": "content_block_stop", "index": 0 }).to_string()),
                    ),
                    Ok(Event::default().event("message_delta").data(
                        json!({
                            "type": "message_delta",
                            "delta": { "stop_reason": "end_turn", "stop_sequence": null },
                            "usage": { "output_tokens": 0 }
                        })
                        .to_string(),
                    )),
                    Ok(Event::default()
                        .event("message_stop")
                        .data(json!({ "type": "message_stop" }).to_string())),
                ]);

                Sse::new(start.chain(deltas).chain(finish))
                    .keep_alive(KeepAlive::default())
                    .into_response()
            }
            Err(e) => (
                StatusCode::BAD_REQUEST,
                Json(json!({ "type": "error", "error": { "type": "invalid_request_error", "message": e.to_string() } })),
            )
                .into_response(),
        }
    } else {
        match state.manager.chat(chat_req).await {
            Ok(resp) => Json(json!({
                "id": format!("msg_{}", uuid::Uuid::new_v4().simple()),
                "type": "message",
                "role": "assistant",
                "model": resp.model,
                "content": [{ "type": "text", "text": resp.content }],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": resp.usage.prompt_tokens,
                    "output_tokens": resp.usage.completion_tokens,
                }
            }))
            .into_response(),
            Err(e) => (
                StatusCode::BAD_REQUEST,
                Json(json!({ "type": "error", "error": { "type": "invalid_request_error", "message": e.to_string() } })),
            )
                .into_response(),
        }
    }
}

async fn ollama_tags(State(state): State<AppState>) -> impl IntoResponse {
    let models: Vec<_> = state
        .manager
        .list_discovered()
        .await
        .into_iter()
        .map(|m| {
            json!({
                "name": m.id,
                "model": m.id,
                "size": m.size_bytes,
                "details": {
                    "format": "gguf",
                    "quantization_level": m.quantization.unwrap_or_else(|| "unknown".into()),
                }
            })
        })
        .collect();
    Json(json!({ "models": models }))
}

async fn ollama_ps(State(state): State<AppState>) -> impl IntoResponse {
    let models: Vec<_> = state
        .manager
        .list_loaded()
        .await
        .into_iter()
        .map(|m| {
            json!({
                "name": m.id,
                "model": m.id,
                "backend": m.backend,
                "expires_at": m.last_used.to_rfc3339(),
            })
        })
        .collect();
    Json(json!({ "models": models }))
}

#[derive(Deserialize, Default)]
struct OllamaOptions {
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    num_predict: Option<u32>,
    #[serde(default)]
    stop: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct OllamaChatReq {
    model: String,
    messages: Vec<ChatMessage>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    options: OllamaOptions,
}

async fn ollama_chat(State(state): State<AppState>, Json(req): Json<OllamaChatReq>) -> Response {
    let chat_req = ChatRequest {
        model: req.model.clone(),
        messages: req.messages,
        max_tokens: req.options.num_predict,
        temperature: req.options.temperature,
        top_p: req.options.top_p,
        stream: req.stream,
        stop: req.options.stop,
        lora: None,
    };

    if req.stream {
        match state.manager.chat_stream(chat_req).await {
            Ok(stream) => {
                let model = req.model;
                let model_done = model.clone();
                let chunks = stream.map(move |item| {
                    let line = match item {
                        Ok(c) => json!({
                            "model": c.model,
                            "created_at": Utc::now().to_rfc3339(),
                            "message": { "role": "assistant", "content": c.delta },
                            "done": false,
                        }),
                        Err(e) => json!({ "error": e.to_string(), "done": true }),
                    };
                    Ok::<String, Infallible>(format!("{line}\n"))
                });
                let tail = futures::stream::once(async move {
                    let end = json!({
                        "model": model_done,
                        "created_at": Utc::now().to_rfc3339(),
                        "message": { "role": "assistant", "content": "" },
                        "done": true,
                    });
                    Ok::<String, Infallible>(format!("{end}\n"))
                });
                let body = Body::from_stream(chunks.chain(tail));
                (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "application/x-ndjson")],
                    body,
                )
                    .into_response()
            }
            Err(e) => (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": e.to_string() })),
            )
                .into_response(),
        }
    } else {
        match state.manager.chat(chat_req).await {
            Ok(resp) => Json(json!({
                "model": resp.model,
                "created_at": Utc::now().to_rfc3339(),
                "message": { "role": "assistant", "content": resp.content },
                "done": true,
                "eval_count": resp.usage.completion_tokens,
            }))
            .into_response(),
            Err(e) => (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": e.to_string() })),
            )
                .into_response(),
        }
    }
}

#[derive(Deserialize)]
struct OllamaGenerateReq {
    model: String,
    prompt: String,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    options: OllamaOptions,
}

async fn ollama_generate(
    State(state): State<AppState>,
    Json(req): Json<OllamaGenerateReq>,
) -> Response {
    let mut messages = Vec::new();
    if let Some(sys) = req.system {
        if !sys.is_empty() {
            messages.push(ChatMessage {
                role: "system".into(),
                content: MessageContent::Text(sys),
            });
        }
    }
    messages.push(ChatMessage {
        role: "user".into(),
        content: MessageContent::Text(req.prompt),
    });

    let chat_req = ChatRequest {
        model: req.model.clone(),
        messages,
        max_tokens: req.options.num_predict,
        temperature: req.options.temperature,
        top_p: req.options.top_p,
        stream: req.stream,
        stop: req.options.stop,
        lora: None,
    };

    if req.stream {
        match state.manager.chat_stream(chat_req).await {
            Ok(stream) => {
                let model_done = req.model;
                let chunks = stream.map(move |item| {
                    let line = match item {
                        Ok(c) => json!({
                            "model": c.model,
                            "created_at": Utc::now().to_rfc3339(),
                            "response": c.delta,
                            "done": false,
                        }),
                        Err(e) => json!({ "error": e.to_string(), "done": true }),
                    };
                    Ok::<String, Infallible>(format!("{line}\n"))
                });
                let tail = futures::stream::once(async move {
                    let end = json!({
                        "model": model_done,
                        "created_at": Utc::now().to_rfc3339(),
                        "response": "",
                        "done": true,
                    });
                    Ok::<String, Infallible>(format!("{end}\n"))
                });
                let body = Body::from_stream(chunks.chain(tail));
                (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "application/x-ndjson")],
                    body,
                )
                    .into_response()
            }
            Err(e) => (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": e.to_string() })),
            )
                .into_response(),
        }
    } else {
        match state.manager.chat(chat_req).await {
            Ok(resp) => Json(json!({
                "model": resp.model,
                "created_at": Utc::now().to_rfc3339(),
                "response": resp.content,
                "done": true,
                "eval_count": resp.usage.completion_tokens,
            }))
            .into_response(),
            Err(e) => (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": e.to_string() })),
            )
                .into_response(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kullama_core::{DiscoveryConfig, ManagerConfig, MockBackend};

    async fn spawn_test_server(api_key: Option<&str>) -> String {
        let mgr = ModelManager::new(
            ManagerConfig {
                discovery: DiscoveryConfig {
                    extra_dirs: Vec::new(),
                    include_defaults: false,
                    max_depth: 1,
                },
                idle_unload_secs: 0,
                ..Default::default()
            },
            Arc::new(MockBackend),
        );
        let app = build_router(AppState::new(
            mgr,
            api_key.map(|s| s.to_string()),
            Arc::new(RwLock::new(None)),
            true,
        ));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn auth_protects_api_while_health_stays_public() {
        let base = spawn_test_server(Some("secret-token-123")).await;
        let client = reqwest::Client::new();

        // /health is public
        let h = client.get(format!("{base}/health")).send().await.unwrap();
        assert_eq!(h.status(), 200);

        // /v1/models rejects missing and wrong tokens
        let unauth = client
            .get(format!("{base}/v1/models"))
            .send()
            .await
            .unwrap();
        assert_eq!(unauth.status(), 401);

        let wrong = client
            .get(format!("{base}/v1/models"))
            .bearer_auth("wrong")
            .send()
            .await
            .unwrap();
        assert_eq!(wrong.status(), 401);

        // Accepts Bearer and x-api-key
        let ok_bearer = client
            .get(format!("{base}/v1/models"))
            .bearer_auth("secret-token-123")
            .send()
            .await
            .unwrap();
        assert_eq!(ok_bearer.status(), 200);

        let ok_header = client
            .get(format!("{base}/v1/models"))
            .header("x-api-key", "secret-token-123")
            .send()
            .await
            .unwrap();
        assert_eq!(ok_header.status(), 200);
    }

    #[tokio::test]
    async fn openai_anthropic_and_ollama_streaming_work() {
        let base = spawn_test_server(None).await;
        let client = reqwest::Client::new();

        // 1. OpenAI streaming SSE
        let oa_sse = client
            .post(format!("{base}/v1/chat/completions"))
            .json(&json!({
                "model": "demo",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(oa_sse.status(), 200);
        let oa_body = oa_sse.text().await.unwrap();
        assert!(oa_body.contains("chat.completion.chunk"));
        assert!(oa_body.contains("data: [DONE]"));

        // 2. Anthropic /v1/messages with block-array system + SSE streaming
        let ant_sse = client
            .post(format!("{base}/v1/messages"))
            .json(&json!({
                "model": "demo",
                "system": [{"type": "text", "text": "You are helpful."}],
                "messages": [{"role": "user", "content": "hello claude"}],
                "stream": true
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(ant_sse.status(), 200);
        let ant_body = ant_sse.text().await.unwrap();
        assert!(ant_body.contains("event: message_start"));
        assert!(ant_body.contains("event: content_block_delta"));
        assert!(ant_body.contains("event: message_stop"));

        // 3. Ollama /api/chat NDJSON streaming
        let ol_stream = client
            .post(format!("{base}/api/chat"))
            .json(&json!({
                "model": "demo",
                "messages": [{"role": "user", "content": "hej"}],
                "stream": true
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(ol_stream.status(), 200);
        assert!(ol_stream
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap()
            .contains("application/x-ndjson"));
        let ol_body = ol_stream.text().await.unwrap();
        let lines: Vec<&str> = ol_body.lines().collect();
        assert!(lines.len() >= 2);
        let last: serde_json::Value = serde_json::from_str(lines.last().unwrap()).unwrap();
        assert_eq!(last["done"], true);

        // 4. Ollama /api/generate NDJSON streaming
        let gen_stream = client
            .post(format!("{base}/api/generate"))
            .json(&json!({
                "model": "demo",
                "prompt": "ping",
                "stream": true
            }))
            .send()
            .await
            .unwrap();
        assert_eq!(gen_stream.status(), 200);
        let gen_body = gen_stream.text().await.unwrap();
        let gen_last: serde_json::Value =
            serde_json::from_str(gen_body.lines().last().unwrap()).unwrap();
        assert_eq!(gen_last["done"], true);
    }
}
