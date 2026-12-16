//! Pluggable inference backend trait + implementations:
//! 1. `LlamaWorkerBackend` — lazy-spawns a per-model `llama-server` (Intel SYCL F16,
//!    Vulkan, ROCm, CUDA, Metal) honoring full per-model `ModelProfile` flags
//!    (`--mmproj`, `--embeddings --pooling last`, `--reasoning-budget`, `-fa on`, `-ctk/-ctv`),
//!    with lossless raw OpenAI JSON passthrough for vision, audio, tools, and streaming.
//! 2. `UpstreamProxyBackend` — proxies to an existing OpenAI-compatible engine.
//! 3. `MockBackend` — deterministic backend for tests.

use std::collections::HashMap;
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use serde_json::json;
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tracing::{info, warn};
use uuid::Uuid;

use crate::config::{ModelKind, ModelProfile};
use crate::types::*;

pub type ChatStream = BoxStream<'static, Result<ChatChunk>>;

#[async_trait]
pub trait InferenceBackend: Send + Sync {
    fn name(&self) -> &str;

    async fn load_model(&self, profile: &ModelProfile) -> Result<()>;

    async fn unload_model(&self, model_id: &str) -> Result<()>;

    /// If this backend manages an HTTP `llama-server` / OpenAI worker for `profile`,
    /// return its loopback base URL so `kullama-server` can proxy raw multimodal /
    /// tool-calling / streaming requests losslessly.
    async fn worker_base_url(&self, _profile: &ModelProfile) -> Result<Option<String>> {
        Ok(None)
    }

    async fn chat(&self, profile: &ModelProfile, req: ChatRequest) -> Result<ChatResponse>;

    async fn chat_stream(&self, profile: &ModelProfile, req: ChatRequest) -> Result<ChatStream>;

    async fn embeddings(
        &self,
        profile: &ModelProfile,
        req: EmbeddingRequest,
    ) -> Result<EmbeddingResponse>;
}

/// Deterministic mock backend for unit tests & UI bring-up without a GPU.
#[derive(Debug, Default)]
pub struct MockBackend;

#[async_trait]
impl InferenceBackend for MockBackend {
    fn name(&self) -> &str {
        "mock"
    }

    async fn load_model(&self, _profile: &ModelProfile) -> Result<()> {
        Ok(())
    }

    async fn unload_model(&self, _model_id: &str) -> Result<()> {
        Ok(())
    }

    async fn chat(&self, profile: &ModelProfile, req: ChatRequest) -> Result<ChatResponse> {
        let prompt = req
            .messages
            .last()
            .map(|m| m.content.as_text())
            .unwrap_or_default();
        let reply = format!(
            "[kullama mock:{}] Echoing prompt ({} chars): {}",
            profile.id,
            prompt.len(),
            prompt
        );
        let comp = reply.split_whitespace().count() as u32;
        Ok(ChatResponse {
            id: format!("chatcmpl-{}", Uuid::new_v4().simple()),
            model: profile.id.clone(),
            content: reply,
            finish_reason: "stop".to_string(),
            usage: UsageStats {
                prompt_tokens: prompt.split_whitespace().count() as u32,
                completion_tokens: comp,
                total_tokens: comp + prompt.split_whitespace().count() as u32,
            },
            timings: TimingStats {
                wall_ms: 1,
                tokens_per_sec: comp as f64 * 1000.0,
            },
        })
    }

    async fn chat_stream(&self, profile: &ModelProfile, req: ChatRequest) -> Result<ChatStream> {
        let resp = self.chat(profile, req).await?;
        let id = resp.id.clone();
        let model_id = resp.model.clone();
        let words: Vec<String> = resp
            .content
            .split_inclusive(' ')
            .map(|s| s.to_string())
            .collect();
        let last_idx = words.len().saturating_sub(1);
        let chunks = words.into_iter().enumerate().map(move |(i, piece)| {
            Ok(ChatChunk {
                id: id.clone(),
                model: model_id.clone(),
                delta: piece,
                finish_reason: if i == last_idx {
                    Some("stop".to_string())
                } else {
                    None
                },
            })
        });
        Ok(Box::pin(stream::iter(chunks)))
    }

    async fn embeddings(
        &self,
        profile: &ModelProfile,
        req: EmbeddingRequest,
    ) -> Result<EmbeddingResponse> {
        let embeddings = req
            .input
            .iter()
            .map(|s| vec![s.len() as f32 / 100.0, 0.25, 0.5, 0.75])
            .collect();
        Ok(EmbeddingResponse {
            model: profile.id.clone(),
            embeddings,
            prompt_tokens: req.input.len() as u32,
        })
    }
}

/// Proxies requests to an already-running OpenAI-compatible inference engine.
pub struct UpstreamProxyBackend {
    base_url: String,
    api_key: Option<String>,
    client: reqwest::Client,
}

impl UpstreamProxyBackend {
    pub fn new(base_url: impl Into<String>, api_key: Option<String>) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(600))
            .build()
            .expect("reqwest client");
        Self {
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key,
            client,
        }
    }
}

#[async_trait]
impl InferenceBackend for UpstreamProxyBackend {
    fn name(&self) -> &str {
        "upstream-openai"
    }

    async fn load_model(&self, _profile: &ModelProfile) -> Result<()> {
        Ok(())
    }

    async fn unload_model(&self, _model_id: &str) -> Result<()> {
        Ok(())
    }

    async fn worker_base_url(&self, _profile: &ModelProfile) -> Result<Option<String>> {
        Ok(Some(self.base_url.clone()))
    }

    async fn chat(&self, profile: &ModelProfile, req: ChatRequest) -> Result<ChatResponse> {
        let t0 = Instant::now();
        let url = format!("{}/v1/chat/completions", self.base_url);
        let mut body = json!({
            "model": profile.id,
            "messages": req.messages,
            "stream": false,
        });
        if let Some(mt) = req.max_tokens {
            body["max_tokens"] = json!(mt);
        }
        if let Some(temp) = req.temperature {
            body["temperature"] = json!(temp);
        }
        if let Some(tp) = req.top_p {
            body["top_p"] = json!(tp);
        }
        if let Some(stop) = req.stop {
            body["stop"] = json!(stop);
        }

        let mut builder = self.client.post(&url).json(&body);
        if let Some(key) = &self.api_key {
            builder = builder.bearer_auth(key);
        }
        let res = builder
            .send()
            .await
            .map_err(|e| CoreError::Inference(format!("upstream request failed: {e}")))?;

        if !res.status().is_success() {
            let status = res.status();
            let text = res.text().await.unwrap_or_default();
            return Err(CoreError::Inference(format!(
                "upstream HTTP {status}: {text}"
            )));
        }

        let val: serde_json::Value = res
            .json()
            .await
            .map_err(|e| CoreError::Inference(format!("invalid upstream json: {e}")))?;

        let wall_ms = t0.elapsed().as_millis() as u64;
        let content = val["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .to_string();
        let finish_reason = val["choices"][0]["finish_reason"]
            .as_str()
            .unwrap_or("stop")
            .to_string();
        let prompt_tokens = val["usage"]["prompt_tokens"].as_u64().unwrap_or(0) as u32;
        let completion_tokens = val["usage"]["completion_tokens"].as_u64().unwrap_or(0) as u32;
        let total_tokens = val["usage"]["total_tokens"]
            .as_u64()
            .unwrap_or((prompt_tokens + completion_tokens) as u64)
            as u32;
        let tps = if wall_ms > 0 {
            completion_tokens as f64 / (wall_ms as f64 / 1000.0)
        } else {
            0.0
        };

        Ok(ChatResponse {
            id: val["id"]
                .as_str()
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("chatcmpl-{}", Uuid::new_v4().simple())),
            model: profile.id.clone(),
            content,
            finish_reason,
            usage: UsageStats {
                prompt_tokens,
                completion_tokens,
                total_tokens,
            },
            timings: TimingStats {
                wall_ms,
                tokens_per_sec: tps,
            },
        })
    }

    async fn chat_stream(&self, profile: &ModelProfile, req: ChatRequest) -> Result<ChatStream> {
        let url = format!("{}/v1/chat/completions", self.base_url);
        let mut body = json!({
            "model": profile.id,
            "messages": req.messages,
            "stream": true,
        });
        if let Some(mt) = req.max_tokens {
            body["max_tokens"] = json!(mt);
        }
        if let Some(temp) = req.temperature {
            body["temperature"] = json!(temp);
        }

        let mut builder = self.client.post(&url).json(&body);
        if let Some(key) = &self.api_key {
            builder = builder.bearer_auth(key);
        }
        let res = builder
            .send()
            .await
            .map_err(|e| CoreError::Inference(format!("upstream stream failed: {e}")))?;

        if !res.status().is_success() {
            let status = res.status();
            let text = res.text().await.unwrap_or_default();
            return Err(CoreError::Inference(format!(
                "upstream HTTP {status}: {text}"
            )));
        }

        let model_id = profile.id.clone();
        let fallback_id = format!("chatcmpl-{}", Uuid::new_v4().simple());
        let byte_stream = res.bytes_stream();

        // Stateful SSE line buffer so JSON events split across TCP chunks are never dropped.
        let parsed = stream::unfold(
            (byte_stream, Vec::<u8>::new(), model_id, fallback_id, false),
            |(mut bs, mut buf, model_id, fallback_id, mut done)| async move {
                loop {
                    if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                        let line_bytes: Vec<u8> = buf.drain(..=pos).collect();
                        let line = String::from_utf8_lossy(&line_bytes);
                        if let Some(chunk) = parse_sse_data_line(&line, &model_id, &fallback_id) {
                            return Some((Ok(chunk), (bs, buf, model_id, fallback_id, done)));
                        }
                        continue;
                    }
                    if done {
                        if !buf.is_empty() {
                            let tail = String::from_utf8_lossy(&buf).into_owned();
                            buf.clear();
                            if let Some(chunk) = parse_sse_data_line(&tail, &model_id, &fallback_id)
                            {
                                return Some((Ok(chunk), (bs, buf, model_id, fallback_id, true)));
                            }
                        }
                        return None;
                    }
                    match bs.next().await {
                        Some(Ok(bytes)) => buf.extend_from_slice(&bytes),
                        Some(Err(e)) => {
                            return Some((
                                Err(CoreError::Inference(format!("stream read error: {e}"))),
                                (bs, buf, model_id, fallback_id, true),
                            ));
                        }
                        None => {
                            done = true;
                        }
                    }
                }
            },
        );

        Ok(Box::pin(parsed))
    }

    async fn embeddings(
        &self,
        profile: &ModelProfile,
        req: EmbeddingRequest,
    ) -> Result<EmbeddingResponse> {
        let url = format!("{}/v1/embeddings", self.base_url);
        let mut builder = self.client.post(&url).json(&json!({
            "model": profile.id,
            "input": req.input,
        }));
        if let Some(key) = &self.api_key {
            builder = builder.bearer_auth(key);
        }
        let res = builder
            .send()
            .await
            .map_err(|e| CoreError::Inference(format!("upstream embeddings failed: {e}")))?;
        if !res.status().is_success() {
            let status = res.status();
            let text = res.text().await.unwrap_or_default();
            return Err(CoreError::Inference(format!(
                "embeddings HTTP {status}: {text}"
            )));
        }
        let v: serde_json::Value = res
            .json()
            .await
            .map_err(|e| CoreError::Inference(format!("invalid embeddings json: {e}")))?;
        let embeddings = v["data"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .map(|row| {
                row["embedding"]
                    .as_array()
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .filter_map(|x| x.as_f64().map(|f| f as f32))
                    .collect()
            })
            .collect();
        Ok(EmbeddingResponse {
            model: profile.id.clone(),
            embeddings,
            prompt_tokens: v["usage"]["prompt_tokens"].as_u64().unwrap_or(0) as u32,
        })
    }
}

pub(crate) fn parse_sse_data_line(
    raw_line: &str,
    model_id: &str,
    fallback_id: &str,
) -> Option<ChatChunk> {
    let line = raw_line.trim();
    let payload = line.strip_prefix("data:")?.trim();
    if payload.is_empty() || payload == "[DONE]" {
        return None;
    }
    let v = serde_json::from_str::<serde_json::Value>(payload).ok()?;
    let delta = v["choices"][0]["delta"]["content"]
        .as_str()
        .unwrap_or("")
        .to_string();
    let finish = v["choices"][0]["finish_reason"]
        .as_str()
        .map(|s| s.to_string());
    if delta.is_empty() && finish.is_none() {
        return None;
    }
    Some(ChatChunk {
        id: v["id"]
            .as_str()
            .map(|s| s.to_string())
            .unwrap_or_else(|| fallback_id.to_string()),
        model: model_id.to_string(),
        delta,
        finish_reason: finish,
    })
}

struct ManagedWorker {
    port: u16,
    child: Child,
}

/// Manages per-model `llama-server` child processes (Intel SYCL F16, Vulkan, ROCm,
/// CUDA, Metal) with full per-model profile flags and clean VRAM release on unload.
pub struct LlamaWorkerBackend {
    binary: PathBuf,
    backend_label: String,
    workers: Arc<Mutex<HashMap<String, ManagedWorker>>>,
    /// Serialize worker spawns so two concurrent requests for the same model don't double-load.
    spawn_lock: Arc<Mutex<()>>,
}

impl LlamaWorkerBackend {
    pub fn new(binary: PathBuf) -> Self {
        let gpu_tag = std::env::var("KULLAMA_GPU_BACKEND").unwrap_or_else(|_| "auto".to_string());
        Self {
            binary,
            backend_label: format!("llama-worker-{gpu_tag}"),
            workers: Arc::new(Mutex::new(HashMap::new())),
            spawn_lock: Arc::new(Mutex::new(())),
        }
    }

    fn pick_free_port() -> Result<u16> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        Ok(listener.local_addr()?.port())
    }

    async fn ensure_worker(&self, profile: &ModelProfile) -> Result<String> {
        {
            let mut guard = self.workers.lock().await;
            if let Some(w) = guard.get_mut(&profile.id) {
                match w.child.try_wait() {
                    Ok(None) => return Ok(format!("http://127.0.0.1:{}", w.port)),
                    _ => {
                        warn!(model = %profile.id, "previous llama-server worker exited; respawning");
                        guard.remove(&profile.id);
                    }
                }
            }
        }

        let _guard_spawn = self.spawn_lock.lock().await;
        // Double-check after acquiring spawn_lock.
        {
            let guard = self.workers.lock().await;
            if let Some(w) = guard.get(&profile.id) {
                return Ok(format!("http://127.0.0.1:{}", w.port));
            }
        }

        let port = Self::pick_free_port()?;
        let mut cmd = Command::new(&self.binary);
        cmd.kill_on_drop(true);
        cmd.arg("--host")
            .arg("127.0.0.1")
            .arg("--port")
            .arg(port.to_string())
            .arg("-m")
            .arg(&profile.path)
            .arg("--alias")
            .arg(&profile.id)
            .arg("-c")
            .arg(profile.context_size.to_string())
            .arg("-b")
            .arg(profile.batch_size.to_string())
            .arg("-np")
            .arg(profile.parallel.to_string())
            .arg("-ngl")
            .arg(profile.gpu_layers.to_string());

        if profile.kind == ModelKind::Embedding {
            cmd.arg("--embeddings");
            if let Some(pool) = &profile.pooling {
                cmd.arg("--pooling").arg(pool);
            }
        } else {
            if profile.use_jinja {
                cmd.arg("--jinja");
            }
            if let Some(mmproj) = &profile.mmproj {
                if mmproj.exists() {
                    cmd.arg("--mmproj").arg(mmproj);
                }
            }
            if let Some(budget) = profile.reasoning_budget {
                cmd.arg("--reasoning-budget").arg(budget.to_string());
                if profile.reasoning_format.is_none() {
                    cmd.arg("--reasoning-format").arg("auto");
                }
            }
            if let Some(fmt) = &profile.reasoning_format {
                cmd.arg("--reasoning-format").arg(fmt);
            }
            if let Some(t) = profile.temperature {
                cmd.arg("--temp").arg(t.to_string());
            }
            if let Some(tp) = profile.top_p {
                cmd.arg("--top-p").arg(tp.to_string());
            }
            if let Some(tk) = profile.top_k {
                cmd.arg("--top-k").arg(tk.to_string());
            }
        }

        if profile.flash_attn {
            cmd.arg("-fa").arg("on");
        }
        if let Some(ctk) = &profile.cache_type_k {
            cmd.arg("-ctk").arg(ctk);
        }
        if let Some(ctv) = &profile.cache_type_v {
            cmd.arg("-ctv").arg(ctv);
        }

        cmd.stdout(Stdio::inherit()).stderr(Stdio::inherit());
        info!(
            model = %profile.id,
            port,
            ctx = profile.context_size,
            batch = profile.batch_size,
            parallel = profile.parallel,
            vram_est_mb = profile.estimated_vram_mb,
            binary = %self.binary.display(),
            "spawning llama-server worker"
        );

        let mut child = cmd.spawn().map_err(|e| {
            CoreError::BackendUnavailable(format!("failed to spawn {}: {e}", self.binary.display()))
        })?;

        // Poll /health until ready (up to 180s for large 26B GGUF load + SYCL init).
        let health_url = format!("http://127.0.0.1:{port}/health");
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(2))
            .build()
            .expect("health client");
        let mut ready = false;
        for _ in 0..360 {
            if let Ok(Some(status)) = child.try_wait() {
                return Err(CoreError::BackendUnavailable(format!(
                    "llama-server worker for '{}' exited prematurely ({status})",
                    profile.id
                )));
            }
            if let Ok(resp) = client.get(&health_url).send().await {
                if resp.status().is_success() {
                    ready = true;
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
        if !ready {
            let _ = child.kill().await;
            return Err(CoreError::BackendUnavailable(format!(
                "worker for '{}' timed out waiting for /health on port {port}",
                profile.id
            )));
        }

        let base = format!("http://127.0.0.1:{port}");
        self.workers
            .lock()
            .await
            .insert(profile.id.clone(), ManagedWorker { port, child });
        info!(model = %profile.id, port, "llama-server worker ready");
        Ok(base)
    }
}

#[async_trait]
impl InferenceBackend for LlamaWorkerBackend {
    fn name(&self) -> &str {
        &self.backend_label
    }

    async fn load_model(&self, profile: &ModelProfile) -> Result<()> {
        let _ = self.ensure_worker(profile).await?;
        Ok(())
    }

    async fn unload_model(&self, model_id: &str) -> Result<()> {
        let mut guard = self.workers.lock().await;
        if let Some(mut worker) = guard.remove(model_id) {
            info!(model = %model_id, port = worker.port, "unloading llama-server worker to free VRAM");
            let _ = worker.child.kill().await;
            let _ = worker.child.wait().await;
        }
        Ok(())
    }

    async fn worker_base_url(&self, profile: &ModelProfile) -> Result<Option<String>> {
        Ok(Some(self.ensure_worker(profile).await?))
    }

    async fn chat(&self, profile: &ModelProfile, req: ChatRequest) -> Result<ChatResponse> {
        let base = self.ensure_worker(profile).await?;
        UpstreamProxyBackend::new(base, None)
            .chat(profile, req)
            .await
    }

    async fn chat_stream(&self, profile: &ModelProfile, req: ChatRequest) -> Result<ChatStream> {
        let base = self.ensure_worker(profile).await?;
        UpstreamProxyBackend::new(base, None)
            .chat_stream(profile, req)
            .await
    }

    async fn embeddings(
        &self,
        profile: &ModelProfile,
        req: EmbeddingRequest,
    ) -> Result<EmbeddingResponse> {
        let base = self.ensure_worker(profile).await?;
        UpstreamProxyBackend::new(base, None)
            .embeddings(profile, req)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_line_parser_handles_chunks_and_done() {
        assert!(parse_sse_data_line("", "m", "fb").is_none());
        assert!(parse_sse_data_line(": keepalive", "m", "fb").is_none());
        assert!(parse_sse_data_line("data: [DONE]", "m", "fb").is_none());

        let chunk = parse_sse_data_line(
            r#"data: {"id":"cmpl-1","choices":[{"delta":{"content":"hello"},"finish_reason":null}]}"#,
            "demo",
            "fb",
        )
        .expect("chunk");
        assert_eq!(chunk.id, "cmpl-1");
        assert_eq!(chunk.model, "demo");
        assert_eq!(chunk.delta, "hello");
        assert!(chunk.finish_reason.is_none());
    }
}
