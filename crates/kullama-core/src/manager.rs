//! Model registry + declarative profiles + VRAM-budget LRU eviction + 5-min idle watchdog
//! + integrated Whisper STT and Piper TTS audio dispatch.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use futures::StreamExt;
use tokio::sync::RwLock;
use tracing::{info, warn};

use crate::audio::AudioRuntime;
use crate::backend::{ChatStream, InferenceBackend};
use crate::config::{ModelKind, ModelProfile};
use crate::discovery::{discover_models, DiscoveryConfig};
use crate::hardware::{detect_hardware, HardwareInfo};
use crate::types::*;

#[derive(Debug, Clone)]
pub struct ManagerConfig {
    pub discovery: DiscoveryConfig,
    /// Declarative per-model profiles (from `kullama.toml`).
    pub profiles: Vec<ModelProfile>,
    /// Unload idle GPU models after N seconds (default 300s, matching LocalAI hardening).
    pub idle_unload_secs: u64,
    /// Hard VRAM budget in MiB before LRU eviction runs (default 29500 MiB for 32 GiB Arc Pro B70).
    pub vram_budget_mb: u64,
    /// Optional hard cap on concurrently resident models (0 = governed by `vram_budget_mb`).
    pub max_loaded_models: usize,
    pub context_size: u32,
    pub gpu_layers: i32,
    pub audio: AudioRuntime,
}

impl Default for ManagerConfig {
    fn default() -> Self {
        Self {
            discovery: DiscoveryConfig::default(),
            profiles: Vec::new(),
            idle_unload_secs: 300,
            vram_budget_mb: 29_500,
            max_loaded_models: 0,
            context_size: 8192,
            gpu_layers: 999,
            audio: AudioRuntime::default(),
        }
    }
}

#[derive(Debug, Clone)]
struct ResidentEntry {
    info: LoadedModelInfo,
    estimated_vram_mb: u64,
    in_flight: usize,
}

/// RAII lease keeping a loaded model pinned against LRU / idle eviction while
/// an inference or streaming response is actively running. On drop, decrements
/// `in_flight` and refreshes `last_used`.
pub struct RequestLease {
    manager: Arc<ModelManager>,
    model_id: String,
    active: bool,
}

impl RequestLease {
    fn new(manager: Arc<ModelManager>, model_id: String, active: bool) -> Self {
        Self {
            manager,
            model_id,
            active,
        }
    }
}

impl Drop for RequestLease {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        if let Ok(mut loaded) = self.manager.loaded.try_write() {
            if let Some(entry) = loaded.get_mut(&self.model_id) {
                entry.in_flight = entry.in_flight.saturating_sub(1);
                entry.info.last_used = Utc::now();
            }
            return;
        }
        let manager = self.manager.clone();
        let model_id = self.model_id.clone();
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(async move {
                let mut loaded = manager.loaded.write().await;
                if let Some(entry) = loaded.get_mut(&model_id) {
                    entry.in_flight = entry.in_flight.saturating_sub(1);
                    entry.info.last_used = Utc::now();
                }
            });
        }
    }
}

pub struct ModelManager {
    config: ManagerConfig,
    backend: Arc<dyn InferenceBackend>,
    hardware: HardwareInfo,
    /// Explicit profiles by canonical ID and alias.
    profiles: RwLock<HashMap<String, ModelProfile>>,
    /// Canonical list of all available models (profiles + auto-discovered GGUFs).
    discovered: RwLock<HashMap<String, DiscoveredModel>>,
    /// Currently loaded GPU workers with VRAM footprint + last-used timestamp.
    loaded: RwLock<HashMap<String, ResidentEntry>>,
}

impl ModelManager {
    pub fn new(config: ManagerConfig, backend: Arc<dyn InferenceBackend>) -> Arc<Self> {
        let hardware = detect_hardware();
        let (profiles_map, discovered_map) = Self::build_catalog(&config);

        let mgr = Arc::new(Self {
            config,
            backend,
            hardware,
            profiles: RwLock::new(profiles_map),
            discovered: RwLock::new(discovered_map),
            loaded: RwLock::new(HashMap::new()),
        });

        if mgr.config.idle_unload_secs > 0 {
            let weak = Arc::downgrade(&mgr);
            let ttl = mgr.config.idle_unload_secs;
            tokio::spawn(async move {
                let mut interval = tokio::time::interval(Duration::from_secs(10));
                loop {
                    interval.tick().await;
                    let Some(this) = weak.upgrade() else { break };
                    this.evict_idle(ttl).await;
                }
            });
        }

        mgr
    }

    fn build_catalog(
        config: &ManagerConfig,
    ) -> (
        HashMap<String, ModelProfile>,
        HashMap<String, DiscoveredModel>,
    ) {
        let mut profiles_map = HashMap::new();
        let mut discovered_map = HashMap::new();

        // 1. Register explicit profiles first (exact names & hardened flags take precedence).
        for p in &config.profiles {
            profiles_map.insert(p.id.clone(), p.clone());
            profiles_map.insert(p.id.to_ascii_lowercase(), p.clone());
            for a in &p.aliases {
                profiles_map.insert(a.clone(), p.clone());
                profiles_map.insert(a.to_ascii_lowercase(), p.clone());
            }
            discovered_map.insert(p.id.clone(), p.to_discovered());
        }

        // 2. Layer Shimmy-style auto-discovered GGUFs (skip files already bound to a profile).
        let profile_paths: Vec<_> = config.profiles.iter().map(|p| p.path.clone()).collect();
        for m in discover_models(&config.discovery) {
            if profile_paths.iter().any(|pp| pp == &m.path) {
                continue;
            }
            discovered_map
                .entry(m.id.clone())
                .or_insert_with(|| m.clone());
            profiles_map.entry(m.id.clone()).or_insert_with(|| {
                ModelProfile::from_discovered(&m, config.context_size, config.gpu_layers)
            });
        }

        (profiles_map, discovered_map)
    }

    pub fn hardware(&self) -> &HardwareInfo {
        &self.hardware
    }

    pub fn backend_name(&self) -> &str {
        self.backend.name()
    }

    pub fn vram_budget_mb(&self) -> u64 {
        self.config.vram_budget_mb
    }

    pub async fn used_vram_mb(&self) -> u64 {
        self.loaded
            .read()
            .await
            .values()
            .map(|r| r.estimated_vram_mb)
            .sum()
    }

    pub async fn refresh_discovery(&self) -> Vec<DiscoveredModel> {
        let (p_map, d_map) = Self::build_catalog(&self.config);
        *self.profiles.write().await = p_map;
        let list: Vec<_> = d_map.values().cloned().collect();
        *self.discovered.write().await = d_map;
        list
    }

    pub async fn list_discovered(&self) -> Vec<DiscoveredModel> {
        let guard = self.discovered.read().await;
        let mut list: Vec<_> = guard.values().cloned().collect();
        list.sort_by(|a, b| a.id.cmp(&b.id));
        list
    }

    pub async fn list_loaded(&self) -> Vec<LoadedModelInfo> {
        let guard = self.loaded.read().await;
        guard.values().map(|r| r.info.clone()).collect()
    }

    pub async fn resolve_profile(&self, name: &str) -> Result<ModelProfile> {
        let guard = self.profiles.read().await;
        if let Some(p) = guard.get(name) {
            return Ok(p.clone());
        }
        let lower = name.to_ascii_lowercase();
        if let Some(p) = guard.get(&lower) {
            return Ok(p.clone());
        }
        if let Some(p) = guard
            .values()
            .find(|p| p.id.to_ascii_lowercase().contains(&lower))
        {
            return Ok(p.clone());
        }
        // Allow virtual pass-through for upstream proxy or mock mode.
        if matches!(self.backend.name(), "upstream-openai" | "mock") {
            return Ok(ModelProfile {
                id: name.to_string(),
                path: Default::default(),
                kind: ModelKind::Llm,
                mmproj: None,
                context_size: self.config.context_size,
                batch_size: 512,
                parallel: 1,
                gpu_layers: self.config.gpu_layers,
                flash_attn: false,
                cache_type_k: None,
                cache_type_v: None,
                use_jinja: true,
                pooling: None,
                reasoning_budget: None,
                reasoning_format: None,
                temperature: None,
                top_p: None,
                top_k: None,
                estimated_vram_mb: 0,
                aliases: Vec::new(),
            });
        }
        Err(CoreError::ModelNotFound(name.to_string()))
    }

    pub async fn ensure_loaded(&self, profile: &ModelProfile) -> Result<()> {
        self.ensure_loaded_inner(profile, false).await
    }

    async fn ensure_loaded_inner(&self, profile: &ModelProfile, pin_in_flight: bool) -> Result<()> {
        // Audio models (Whisper CPU / Piper CPU) run on demand without consuming GPU slots.
        if matches!(profile.kind, ModelKind::Whisper | ModelKind::Piper) {
            return Ok(());
        }

        // Fast path: already loaded -> bump last_used & optionally pin in-flight atomically.
        {
            let mut loaded = self.loaded.write().await;
            if let Some(entry) = loaded.get_mut(&profile.id) {
                entry.info.last_used = Utc::now();
                entry.info.requests_served += 1;
                if pin_in_flight {
                    entry.in_flight += 1;
                }
                return Ok(());
            }
        }

        // Evict idle LRU models until incoming model fits inside `vram_budget_mb` and `max_loaded_models`.
        // Never evict a model currently serving an active in-flight request.
        let to_evict = {
            let mut loaded = self.loaded.write().await;
            let mut evict_ids = Vec::new();
            loop {
                let used: u64 = loaded.values().map(|r| r.estimated_vram_mb).sum();
                let over_vram = self.config.vram_budget_mb > 0
                    && !loaded.is_empty()
                    && used + profile.estimated_vram_mb > self.config.vram_budget_mb;
                let over_count = self.config.max_loaded_models > 0
                    && loaded.len() >= self.config.max_loaded_models;
                if !over_vram && !over_count {
                    break;
                }
                if let Some(oldest_id) = loaded
                    .iter()
                    .filter(|(_, v)| v.in_flight == 0)
                    .min_by_key(|(_, v)| v.info.last_used)
                    .map(|(k, _)| k.clone())
                {
                    loaded.remove(&oldest_id);
                    evict_ids.push(oldest_id);
                } else {
                    return Err(CoreError::BackendUnavailable(format!(
                        "VRAM budget ({} MiB) busy: cannot load '{}' ({} MiB) while all loaded models have active in-flight requests",
                        self.config.vram_budget_mb, profile.id, profile.estimated_vram_mb
                    )));
                }
            }
            evict_ids
        };

        for evicted in to_evict {
            info!(
                evicted = %evicted,
                incoming = %profile.id,
                incoming_vram_mb = profile.estimated_vram_mb,
                budget_mb = self.config.vram_budget_mb,
                "evicting idle LRU GPU model to stay within VRAM budget"
            );
            let _ = self.backend.unload_model(&evicted).await;
        }

        self.backend.load_model(profile).await?;
        let now = Utc::now();
        let mut loaded = self.loaded.write().await;
        if let Some(existing) = loaded.get_mut(&profile.id) {
            existing.info.last_used = now;
            existing.info.requests_served += 1;
            if pin_in_flight {
                existing.in_flight += 1;
            }
        } else {
            loaded.insert(
                profile.id.clone(),
                ResidentEntry {
                    info: LoadedModelInfo {
                        id: profile.id.clone(),
                        backend: self.backend.name().to_string(),
                        path: if profile.path.as_os_str().is_empty() {
                            None
                        } else {
                            Some(profile.path.clone())
                        },
                        loaded_at: now,
                        last_used: now,
                        requests_served: 1,
                        context_size: profile.context_size,
                        gpu_layers: profile.gpu_layers,
                    },
                    estimated_vram_mb: profile.estimated_vram_mb,
                    in_flight: usize::from(pin_in_flight),
                },
            );
        }
        Ok(())
    }

    /// Ensure `profile` is loaded and acquire an RAII `RequestLease` protecting it
    /// from idle or LRU eviction until the request (including streaming) finishes.
    pub async fn acquire_lease(self: &Arc<Self>, profile: &ModelProfile) -> Result<RequestLease> {
        let track = !matches!(profile.kind, ModelKind::Whisper | ModelKind::Piper);
        self.ensure_loaded_inner(profile, track).await?;
        Ok(RequestLease::new(self.clone(), profile.id.clone(), track))
    }

    pub async fn unload(&self, model_id: &str) -> Result<()> {
        self.backend.unload_model(model_id).await?;
        self.loaded.write().await.remove(model_id);
        Ok(())
    }

    /// Cleanly terminate and reap all resident worker processes (called on SIGTERM/SIGINT).
    pub async fn unload_all(&self) {
        let ids: Vec<String> = {
            let mut loaded = self.loaded.write().await;
            loaded.drain().map(|(id, _)| id).collect()
        };
        for id in ids {
            info!(model = %id, "unloading resident model during shutdown");
            if let Err(e) = self.backend.unload_model(&id).await {
                warn!(model = %id, error = %e, "shutdown unload error");
            }
        }
    }

    /// Return the direct loopback URL of a loaded `llama-server` worker along with
    /// an RAII `RequestLease` that keeps the worker pinned until dropped.
    pub async fn acquire_worker_lease(
        self: &Arc<Self>,
        model_name: &str,
    ) -> Result<(ModelProfile, Option<String>, RequestLease)> {
        let profile = self.resolve_profile(model_name).await?;
        let lease = self.acquire_lease(&profile).await?;
        let url = self.backend.worker_base_url(&profile).await?;
        Ok((profile, url, lease))
    }

    /// Return the direct loopback URL of a loaded `llama-server` worker so
    /// `kullama-server` can proxy multimodal / tool-calling / streaming JSON losslessly.
    pub async fn worker_url_for(&self, model_name: &str) -> Result<(ModelProfile, Option<String>)> {
        let profile = self.resolve_profile(model_name).await?;
        self.ensure_loaded(&profile).await?;
        let url = self.backend.worker_base_url(&profile).await?;
        Ok((profile, url))
    }

    pub async fn chat(self: &Arc<Self>, req: ChatRequest) -> Result<ChatResponse> {
        let profile = self.resolve_profile(&req.model).await?;
        let _lease = self.acquire_lease(&profile).await?;
        self.backend.chat(&profile, req).await
    }

    pub async fn chat_stream(self: &Arc<Self>, req: ChatRequest) -> Result<ChatStream> {
        let profile = self.resolve_profile(&req.model).await?;
        let lease = self.acquire_lease(&profile).await?;
        let inner = self.backend.chat_stream(&profile, req).await?;
        let leased = inner.map(move |item| {
            let _keep_alive = &lease;
            item
        });
        Ok(Box::pin(leased))
    }

    pub async fn embeddings(self: &Arc<Self>, req: EmbeddingRequest) -> Result<EmbeddingResponse> {
        let profile = self.resolve_profile(&req.model).await?;
        let _lease = self.acquire_lease(&profile).await?;
        self.backend.embeddings(&profile, req).await
    }

    /// OpenAI `/v1/audio/transcriptions` backed by `whisper-cli` + `ffmpeg`.
    pub async fn transcribe(
        &self,
        model_name: &str,
        audio_bytes: &[u8],
        filename: &str,
        language: Option<&str>,
    ) -> Result<String> {
        let profile = self.resolve_profile(model_name).await?;
        if profile.kind != ModelKind::Whisper {
            return Err(CoreError::Inference(format!(
                "model '{}' is not a whisper transcription model",
                profile.id
            )));
        }
        self.config
            .audio
            .transcribe(&profile.path, audio_bytes, filename, language)
            .await
    }

    /// OpenAI `/v1/audio/speech` backed by `piper`.
    pub async fn synthesize(&self, model_name: &str, input_text: &str) -> Result<Vec<u8>> {
        let profile = self.resolve_profile(model_name).await?;
        if profile.kind != ModelKind::Piper {
            return Err(CoreError::Inference(format!(
                "model '{}' is not a piper TTS model",
                profile.id
            )));
        }
        self.config
            .audio
            .synthesize(&profile.path, input_text)
            .await
    }

    pub(crate) async fn evict_idle(&self, ttl_secs: u64) {
        let now = Utc::now();
        let expired: Vec<String> = {
            let mut loaded = self.loaded.write().await;
            let ids: Vec<String> = loaded
                .iter()
                .filter(|(_, entry)| {
                    entry.in_flight == 0
                        && (now - entry.info.last_used).num_seconds() >= ttl_secs as i64
                })
                .map(|(id, _)| id.clone())
                .collect();
            for id in &ids {
                loaded.remove(id);
            }
            ids
        };
        for id in expired {
            info!(model = %id, ttl_secs, "idle watchdog unloading model to free GPU VRAM");
            if let Err(e) = self.backend.unload_model(&id).await {
                warn!(model = %id, error = %e, "idle unload error");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::MockBackend;

    fn make_profile(id: &str, vram_mb: u64) -> ModelProfile {
        ModelProfile {
            id: id.to_string(),
            path: Default::default(),
            kind: ModelKind::Llm,
            mmproj: None,
            context_size: 4096,
            batch_size: 512,
            parallel: 1,
            gpu_layers: 999,
            flash_attn: false,
            cache_type_k: None,
            cache_type_v: None,
            use_jinja: true,
            pooling: None,
            reasoning_budget: None,
            reasoning_format: None,
            temperature: None,
            top_p: None,
            top_k: None,
            estimated_vram_mb: vram_mb,
            aliases: Vec::new(),
        }
    }

    #[tokio::test]
    async fn in_flight_lease_blocks_eviction_until_dropped() {
        let p1 = make_profile("big-a", 8_000);
        let p2 = make_profile("big-b", 8_000);
        let mgr = ModelManager::new(
            ManagerConfig {
                discovery: DiscoveryConfig {
                    extra_dirs: Vec::new(),
                    include_defaults: false,
                    max_depth: 1,
                },
                profiles: vec![p1.clone(), p2.clone()],
                idle_unload_secs: 0,
                vram_budget_mb: 10_000,
                max_loaded_models: 0,
                ..Default::default()
            },
            Arc::new(MockBackend),
        );

        // Pin big-a with an active lease.
        let lease = mgr.acquire_lease(&p1).await.unwrap();
        assert_eq!(mgr.used_vram_mb().await, 8_000);

        // Idle watchdog must NOT evict big-a while lease is held.
        mgr.evict_idle(0).await;
        assert_eq!(mgr.list_loaded().await.len(), 1);

        // Loading big-b (which exceeds 10 GiB budget) must refuse rather than kill active big-a.
        let err = mgr
            .acquire_lease(&p2)
            .await
            .err()
            .expect("expected busy VRAM error");
        assert!(err.to_string().contains("VRAM budget"));

        // Release lease -> now big-b can evict idle big-a cleanly.
        drop(lease);
        let _lease2 = mgr.acquire_lease(&p2).await.unwrap();
        let loaded = mgr.list_loaded().await;
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].id, "big-b");

        // Graceful shutdown unloads everything.
        drop(_lease2);
        mgr.unload_all().await;
        assert!(mgr.list_loaded().await.is_empty());
    }
}
