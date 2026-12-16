//! Declarative per-model configuration (`kullama.toml`) layered on top of
//! Shimmy-style zero-config GGUF auto-discovery.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::types::{CoreError, DiscoveredModel, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelKind {
    #[default]
    Llm,
    Embedding,
    Whisper,
    Piper,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelProfile {
    /// Exact model alias exposed on `/v1/models`, `/api/tags`, etc.
    pub id: String,
    /// Full path to the `.gguf`, `.bin` (whisper), or `.onnx` (piper) model file.
    pub path: PathBuf,
    #[serde(default)]
    pub kind: ModelKind,
    /// Optional multimodal projector (`mmproj*.gguf`) for vision/audio LLMs.
    #[serde(default)]
    pub mmproj: Option<PathBuf>,
    #[serde(default = "default_ctx")]
    pub context_size: u32,
    #[serde(default = "default_batch")]
    pub batch_size: u32,
    #[serde(default = "default_parallel")]
    pub parallel: u32,
    #[serde(default = "default_gpu_layers")]
    pub gpu_layers: i32,
    #[serde(default)]
    pub flash_attn: bool,
    #[serde(default)]
    pub cache_type_k: Option<String>,
    #[serde(default)]
    pub cache_type_v: Option<String>,
    #[serde(default = "default_true")]
    pub use_jinja: bool,
    /// Pooling mode for embedding models (e.g. `"last"`, `"mean"`, `"cls"`).
    #[serde(default)]
    pub pooling: Option<String>,
    /// Default reasoning budget (`Some(0)` disables thinking by default, matching
    /// LocalAI's `reasoning_effort: none` for MedGemma 2).
    #[serde(default)]
    pub reasoning_budget: Option<i32>,
    /// Reasoning tag parser (e.g. `"deepseek"` for Nanbeige4.3-3B).
    #[serde(default)]
    pub reasoning_format: Option<String>,
    /// Default sampling overrides.
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    /// Estimated GPU VRAM footprint in MiB used by the VRAM budget watchdog.
    #[serde(default)]
    pub estimated_vram_mb: u64,
    /// Optional extra aliases that map to this profile (e.g. `"nanbeige"` -> `"nanbeige4.3-3b"`).
    #[serde(default)]
    pub aliases: Vec<String>,
}

fn default_ctx() -> u32 {
    8192
}
fn default_batch() -> u32 {
    512
}
fn default_parallel() -> u32 {
    1
}
fn default_gpu_layers() -> i32 {
    999
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RuntimeConfig {
    /// Total GPU VRAM budget in MiB before LRU eviction runs (e.g. 29500 for 32 GiB Arc Pro B70).
    #[serde(default = "default_vram_budget_mb")]
    pub vram_budget_mb: u64,
    /// Unload idle GPU models after N seconds (0 disables).
    #[serde(default = "default_idle_secs")]
    pub idle_unload_secs: u64,
    /// Path to `llama-server` binary.
    #[serde(default)]
    pub llama_server_bin: Option<PathBuf>,
    /// Path to `whisper-cli` binary.
    #[serde(default)]
    pub whisper_bin: Option<PathBuf>,
    /// Path to `piper` binary.
    #[serde(default)]
    pub piper_bin: Option<PathBuf>,
    /// Path to `espeak-ng-data` directory for Piper TTS.
    #[serde(default)]
    pub espeak_data_dir: Option<PathBuf>,
    /// Extra directories to auto-discover GGUFs from.
    #[serde(default)]
    pub models_dirs: Vec<PathBuf>,
}

fn default_vram_budget_mb() -> u64 {
    29_500
}
fn default_idle_secs() -> u64 {
    300
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct KullamaConfig {
    #[serde(default)]
    pub runtime: RuntimeConfig,
    #[serde(default)]
    pub models: Vec<ModelProfile>,
}

impl KullamaConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)?;
        toml::from_str(&raw).map_err(|e| {
            CoreError::Inference(format!("invalid kullama.toml ({}): {e}", path.display()))
        })
    }

    pub fn profile_map(&self) -> HashMap<String, ModelProfile> {
        let mut map = HashMap::new();
        for p in &self.models {
            map.insert(p.id.clone(), p.clone());
            map.insert(p.id.to_ascii_lowercase(), p.clone());
            for a in &p.aliases {
                map.insert(a.clone(), p.clone());
                map.insert(a.to_ascii_lowercase(), p.clone());
            }
        }
        map
    }
}

impl ModelProfile {
    pub fn from_discovered(m: &DiscoveredModel, default_ctx: u32, default_gpu_layers: i32) -> Self {
        let size_mb = m.size_bytes / (1024 * 1024);
        // Heuristic VRAM estimate: file size + 25% KV/compute buffer overhead.
        let est_vram = ((size_mb as f64) * 1.25).ceil() as u64 + 512;
        Self {
            id: m.id.clone(),
            path: m.path.clone(),
            kind: if m.id.contains("embed") {
                ModelKind::Embedding
            } else {
                ModelKind::Llm
            },
            mmproj: m.mmproj.clone(),
            context_size: default_ctx,
            batch_size: 512,
            parallel: 1,
            gpu_layers: default_gpu_layers,
            flash_attn: false,
            cache_type_k: None,
            cache_type_v: None,
            use_jinja: true,
            pooling: if m.id.contains("embed") {
                Some("last".to_string())
            } else {
                None
            },
            reasoning_budget: None,
            reasoning_format: None,
            temperature: None,
            top_p: None,
            top_k: None,
            estimated_vram_mb: est_vram,
            aliases: Vec::new(),
        }
    }

    pub fn to_discovered(&self) -> DiscoveredModel {
        let size_bytes = std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0);
        DiscoveredModel {
            id: self.id.clone(),
            path: self.path.clone(),
            source: format!("profile:{:?}", self.kind).to_ascii_lowercase(),
            size_bytes,
            quantization: None,
            gguf_version: None,
            mmproj: self.mmproj.clone(),
        }
    }
}
