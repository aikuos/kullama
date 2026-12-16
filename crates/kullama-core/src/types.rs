use std::path::PathBuf;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("model not found: {0}")]
    ModelNotFound(String),
    #[error("backend unavailable: {0}")]
    BackendUnavailable(String),
    #[error("inference failed: {0}")]
    Inference(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, CoreError>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredModel {
    /// Friendly identifier exposed via `/v1/models` and `/api/tags`.
    pub id: String,
    /// Full filesystem path to the `.gguf` (or Ollama blob) file.
    pub path: PathBuf,
    /// Source bucket (`kuos`, `localai`, `ollama`, `huggingface`, `local`, `custom`).
    pub source: String,
    /// File size in bytes.
    pub size_bytes: u64,
    /// Parsed quantization suffix if detectable (e.g. `Q4_K_XL`, `Q8_0`).
    pub quantization: Option<String>,
    /// GGUF format version read from file header (usually 2 or 3).
    pub gguf_version: Option<u32>,
    /// Optional multimodal projector (`mmproj*.gguf`) found alongside the model.
    pub mmproj: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedModelInfo {
    pub id: String,
    pub backend: String,
    pub path: Option<PathBuf>,
    pub loaded_at: DateTime<Utc>,
    pub last_used: DateTime<Utc>,
    pub requests_served: u64,
    pub context_size: u32,
    pub gpu_layers: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: MessageContent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<serde_json::Value>),
}

impl Default for MessageContent {
    fn default() -> Self {
        Self::Text(String::new())
    }
}

impl MessageContent {
    pub fn as_text(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Parts(parts) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stop: Option<Vec<String>>,
    /// Optional runtime LoRA adapter path (Shimmy-inspired dynamic LoRA).
    #[serde(default)]
    pub lora: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UsageStats {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimingStats {
    pub wall_ms: u64,
    pub tokens_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    pub id: String,
    pub model: String,
    pub content: String,
    pub finish_reason: String,
    pub usage: UsageStats,
    pub timings: TimingStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChunk {
    pub id: String,
    pub model: String,
    pub delta: String,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingRequest {
    pub model: String,
    pub input: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    pub model: String,
    pub embeddings: Vec<Vec<f32>>,
    pub prompt_tokens: u32,
}
