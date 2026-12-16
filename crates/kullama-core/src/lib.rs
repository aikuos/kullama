//! `kullama-core`: pure-Rust model discovery, declarative per-model profiles,
//! GPU hardware detection, inference + audio backends, and VRAM-budget watchdog.

pub mod audio;
pub mod backend;
pub mod config;
pub mod discovery;
pub mod hardware;
pub mod manager;
pub mod types;

pub use audio::AudioRuntime;
pub use backend::{InferenceBackend, LlamaWorkerBackend, MockBackend, UpstreamProxyBackend};
pub use config::{KullamaConfig, ModelKind, ModelProfile, RuntimeConfig};
pub use discovery::{discover_models, DiscoveryConfig};
pub use hardware::{detect_hardware, GpuBackendHint, GpuDevice, HardwareInfo};
pub use manager::{ManagerConfig, ModelManager, RequestLease};
pub use types::*;
