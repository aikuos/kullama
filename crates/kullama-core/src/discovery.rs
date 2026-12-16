//! Shimmy-inspired zero-config GGUF auto-discovery.
//!
//! Scans standard model locations (KUOS, LocalAI, Ollama, HuggingFace cache,
//! `./models`, and user-configured paths) without requiring YAML manifests or
//! duplicating multi-GB weights.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use walkdir::WalkDir;

use crate::types::DiscoveredModel;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Debug, Clone)]
pub struct DiscoveryConfig {
    pub extra_dirs: Vec<PathBuf>,
    pub include_defaults: bool,
    pub max_depth: usize,
}

impl Default for DiscoveryConfig {
    fn default() -> Self {
        Self {
            extra_dirs: Vec::new(),
            include_defaults: true,
            max_depth: 5,
        }
    }
}

/// Default search roots checked in priority order.
pub fn default_search_roots() -> Vec<(String, PathBuf)> {
    let mut roots = Vec::new();

    if let Ok(env_dirs) = std::env::var("KULLAMA_MODELS_DIR") {
        for dir in env_dirs.split(':').filter(|s| !s.is_empty()) {
            roots.push(("env".to_string(), PathBuf::from(dir)));
        }
    }

    roots.push(("local".to_string(), PathBuf::from("./models")));
    roots.push(("models".to_string(), PathBuf::from("/models")));
    roots.push((
        "system".to_string(),
        PathBuf::from("/var/lib/kullama/models"),
    ));

    if let Some(data_dir) = dirs::data_local_dir() {
        roots.push((
            "kullama".to_string(),
            data_dir.join("kullama").join("models"),
        ));
    }
    if let Some(home) = dirs::home_dir() {
        roots.push((
            "huggingface".to_string(),
            home.join(".cache").join("huggingface").join("hub"),
        ));
        roots.push(("ollama".to_string(), home.join(".ollama").join("models")));
    }

    roots
}

/// Inspect the first 8 bytes of a file to confirm it is a valid GGUF container
/// and extract its GGUF format version (v2 / v3).
pub fn read_gguf_version(path: &Path) -> Option<u32> {
    let mut file = File::open(path).ok()?;
    let mut header = [0u8; 8];
    file.read_exact(&mut header).ok()?;
    if &header[0..4] != GGUF_MAGIC {
        return None;
    }
    Some(u32::from_le_bytes([
        header[4], header[5], header[6], header[7],
    ]))
}

/// Extract a common quantization suffix from a GGUF filename, if present.
pub fn parse_quantization(stem: &str) -> Option<String> {
    let upper = stem.to_uppercase();
    for marker in [
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XXS", "IQ3_XS", "IQ3_S",
        "IQ3_M", "IQ4_NL", "IQ4_XS", "Q2_K_L", "Q2_K", "Q3_K_XL", "Q3_K_L", "Q3_K_M", "Q3_K_S",
        "Q4_K_XL", "Q4_K_M", "Q4_K_S", "Q4_0", "Q4_1", "Q5_K_XL", "Q5_K_M", "Q5_K_S", "Q5_0",
        "Q5_1", "Q6_K_XL", "Q6_K", "Q8_K_XL", "Q8_0", "BF16", "F16", "F32",
    ] {
        if upper.contains(marker) {
            return Some(marker.to_string());
        }
    }
    None
}

fn is_mmproj_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(|s| s.to_ascii_lowercase().contains("mmproj"))
        .unwrap_or(false)
}

fn normalize_model_id(path: &Path) -> String {
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    stem.to_ascii_lowercase().replace(' ', "-")
}

/// Scan all configured and default directories and return deduplicated GGUF models.
pub fn discover_models(cfg: &DiscoveryConfig) -> Vec<DiscoveredModel> {
    let mut roots: Vec<(String, PathBuf)> = cfg
        .extra_dirs
        .iter()
        .cloned()
        .map(|p| ("custom".to_string(), p))
        .collect();

    if cfg.include_defaults {
        roots.extend(default_search_roots());
    }

    let mut by_id: BTreeMap<String, DiscoveredModel> = BTreeMap::new();
    let mut mmproj_by_dir: BTreeMap<PathBuf, PathBuf> = BTreeMap::new();

    for (source, root) in roots {
        if !root.exists() {
            continue;
        }
        // Special handling for Ollama manifests directory if present.
        if source == "ollama" {
            discover_ollama_dir(&root, &mut by_id);
        }

        for entry in WalkDir::new(&root)
            .follow_links(true)
            .max_depth(cfg.max_depth)
            .into_iter()
            .filter_map(|e| e.ok())
        {
            if !entry.file_type().is_file() {
                continue;
            }
            let path = entry.path();
            let ext_is_gguf = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("gguf"))
                .unwrap_or(false);
            if !ext_is_gguf {
                continue;
            }
            if is_mmproj_file(path) {
                if let Some(parent) = path.parent() {
                    mmproj_by_dir
                        .entry(parent.to_path_buf())
                        .or_insert_with(|| path.to_path_buf());
                }
                continue;
            }
            let Some(version) = read_gguf_version(path) else {
                continue;
            };
            let size_bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
            let id = normalize_model_id(path);
            let quant = path
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(parse_quantization);

            by_id.entry(id.clone()).or_insert_with(|| DiscoveredModel {
                id,
                path: path.to_path_buf(),
                source: source.clone(),
                size_bytes,
                quantization: quant,
                gguf_version: Some(version),
                mmproj: None,
            });
        }
    }

    // Attach sibling mmproj projectors when a directory contains a single matching projector.
    for model in by_id.values_mut() {
        if let Some(parent) = model.path.parent() {
            if let Some(mmproj) = mmproj_by_dir.get(parent) {
                model.mmproj = Some(mmproj.clone());
            }
        }
    }

    by_id.into_values().collect()
}

/// Parse `~/.ollama/models/manifests` -> `blobs/sha256-...` so existing Ollama downloads
/// work without re-downloading.
fn discover_ollama_dir(root: &Path, out: &mut BTreeMap<String, DiscoveredModel>) {
    let manifests = root.join("manifests");
    let blobs = root.join("blobs");
    if !manifests.is_dir() || !blobs.is_dir() {
        return;
    }

    for entry in WalkDir::new(&manifests)
        .max_depth(6)
        .into_iter()
        .filter_map(|e| e.ok())
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let Ok(raw) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        let Ok(json) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        let Some(layers) = json.get("layers").and_then(|v| v.as_array()) else {
            continue;
        };
        for layer in layers {
            let media = layer
                .get("mediaType")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            if !media.ends_with(".model") {
                continue;
            }
            let Some(digest) = layer.get("digest").and_then(|v| v.as_str()) else {
                continue;
            };
            let blob_path = blobs.join(digest.replace(':', "-"));
            let Some(version) = read_gguf_version(&blob_path) else {
                continue;
            };
            let tag = entry
                .path()
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("latest");
            let name = entry
                .path()
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .unwrap_or("ollama-model");
            let id = format!("ollama/{}:{}", name, tag);
            let size_bytes = std::fs::metadata(&blob_path).map(|m| m.len()).unwrap_or(0);
            out.entry(id.clone()).or_insert(DiscoveredModel {
                id,
                path: blob_path,
                source: "ollama".to_string(),
                size_bytes,
                quantization: None,
                gguf_version: Some(version),
                mmproj: None,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn discovers_valid_gguf_and_ignores_non_gguf() {
        let dir = std::env::temp_dir().join(format!("kullama-disc-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let valid = dir.join("Demo-Model-Q4_K_XL.gguf");
        let mut f = File::create(&valid).unwrap();
        f.write_all(b"GGUF\x03\x00\x00\x00extra-bytes").unwrap();

        let invalid = dir.join("not-a-gguf.gguf");
        std::fs::write(&invalid, b"NOPE1234").unwrap();

        let cfg = DiscoveryConfig {
            extra_dirs: vec![dir.clone()],
            include_defaults: false,
            max_depth: 2,
        };
        let found = discover_models(&cfg);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, "demo-model-q4_k_xl");
        assert_eq!(found[0].quantization.as_deref(), Some("Q4_K_XL"));
        assert_eq!(found[0].gguf_version, Some(3));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
