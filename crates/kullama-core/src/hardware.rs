//! Multi-vendor GPU and host hardware detection for Intel (SYCL / Vulkan),
//! AMD (ROCm / HIP / Strix Halo UMA / Vulkan), and NVIDIA (CUDA / Vulkan).

use std::fs;
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum GpuBackendHint {
    IntelSycl,
    AmdRocm,
    NvidiaCuda,
    Vulkan,
    Cpu,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuDevice {
    pub card: String,
    pub vendor: String,
    pub name: Option<String>,
    pub vendor_id: String,
    pub device_id: String,
    pub recommended_backend: GpuBackendHint,
    pub vram_total_mb: Option<u64>,
    pub runtime_ready: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareInfo {
    pub os: String,
    pub arch: String,
    pub cpu_cores: usize,
    pub gpus: Vec<GpuDevice>,
    pub recommended_backend: GpuBackendHint,
    pub has_rocm_kfd: bool,
    pub has_nvidia_smi: bool,
    pub has_intel_oneapi: bool,
}

pub fn detect_hardware() -> HardwareInfo {
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let has_rocm_kfd = Path::new("/dev/kfd").exists();
    let has_intel_oneapi = Path::new("/opt/intel/oneapi/setvars.sh").exists()
        || Path::new("/usr/lib/x86_64-linux-gnu/libze_loader.so.1").exists();
    let nvidia_gpus = detect_nvidia_smi_gpus();
    let has_nvidia_smi = !nvidia_gpus.is_empty();

    let mut gpus = Vec::new();
    // 1. Prefer rich nvidia-smi telemetry for NVIDIA GPUs (gives exact model + VRAM).
    gpus.extend(nvidia_gpus);

    // 2. Enumerate Linux DRM cards for Intel Arc and AMD Radeon/Instinct/Strix Halo.
    let drm_gpus = detect_linux_drm_gpus(has_rocm_kfd, has_intel_oneapi);
    for dev in drm_gpus {
        // Avoid duplicating NVIDIA cards already reported by nvidia-smi.
        if dev.vendor == "NVIDIA" && has_nvidia_smi {
            continue;
        }
        gpus.push(dev);
    }

    // Prefer discrete / higher-VRAM accelerators first.
    gpus.sort_by_key(|a| std::cmp::Reverse(a.vram_total_mb));

    let recommended_backend = if let Some(first) = gpus.first() {
        first.recommended_backend
    } else {
        GpuBackendHint::Cpu
    };

    HardwareInfo {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_cores,
        gpus,
        recommended_backend,
        has_rocm_kfd,
        has_nvidia_smi,
        has_intel_oneapi,
    }
}

fn detect_nvidia_smi_gpus() -> Vec<GpuDevice> {
    let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,pci.device_id",
            "--format=csv,noheader,nounits",
        ])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut devices = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() < 3 {
            continue;
        }
        let idx = parts[0];
        let name = parts[1].to_string();
        let vram_mb = parts[2].parse::<u64>().ok();
        let dev_id = parts.get(3).copied().unwrap_or("0x0000").to_string();
        devices.push(GpuDevice {
            card: format!("nvidia{idx}"),
            vendor: "NVIDIA".to_string(),
            name: Some(name),
            vendor_id: "0x10de".to_string(),
            device_id: dev_id,
            recommended_backend: GpuBackendHint::NvidiaCuda,
            vram_total_mb: vram_mb,
            runtime_ready: true,
        });
    }
    devices
}

fn detect_linux_drm_gpus(has_rocm_kfd: bool, has_intel_oneapi: bool) -> Vec<GpuDevice> {
    let drm = Path::new("/sys/class/drm");
    let Ok(entries) = fs::read_dir(drm) else {
        return Vec::new();
    };

    let mut devices = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let dev_dir = entry.path().join("device");
        let Ok(vendor_id) = fs::read_to_string(dev_dir.join("vendor")) else {
            continue;
        };
        let device_id = fs::read_to_string(dev_dir.join("device"))
            .unwrap_or_default()
            .trim()
            .to_string();
        let vendor_id = vendor_id.trim().to_string();

        let (vendor, recommended_backend, runtime_ready) = match vendor_id.as_str() {
            "0x8086" => ("Intel", GpuBackendHint::IntelSycl, has_intel_oneapi),
            "0x1002" => (
                "AMD",
                if has_rocm_kfd {
                    GpuBackendHint::AmdRocm
                } else {
                    GpuBackendHint::Vulkan
                },
                has_rocm_kfd,
            ),
            "0x10de" => ("NVIDIA", GpuBackendHint::NvidiaCuda, false),
            _ => continue,
        };

        let vram_total_mb = fs::read_to_string(dev_dir.join("mem_info_vram_total"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|bytes| bytes / (1024 * 1024));

        // Optional product label on AMD/Intel sysfs if exposed.
        let product_name = fs::read_to_string(dev_dir.join("product_name"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        devices.push(GpuDevice {
            card: name,
            vendor: vendor.to_string(),
            name: product_name,
            vendor_id,
            device_id,
            recommended_backend,
            vram_total_mb,
            runtime_ready,
        });
    }

    devices
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_detection_returns_valid_host_info() {
        let info = detect_hardware();
        assert!(info.cpu_cores >= 1);
        assert!(!info.os.is_empty());
        assert!(!info.arch.is_empty());
    }
}
