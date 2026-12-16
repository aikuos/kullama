//! `kullama` CLI entry point.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use kullama_core::{
    detect_hardware, discover_models, AudioRuntime, DiscoveryConfig, InferenceBackend,
    KullamaConfig, LlamaWorkerBackend, ManagerConfig, MockBackend, ModelManager,
    UpstreamProxyBackend,
};
use kullama_server::{build_router, AppState};
use kullama_tunnel::cloudflare::{find_cloudflared, start_cloudflare_tunnel, CloudflareConfig};
use kullama_tunnel::lan::{detect_lan_ipv4s, lan_tunnel_info};
use kullama_tunnel::pairing::format_pairing_card;
use kullama_tunnel::private_relay::{
    run_relay_server, start_private_tunnel_client, PrivateTunnelClientConfig,
};
use kullama_tunnel::token::{default_token_path, load_or_create_token};
use kullama_tunnel::ActiveTunnel;
use tokio::sync::RwLock;
use tracing::info;

#[derive(Parser)]
#[command(
    name = "kullama",
    version,
    about = "KUOS Pure-Rust Local LLM & Audio Runtime (SYCL/Vulkan/ROCm/CUDA + Whisper + Piper + Cloudflared & Private Rust Tunnel)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum TunnelArg {
    /// Localhost only (no external exposure)
    None,
    /// Default remote mode: Cloudflare Tunnel (Quick Tunnel or named KUOS tunnel)
    Cloudflare,
    /// 100% self-hosted Pure-Rust Private Reverse Tunnel (`kullama relay`)
    Private,
    /// Offline local Wi-Fi LAN + QR code
    Lan,
}

#[derive(Clone, Copy, ValueEnum)]
enum BackendArg {
    /// Auto-detect: uses --upstream if set, else llama-server if configured/in PATH, else mock
    Auto,
    /// Spawn managed `llama-server` (SYCL/Vulkan/ROCm/CUDA) worker per model
    LlamaWorker,
    /// Proxy to an existing OpenAI-compatible engine
    Upstream,
    /// Deterministic in-memory mock backend (for testing/UI bring-up)
    Mock,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// Start the kullama HTTP daemon (OpenAI, Anthropic, Ollama, Whisper, Piper + Phone PWA)
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(short, long, default_value_t = 11435)]
        port: u16,
        /// Path to declarative `kullama.toml` (model profiles, VRAM budget, audio binaries)
        #[arg(long, env = "KULLAMA_CONFIG")]
        config: Option<PathBuf>,
        /// Extra directories to scan for GGUF models
        #[arg(long = "models-dir")]
        models_dir: Vec<PathBuf>,
        /// Unload idle GPU models after N seconds (0 disables)
        #[arg(long)]
        idle_unload_secs: Option<u64>,
        /// Total GPU VRAM budget in MiB before LRU eviction runs (default 29500)
        #[arg(long)]
        vram_budget_mb: Option<u64>,
        /// Maximum simultaneously resident GPU models (0 = VRAM budget only)
        #[arg(long, default_value_t = 0)]
        max_loaded_models: usize,
        /// Inference backend selection
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,
        /// Path to `llama-server` binary (used with --backend llama-worker)
        #[arg(long, env = "KULLAMA_LLAMA_SERVER")]
        llama_server: Option<PathBuf>,
        /// Path to `whisper-cli` binary
        #[arg(long, env = "KULLAMA_WHISPER_BIN")]
        whisper_bin: Option<PathBuf>,
        /// Path to `piper` binary
        #[arg(long, env = "KULLAMA_PIPER_BIN")]
        piper_bin: Option<PathBuf>,
        /// Path to `espeak-ng-data` directory for Piper TTS
        #[arg(long, env = "KULLAMA_ESPEAK_DATA")]
        espeak_data_dir: Option<PathBuf>,
        /// Upstream OpenAI-compatible base URL (used with --backend upstream)
        #[arg(long, env = "KULLAMA_UPSTREAM_URL")]
        upstream_url: Option<String>,
        /// Remote access tunnel (no Tailscale!)
        #[arg(long, value_enum, default_value_t = TunnelArg::None)]
        tunnel: TunnelArg,
        /// Cloudflare named tunnel token (omit for zero-config Quick Tunnel)
        #[arg(long, env = "KULLAMA_CF_TUNNEL_TOKEN")]
        cf_tunnel_token: Option<String>,
        /// Public hostname for named Cloudflare tunnel (e.g. llm.example.com)
        #[arg(long, env = "KULLAMA_CF_HOSTNAME")]
        cf_hostname: Option<String>,
        /// Control address of your `kullama relay` server (for --tunnel private)
        #[arg(long, env = "KULLAMA_RELAY_ADDR")]
        relay_addr: Option<String>,
        /// Public URL served by your `kullama relay` (for --tunnel private)
        #[arg(long, env = "KULLAMA_RELAY_PUBLIC_URL")]
        relay_public_url: Option<String>,
        /// Shared secret for `kullama relay` (for --tunnel private)
        #[arg(long, env = "KULLAMA_RELAY_SECRET")]
        relay_secret: Option<String>,
        /// Explicit bearer API key (auto-generated and persisted with 0600 when tunnel != none)
        #[arg(long, env = "KULLAMA_API_KEY")]
        api_key: Option<String>,
        /// Disable embedded Phone PWA at /ui
        #[arg(long)]
        no_ui: bool,
    },
    /// Zero-config scan for all local GGUF models (KUOS, LocalAI, Ollama, HuggingFace, ./models)
    Discover {
        #[arg(long = "models-dir")]
        models_dir: Vec<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Send a one-shot chat prompt to a running kullama server
    Run {
        model: String,
        prompt: String,
        #[arg(long, default_value = "http://127.0.0.1:11435")]
        url: String,
        #[arg(long, env = "KULLAMA_API_KEY")]
        api_key: Option<String>,
    },
    /// Print a scannable phone pairing QR code for a URL + persisted bearer token
    Pair {
        #[arg(long)]
        url: Option<String>,
        #[arg(long, default_value_t = 11435)]
        port: u16,
    },
    /// Run your own 100% self-hosted Pure-Rust Private Tunnel Relay server on a VPS
    Relay {
        #[arg(long, default_value = "0.0.0.0:7443")]
        control_listen: String,
        #[arg(long, default_value = "0.0.0.0:8443")]
        public_listen: String,
        #[arg(long, env = "KULLAMA_RELAY_SECRET")]
        secret: String,
    },
    /// Inspect GPUs, cloudflared, discovered GGUFs, and KUOS readiness
    Doctor,
    /// Launch the native aikuos/gpui desktop app (`kullama-desktop`)
    Desktop {
        #[arg(long, default_value = "http://127.0.0.1:11435")]
        url: String,
    },
}

fn find_llama_server(preferred: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(p) = preferred {
        return Some(p);
    }
    for cand in [
        "/usr/local/bin/llama-server",
        "/app/llama-server",
        "llama-server",
    ] {
        let p = PathBuf::from(cand);
        if p.exists()
            || std::process::Command::new(cand)
                .arg("--version")
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .is_ok()
        {
            return Some(p);
        }
    }
    None
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "kullama=info,tower_http=info".into()),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Discover { models_dir, json } => {
            let found = discover_models(&DiscoveryConfig {
                extra_dirs: models_dir,
                include_defaults: true,
                max_depth: 5,
            });
            if json {
                println!("{}", serde_json::to_string_pretty(&found)?);
            } else if found.is_empty() {
                println!("No GGUF models discovered yet.");
            } else {
                println!(
                    "{:<42} {:<10} {:<10} {:>8}  PATH",
                    "MODEL ID", "SOURCE", "QUANT", "SIZE"
                );
                for m in found {
                    let gb = format!("{:.2} GB", m.size_bytes as f64 / 1e9);
                    println!(
                        "{:<42} {:<10} {:<10} {:>8}  {}",
                        m.id,
                        m.source,
                        m.quantization.as_deref().unwrap_or("-"),
                        gb,
                        m.path.display()
                    );
                }
            }
        }
        Commands::Doctor => {
            let hw = detect_hardware();
            let cf = find_cloudflared(None);
            let lan = detect_lan_ipv4s();
            let models = discover_models(&DiscoveryConfig::default());

            println!("kullama doctor");
            println!(
                "  OS / Arch           : {} / {} ({} CPU threads)",
                hw.os, hw.arch, hw.cpu_cores
            );
            println!("  Recommended backend : {:?}", hw.recommended_backend);
            println!(
                "  GPU runtimes        : Intel oneAPI={} | AMD ROCm (/dev/kfd)={} | NVIDIA (nvidia-smi)={}",
                hw.has_intel_oneapi, hw.has_rocm_kfd, hw.has_nvidia_smi
            );
            for g in &hw.gpus {
                println!(
                    "  GPU ({})          : {} {} ({}:{}) -> {:?} | VRAM: {}",
                    g.card,
                    g.vendor,
                    g.name.as_deref().unwrap_or(""),
                    g.vendor_id,
                    g.device_id,
                    g.recommended_backend,
                    g.vram_total_mb
                        .map(|m| format!("{m} MiB"))
                        .unwrap_or_else(|| "shared/unknown".into())
                );
            }
            println!(
                "  cloudflared         : {}",
                cf.as_deref().unwrap_or("NOT FOUND")
            );
            println!(
                "  LAN IPv4            : {}",
                lan.first()
                    .map(|(n, ip)| format!("{ip} ({n})"))
                    .unwrap_or_else(|| "none".into())
            );
            println!("  Discovered GGUFs    : {}", models.len());
        }
        Commands::Pair { url, port } => {
            let token_path = default_token_path();
            let (tok, created) = load_or_create_token(&token_path)?;
            if created {
                info!(path = %token_path.display(), "generated new 0600 bearer token");
            }
            let base = match url {
                Some(u) => u,
                None => lan_tunnel_info(port, Some(&tok)).info.public_url.clone(),
            };
            print!("{}", format_pairing_card("Phone PWA", &base, Some(&tok)));
        }
        Commands::Relay {
            control_listen,
            public_listen,
            secret,
        } => {
            run_relay_server(&control_listen, &public_listen, secret)
                .await
                .context("private relay server failed")?;
        }
        Commands::Run {
            model,
            prompt,
            url,
            api_key,
        } => {
            let client = reqwest::Client::new();
            let mut req = client
                .post(format!("{}/v1/chat/completions", url.trim_end_matches('/')))
                .json(&serde_json::json!({
                    "model": model,
                    "messages": [{ "role": "user", "content": prompt }],
                    "stream": false
                }));
            if let Some(key) = api_key {
                req = req.bearer_auth(key);
            }
            let resp = req.send().await?;
            let val: serde_json::Value = resp.json().await?;
            if let Some(text) = val["choices"][0]["message"]["content"].as_str() {
                println!("{text}");
            } else {
                println!("{}", serde_json::to_string_pretty(&val)?);
            }
        }
        Commands::Desktop { url } => {
            let status = std::process::Command::new("kullama-desktop")
                .env("KULLAMA_SERVER_URL", &url)
                .status();
            match status {
                Ok(s) if s.success() => {}
                _ => {
                    println!("kullama-desktop binary not in PATH yet.\nBuild it with:\n  cargo run --release --manifest-path crates/kullama-desktop/Cargo.toml");
                }
            }
        }
        Commands::Serve {
            host,
            port,
            config,
            mut models_dir,
            idle_unload_secs,
            vram_budget_mb,
            max_loaded_models,
            backend,
            llama_server,
            whisper_bin,
            piper_bin,
            espeak_data_dir,
            upstream_url,
            tunnel,
            cf_tunnel_token,
            cf_hostname,
            relay_addr,
            relay_public_url,
            relay_secret,
            api_key,
            no_ui,
        } => {
            let file_cfg = match config {
                Some(ref p) => {
                    info!(path = %p.display(), "loading kullama.toml");
                    KullamaConfig::load(p)?
                }
                None => KullamaConfig::default(),
            };

            models_dir.extend(file_cfg.runtime.models_dirs.clone());
            let effective_idle = idle_unload_secs.unwrap_or(file_cfg.runtime.idle_unload_secs);
            let effective_vram = vram_budget_mb.unwrap_or(file_cfg.runtime.vram_budget_mb);
            let effective_llama =
                find_llama_server(llama_server.or(file_cfg.runtime.llama_server_bin.clone()));

            let audio = AudioRuntime {
                whisper_bin: whisper_bin
                    .or(file_cfg.runtime.whisper_bin.clone())
                    .unwrap_or_else(|| PathBuf::from("/usr/local/bin/whisper-cli")),
                piper_bin: piper_bin
                    .or(file_cfg.runtime.piper_bin.clone())
                    .unwrap_or_else(|| PathBuf::from("/opt/piper/piper")),
                espeak_data_dir: espeak_data_dir.or(file_cfg.runtime.espeak_data_dir.clone()),
            };

            let needs_auth = !matches!(tunnel, TunnelArg::None);
            let effective_key = match (api_key, needs_auth) {
                (Some(k), _) => Some(k),
                (None, true) => {
                    let path = default_token_path();
                    let (tok, created) = load_or_create_token(&path)?;
                    if created {
                        info!(path = %path.display(), "generated and persisted remote bearer token (0600)");
                    }
                    Some(tok)
                }
                (None, false) => None,
            };

            let backend_impl: Arc<dyn InferenceBackend> = match backend {
                BackendArg::Mock => Arc::new(MockBackend),
                BackendArg::Upstream => {
                    let url = upstream_url.ok_or_else(|| {
                        anyhow::anyhow!("--upstream-url is required for --backend upstream")
                    })?;
                    Arc::new(UpstreamProxyBackend::new(url, None))
                }
                BackendArg::LlamaWorker => {
                    let bin = effective_llama
                        .unwrap_or_else(|| PathBuf::from("/usr/local/bin/llama-server"));
                    Arc::new(LlamaWorkerBackend::new(bin))
                }
                BackendArg::Auto => {
                    if let Some(url) = upstream_url {
                        Arc::new(UpstreamProxyBackend::new(url, None))
                    } else if let Some(bin) = effective_llama {
                        Arc::new(LlamaWorkerBackend::new(bin))
                    } else {
                        Arc::new(MockBackend)
                    }
                }
            };

            let manager = ModelManager::new(
                ManagerConfig {
                    discovery: DiscoveryConfig {
                        extra_dirs: models_dir,
                        include_defaults: true,
                        max_depth: 5,
                    },
                    profiles: file_cfg.models,
                    idle_unload_secs: effective_idle,
                    vram_budget_mb: effective_vram,
                    max_loaded_models,
                    context_size: 8192,
                    gpu_layers: 999,
                    audio,
                },
                backend_impl,
            );

            let bind_host = if matches!(tunnel, TunnelArg::Lan) && host == "127.0.0.1" {
                "0.0.0.0".to_string()
            } else {
                host
            };
            let addr: SocketAddr = format!("{bind_host}:{port}").parse()?;

            let tunnel_state = Arc::new(RwLock::new(None));
            let app = build_router(AppState::new(
                manager.clone(),
                effective_key.clone(),
                tunnel_state.clone(),
                !no_ui,
            ));

            let listener = tokio::net::TcpListener::bind(addr).await?;
            info!(
                %addr,
                backend = manager.backend_name(),
                vram_budget_mb = effective_vram,
                idle_unload_secs = effective_idle,
                models = manager.list_discovered().await.len(),
                "kullama daemon listening"
            );

            let _active_tunnel: Option<ActiveTunnel> = match tunnel {
                TunnelArg::None => {
                    println!("kullama ready -> http://{addr}/ui");
                    None
                }
                TunnelArg::Cloudflare => {
                    let t = start_cloudflare_tunnel(
                        port,
                        effective_key.as_deref(),
                        CloudflareConfig {
                            tunnel_token: cf_tunnel_token,
                            hostname: cf_hostname,
                            binary: None,
                        },
                    )
                    .await?;
                    print!(
                        "{}",
                        format_pairing_card(
                            "Cloudflare Tunnel",
                            &t.info.public_url,
                            effective_key.as_deref()
                        )
                    );
                    *tunnel_state.write().await = Some(t.info.clone());
                    Some(t)
                }
                TunnelArg::Private => {
                    let relay_addr = relay_addr.ok_or_else(|| {
                        anyhow::anyhow!("--relay-addr is required for --tunnel private")
                    })?;
                    let relay_public_url = relay_public_url.ok_or_else(|| {
                        anyhow::anyhow!("--relay-public-url is required for --tunnel private")
                    })?;
                    let relay_secret = relay_secret.ok_or_else(|| {
                        anyhow::anyhow!("--relay-secret is required for --tunnel private")
                    })?;
                    let t = start_private_tunnel_client(
                        port,
                        effective_key.as_deref(),
                        PrivateTunnelClientConfig {
                            relay_addr,
                            relay_secret,
                            public_url: relay_public_url,
                        },
                    )
                    .await?;
                    print!(
                        "{}",
                        format_pairing_card(
                            "Pure-Rust Private Tunnel",
                            &t.info.public_url,
                            effective_key.as_deref()
                        )
                    );
                    *tunnel_state.write().await = Some(t.info.clone());
                    Some(t)
                }
                TunnelArg::Lan => {
                    let t = lan_tunnel_info(port, effective_key.as_deref());
                    print!(
                        "{}",
                        format_pairing_card(
                            "Offline LAN",
                            &t.info.public_url,
                            effective_key.as_deref()
                        )
                    );
                    *tunnel_state.write().await = Some(t.info.clone());
                    Some(t)
                }
            };

            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal())
                .await?;

            drop(_active_tunnel);
            manager.unload_all().await;
            info!("kullama shutdown complete");
        }
    }
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => info!("received SIGINT (Ctrl-C), shutting down kullama cleanly"),
        _ = terminate => info!("received SIGTERM, shutting down kullama cleanly"),
    }
}
