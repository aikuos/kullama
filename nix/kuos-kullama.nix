# KUOS NixOS module for `kullama` (Local LLM Server + Cloudflared / Private Rust Tunnel)
#
# Drop into `/etc/nixos/modules/kuos-kullama.nix` on KUOS servers, workstations,
# and AMD Strix Halo Max+ 395/495 AI PCs.
{ config, lib, pkgs, ... }:

let
  cfg = config.services.kuosKullama;
  binPath =
    if lib.isDerivation cfg.package then
      "${cfg.package}/bin/kullama"
    else
      toString cfg.package;
in
{
  options.services.kuosKullama = {
    enable = lib.mkEnableOption "kullama pure-Rust local LLM runtime";

    package = lib.mkOption {
      type = lib.types.either lib.types.package lib.types.path;
      default = "/usr/local/bin/kullama";
      description = "Compiled kullama package derivation or direct path to the kullama binary.";
    };

    host = lib.mkOption {
      type = lib.types.str;
      default = "127.0.0.1";
      description = "HTTP listen host address.";
    };

    port = lib.mkOption {
      type = lib.types.port;
      default = 11435;
      description = "HTTP listen port (OpenAI / Anthropic / Ollama / Phone PWA).";
    };

    configFile = lib.mkOption {
      type = lib.types.nullOr lib.types.path;
      default = null;
      description = "Optional declarative kullama.toml config file path.";
    };

    vramBudgetMb = lib.mkOption {
      type = lib.types.nullOr lib.types.int;
      default = null;
      description = "Optional GPU VRAM budget in MiB before LRU eviction runs.";
    };

    llamaServerBin = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Optional explicit path to the llama-server binary.";
    };

    tunnel = lib.mkOption {
      type = lib.types.enum [ "none" "cloudflare" "private" "lan" ];
      default = "none";
      description = "Remote tunnel mode (cloudflared default remote, pure-Rust private relay, LAN, or none).";
    };

    idleUnloadSecs = lib.mkOption {
      type = lib.types.int;
      default = 300;
      description = "Unload idle models after N seconds to preserve GPU VRAM.";
    };

    extraModelsDirs = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ "/models" ];
      description = "Additional directories scanned by Shimmy-style GGUF auto-discovery.";
    };

    upstreamUrl = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = "Optional upstream OpenAI engine URL (e.g. http://127.0.0.1:7778).";
    };
  };

  config = lib.mkIf cfg.enable {
    systemd.services.kuos-kullama = {
      description = "KUOS kullama Pure-Rust Local LLM Runtime";
      after = [ "network-online.target" ];
      wants = [ "network-online.target" ];
      wantedBy = [ "multi-user.target" ];

      serviceConfig = {
        Type = "simple";
        Restart = "on-failure";
        RestartSec = "5s";
        KillMode = "mixed";
        TimeoutStopSec = "30s";
        SupplementaryGroups = [ "video" "render" ];
        ExecStart = lib.escapeShellArgs (
          [
            binPath
            "serve"
            "--host" cfg.host
            "--port" (toString cfg.port)
            "--tunnel" cfg.tunnel
            "--idle-unload-secs" (toString cfg.idleUnloadSecs)
          ]
          ++ lib.optionals (cfg.configFile != null) [ "--config" (toString cfg.configFile) ]
          ++ lib.optionals (cfg.vramBudgetMb != null) [ "--vram-budget-mb" (toString cfg.vramBudgetMb) ]
          ++ lib.optionals (cfg.llamaServerBin != null) [ "--llama-server" cfg.llamaServerBin ]
          ++ lib.concatMap (d: [ "--models-dir" d ]) cfg.extraModelsDirs
          ++ lib.optionals (cfg.upstreamUrl != null) [ "--backend" "upstream" "--upstream-url" cfg.upstreamUrl ]
        );
      };
    };
  };
}
