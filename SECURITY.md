# Security Policy

- Remote access (`--tunnel cloudflare`, `--tunnel private`, `--tunnel lan`) automatically enforces constant-time bearer authentication using a 32-byte CSPRNG token stored with `0600` file permissions.
- Phone pairing QR codes embed the bearer token in the URL fragment (`#token=...`) so it is parsed client-side by the PWA and never logged in HTTP proxy query logs.
- The built-in pure-Rust private relay uses HMAC-SHA256 challenge-response authentication (`CTRL` nonce + per-stream `DATA` signatures) and should be placed behind TLS (e.g. Caddy, nginx, or Kong) on your public VPS.

To report a security vulnerability, please open a private GitHub Security Advisory on the repository.
