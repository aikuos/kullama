//! Embedded installable Phone PWA shell served at `/ui`.
//!
//! Works out of the box on phones and desktops with zero Node/Vue build step:
//! - Auto-reads `#token=<bearer>` from the scanned QR code fragment into `localStorage`
//!   and immediately clears the URL hash.
//! - Streams chat completions over SSE (`/v1/chat/completions`), switches & loads/unloads
//!   auto-discovered GGUF models, and shows GPU & tunnel status.
//! - Can be replaced by the full compiled Dioxus 0.7 WASM bundle from `crates/kullama-web`.

pub const MANIFEST_JSON: &str = r##"{
  "name": "kullama — KUOS Local AI",
  "short_name": "kullama",
  "start_url": "/ui",
  "display": "standalone",
  "background_color": "#0b0f17",
  "theme_color": "#0b0f17",
  "description": "KUOS Pure-Rust Local LLM Runtime"
}"##;

pub const SERVICE_WORKER_JS: &str = r#"
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
"#;

pub const INDEX_HTML: &str = r##"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover" />
  <meta name="theme-color" content="#0b0f17" />
  <link rel="manifest" href="/manifest.webmanifest" />
  <title>kullama — KUOS Local AI</title>
  <style>
    :root { --bg:#0b0f17; --card:#141b29; --border:#243047; --fg:#e6edf7; --muted:#8fa2c0; --accent:#4f8cff; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--fg); height:100dvh; display:flex; flex-direction:column; }
    header { display:flex; align-items:center; justify-content:space-between; gap:8px; padding:12px 16px; background:var(--card); border-bottom:1px solid var(--border); }
    header h1 { margin:0; font-size:16px; letter-spacing:.03em; }
    .pill { font-size:12px; padding:4px 8px; border-radius:999px; background:#1c273d; color:var(--muted); border:1px solid var(--border); }
    .bar { display:flex; gap:8px; padding:10px 16px; background:#0f1522; border-bottom:1px solid var(--border); flex-wrap:wrap; align-items:center; }
    select, input, button { background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:10px; padding:8px 12px; font-size:14px; }
    button.primary { background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; cursor:pointer; }
    main { flex:1; overflow-y:auto; padding:16px; display:flex; flex-direction:column; gap:12px; max-width:900px; width:100%; margin:0 auto; }
    .msg { padding:12px 14px; border-radius:14px; line-height:1.5; white-space:pre-wrap; word-break:break-word; max-width:88%; }
    .msg.user { align-self:flex-end; background:#1e3a6d; }
    .msg.assistant { align-self:flex-start; background:var(--card); border:1px solid var(--border); }
    footer { padding:12px 16px calc(12px + env(safe-area-inset-bottom)); background:var(--card); border-top:1px solid var(--border); display:flex; gap:8px; max-width:900px; width:100%; margin:0 auto; }
    footer input { flex:1; }
  </style>
</head>
<body>
  <header>
    <h1>⚡ kullama</h1>
    <span id="hw" class="pill">connecting…</span>
  </header>
  <div class="bar">
    <select id="modelSelect"><option value="">Loading models…</option></select>
    <button id="refreshBtn" type="button">Rescan GGUFs</button>
    <input id="tokenInput" type="password" placeholder="Bearer token (auto-filled by QR)" style="min-width:180px" />
  </div>
  <main id="chat"></main>
  <footer>
    <input id="prompt" placeholder="Ask your local GPU anything…" autocomplete="off" />
    <button id="sendBtn" class="primary" type="button">Send</button>
  </footer>
  <script>
    if ('serviceWorker' in navigator) navigator.serviceWorker.register('/sw.js').catch(()=>{});
    const hash = new URLSearchParams(location.hash.slice(1));
    if (hash.get('token')) {
      localStorage.setItem('kullama_token', hash.get('token'));
      history.replaceState(null, '', location.pathname);
    }
    const tokenInput = document.getElementById('tokenInput');
    tokenInput.value = localStorage.getItem('kullama_token') || '';
    tokenInput.addEventListener('change', () => {
      localStorage.setItem('kullama_token', tokenInput.value.trim());
      loadStatus();
    });
    const headers = () => {
      const t = localStorage.getItem('kullama_token') || '';
      return t ? { 'Authorization': 'Bearer ' + t, 'Content-Type': 'application/json' } : { 'Content-Type': 'application/json' };
    };
    const chatEl = document.getElementById('chat');
    const modelSel = document.getElementById('modelSelect');
    const historyMsgs = [];

    function addBubble(role, text) {
      const d = document.createElement('div');
      d.className = 'msg ' + role;
      d.textContent = text;
      chatEl.appendChild(d);
      chatEl.scrollTop = chatEl.scrollHeight;
      return d;
    }

    async function loadStatus() {
      try {
        const [stRes, mRes] = await Promise.all([
          fetch('/v1/kullama/status', { headers: headers() }),
          fetch('/v1/models', { headers: headers() })
        ]);
        if (stRes.status === 401) {
          document.getElementById('hw').textContent = 'auth required (enter token)';
          return;
        }
        const st = await stRes.json();
        const gpu = st.hardware?.gpus?.[0];
        document.getElementById('hw').textContent = gpu
          ? `${gpu.vendor} (${st.hardware.recommended_backend}) · ${st.backend}`
          : `${st.hardware?.arch || 'cpu'} · ${st.backend}`;
        const m = await mRes.json();
        modelSel.innerHTML = '';
        (m.data || []).forEach(item => {
          const opt = document.createElement('option');
          opt.value = item.id;
          const gb = item.size_bytes ? ` (${(item.size_bytes/1e9).toFixed(1)} GB)` : '';
          opt.textContent = item.id + gb;
          modelSel.appendChild(opt);
        });
        if (!modelSel.options.length) {
          const opt = document.createElement('option');
          opt.value = 'demo';
          opt.textContent = 'demo (no GGUFs found yet)';
          modelSel.appendChild(opt);
        }
      } catch (e) {
        document.getElementById('hw').textContent = 'offline';
      }
    }

    document.getElementById('refreshBtn').onclick = async () => {
      await fetch('/v1/kullama/discover', { method: 'POST', headers: headers() });
      await loadStatus();
    };

    async function send() {
      const inp = document.getElementById('prompt');
      const text = inp.value.trim();
      if (!text) return;
      inp.value = '';
      historyMsgs.push({ role: 'user', content: text });
      addBubble('user', text);
      const out = addBubble('assistant', '…');
      try {
        const res = await fetch('/v1/chat/completions', {
          method: 'POST',
          headers: headers(),
          body: JSON.stringify({ model: modelSel.value || 'demo', messages: historyMsgs, stream: true })
        });
        const reader = res.body.getReader();
        const dec = new TextDecoder();
        let full = '';
        out.textContent = '';
        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          for (const line of dec.decode(value, { stream: true }).split('\n')) {
            if (!line.startsWith('data:')) continue;
            const raw = line.slice(5).trim();
            if (!raw || raw === '[DONE]') continue;
            try {
              const j = JSON.parse(raw);
              const delta = j.choices?.[0]?.delta?.content || '';
              if (delta) { full += delta; out.textContent = full; chatEl.scrollTop = chatEl.scrollHeight; }
            } catch {}
          }
        }
        historyMsgs.push({ role: 'assistant', content: full });
      } catch (e) {
        out.textContent = 'Error: ' + e;
      }
    }

    document.getElementById('sendBtn').onclick = send;
    document.getElementById('prompt').addEventListener('keydown', e => { if (e.key === 'Enter') send(); });
    loadStatus();
  </script>
</body>
</html>
"##;
