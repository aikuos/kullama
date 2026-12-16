//! Audio backends: Whisper STT (`whisper-cli` + `ffmpeg`) and Piper TTS (`piper`).

use std::path::{Path, PathBuf};
use std::process::Stdio;

use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tracing::info;
use uuid::Uuid;

use crate::types::{CoreError, Result};

#[derive(Debug, Clone)]
pub struct AudioRuntime {
    pub whisper_bin: PathBuf,
    pub piper_bin: PathBuf,
    pub espeak_data_dir: Option<PathBuf>,
}

impl Default for AudioRuntime {
    fn default() -> Self {
        Self {
            whisper_bin: PathBuf::from("whisper-cli"),
            piper_bin: PathBuf::from("piper"),
            espeak_data_dir: None,
        }
    }
}

impl AudioRuntime {
    /// Transcribe arbitrary audio bytes (wav/mp3/ogg/webm/m4a/flac) via ffmpeg + whisper-cli.
    pub async fn transcribe(
        &self,
        model_path: &Path,
        audio_bytes: &[u8],
        filename: &str,
        language: Option<&str>,
    ) -> Result<String> {
        let tmp_dir = std::env::temp_dir().join(format!("kullama-stt-{}", Uuid::new_v4().simple()));
        tokio::fs::create_dir_all(&tmp_dir).await?;

        let raw_ext = Path::new(filename)
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("audio");
        let ext: String = raw_ext
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .take(8)
            .collect();
        let ext = if ext.is_empty() { "audio" } else { &ext };
        let in_path = tmp_dir.join(format!("input.{ext}"));
        let wav_path = tmp_dir.join("input_16k.wav");
        tokio::fs::write(&in_path, audio_bytes).await?;

        // Convert to 16kHz mono 16-bit PCM WAV for whisper.cpp.
        let ff = Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-i"])
            .arg(&in_path)
            .args(["-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le"])
            .arg(&wav_path)
            .output()
            .await
            .map_err(|e| CoreError::BackendUnavailable(format!("ffmpeg failed to launch: {e}")))?;

        if !ff.status.success() {
            let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
            return Err(CoreError::Inference(format!(
                "ffmpeg audio conversion failed: {}",
                String::from_utf8_lossy(&ff.stderr)
            )));
        }

        let threads = std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(4);

        let mut cmd = Command::new(&self.whisper_bin);
        cmd.arg("-m")
            .arg(model_path)
            .arg("-f")
            .arg(&wav_path)
            .arg("-t")
            .arg(threads.to_string())
            .arg("-nt") // no timestamps
            .arg("-np"); // no debug prints

        if let Some(lang) = language {
            if !lang.is_empty() {
                cmd.arg("-l").arg(lang);
            }
        } else {
            cmd.arg("-l").arg("auto");
        }

        info!(model = %model_path.display(), bytes = audio_bytes.len(), "running whisper-cli transcription");
        let out = cmd.output().await.map_err(|e| {
            CoreError::BackendUnavailable(format!(
                "failed to launch whisper binary '{}': {e}",
                self.whisper_bin.display()
            ))
        })?;

        let _ = tokio::fs::remove_dir_all(&tmp_dir).await;

        if !out.status.success() {
            return Err(CoreError::Inference(format!(
                "whisper-cli exited with {}: {}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            )));
        }

        let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
        Ok(text)
    }

    /// Synthesize speech into WAV bytes using Piper (`piper --model <onnx> --output_file <wav>`).
    pub async fn synthesize(&self, model_path: &Path, input_text: &str) -> Result<Vec<u8>> {
        let tmp_dir = std::env::temp_dir().join(format!("kullama-tts-{}", Uuid::new_v4().simple()));
        tokio::fs::create_dir_all(&tmp_dir).await?;
        let wav_path = tmp_dir.join("out.wav");

        let mut cmd = Command::new(&self.piper_bin);
        cmd.arg("--model")
            .arg(model_path)
            .arg("--output_file")
            .arg(&wav_path);

        if let Some(espeak) = &self.espeak_data_dir {
            cmd.arg("--espeak_data").arg(espeak);
        }

        cmd.stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        info!(model = %model_path.display(), chars = input_text.len(), "running piper TTS synthesis");
        let mut child = cmd.spawn().map_err(|e| {
            CoreError::BackendUnavailable(format!(
                "failed to launch piper binary '{}': {e}",
                self.piper_bin.display()
            ))
        })?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(input_text.as_bytes()).await?;
            stdin.write_all(b"\n").await?;
            drop(stdin);
        }

        let out = child.wait_with_output().await?;
        if !out.status.success() {
            let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
            return Err(CoreError::Inference(format!(
                "piper exited with {}: {}",
                out.status,
                String::from_utf8_lossy(&out.stderr)
            )));
        }

        let wav = tokio::fs::read(&wav_path).await?;
        let _ = tokio::fs::remove_dir_all(&tmp_dir).await;
        Ok(wav)
    }
}
