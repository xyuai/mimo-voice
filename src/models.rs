use std::path::Path;

use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose};
use tokio::io::AsyncReadExt;

pub const MODEL_TTS_DEFAULT: &str = "mimo-v2.5-tts";
pub const MODEL_TTS_VOICE_DESIGN: &str = "mimo-v2.5-tts-voicedesign";
pub const MODEL_TTS_VOICE_CLONE: &str = "mimo-v2.5-tts-voiceclone";
pub const MODEL_ASR_DEFAULT: &str = "mimo-v2.5-asr";

pub const DEFAULT_VOICE: &str = "mimo_default";
pub const DEFAULT_FORMAT: &str = "wav";
pub const VOICE_CLONE_BASE64_MAX_BYTES: usize = 10 * 1024 * 1024;
/// 10 MiB base64 corresponds to ~7.5 MiB raw audio bytes.
pub const VOICE_CLONE_RAW_MAX_BYTES: u64 = 7_500_000;
/// Guard against unbounded memory usage when encoding local files for ASR.
pub const ASR_RAW_MAX_BYTES: u64 = 25 * 1024 * 1024;
pub const SUPPORTED_TTS_FORMATS: &[&str] = &["wav", "mp3", "pcm16"];

#[derive(Debug, Clone, Copy)]
pub struct BuiltinVoice {
    pub id: &'static str,
    pub lang: &'static str,
    pub style: &'static str,
}

pub const BUILTIN_VOICES: &[BuiltinVoice] = &[
    BuiltinVoice {
        id: "mimo_default",
        lang: "ZH / EN",
        style: "Balanced default voice · 默认均衡音色",
    },
    BuiltinVoice {
        id: "冰糖",
        lang: "ZH",
        style: "Bright & lively Chinese female · 清甜灵动女声",
    },
    BuiltinVoice {
        id: "茉莉",
        lang: "ZH",
        style: "Gentle & warm Chinese female · 温柔知性女声",
    },
    BuiltinVoice {
        id: "苏打",
        lang: "ZH",
        style: "Fresh & energetic youth · 清爽活力少年音",
    },
    BuiltinVoice {
        id: "白桦",
        lang: "ZH",
        style: "Calm & steady Chinese male · 沉稳磁性男声",
    },
    BuiltinVoice {
        id: "Mia",
        lang: "EN",
        style: "Warm & natural English female",
    },
    BuiltinVoice {
        id: "Chloe",
        lang: "EN",
        style: "Expressive & upbeat English female",
    },
    BuiltinVoice {
        id: "Milo",
        lang: "EN",
        style: "Friendly conversational English male",
    },
    BuiltinVoice {
        id: "Dean",
        lang: "EN",
        style: "Deep & composed English male",
    },
];

pub fn normalize_tts_format(raw: &str) -> Result<String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "wav" => Ok("wav".to_string()),
        "mp3" => Ok("mp3".to_string()),
        "pcm16" | "pcm" => Ok("pcm16".to_string()),
        other => bail!(
            "Unsupported audio format '{other}'. Supported formats: {}.",
            SUPPORTED_TTS_FORMATS.join(", ")
        ),
    }
}

pub fn file_extension_for_format(format: &str) -> &'static str {
    match format {
        "mp3" => "mp3",
        "pcm16" | "pcm" => "pcm",
        _ => "wav",
    }
}

pub fn combine_instructions(
    voice_prompt: Option<&str>,
    instruction: Option<&str>,
) -> Option<String> {
    let vp = voice_prompt.map(str::trim).filter(|s| !s.is_empty());
    let ins = instruction.map(str::trim).filter(|s| !s.is_empty());
    match (vp, ins) {
        (Some(vp), Some(ins)) => Some(format!("{vp}\n\n{ins}")),
        (Some(vp), None) => Some(vp.to_string()),
        (None, Some(ins)) => Some(ins.to_string()),
        (None, None) => None,
    }
}

pub fn infer_tts_model(
    explicit: Option<&str>,
    has_clone_sample: bool,
    has_voice_prompt: bool,
) -> String {
    if let Some(m) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return match m.to_ascii_lowercase().as_str() {
            "mimo-tts" | "tts" => MODEL_TTS_DEFAULT.to_string(),
            "voicedesign" | "design" => MODEL_TTS_VOICE_DESIGN.to_string(),
            "voiceclone" | "clone" => MODEL_TTS_VOICE_CLONE.to_string(),
            _ => m.to_string(),
        };
    }
    if has_clone_sample {
        MODEL_TTS_VOICE_CLONE.to_string()
    } else if has_voice_prompt {
        MODEL_TTS_VOICE_DESIGN.to_string()
    } else {
        MODEL_TTS_DEFAULT.to_string()
    }
}

async fn read_regular_file_bounded(path: &Path, max_bytes: u64, label: &str) -> Result<Vec<u8>> {
    let meta = tokio::fs::metadata(path)
        .await
        .with_context(|| format!("Failed to inspect {label} '{}'", path.display()))?;
    if !meta.is_file() {
        bail!("{label} '{}' must be a regular file.", path.display());
    }
    if meta.len() == 0 {
        bail!("{label} '{}' is empty.", path.display());
    }
    if meta.len() > max_bytes {
        bail!(
            "{label} '{}' is too large ({} bytes > limit {} bytes).",
            path.display(),
            meta.len(),
            max_bytes
        );
    }

    let file = tokio::fs::File::open(path)
        .await
        .with_context(|| format!("Failed to open {label} '{}'", path.display()))?;
    let mut limited = file.take(max_bytes + 1);
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    limited
        .read_to_end(&mut bytes)
        .await
        .with_context(|| format!("Failed to read {label} '{}'", path.display()))?;
    if bytes.is_empty() {
        bail!("{label} '{}' is empty.", path.display());
    }
    if (bytes.len() as u64) > max_bytes {
        bail!(
            "{label} '{}' exceeded maximum allowed size of {} bytes during read.",
            path.display(),
            max_bytes
        );
    }
    Ok(bytes)
}

pub async fn encode_voice_clone_data_uri(path: &Path) -> Result<String> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let mime = match ext.as_str() {
        "mp3" => "audio/mpeg",
        "wav" => "audio/wav",
        other => bail!(
            "Unsupported voice clone sample extension '.{other}'. Xiaomi MiMo-V2.5 voice cloning accepts .mp3 or .wav."
        ),
    };

    let bytes =
        read_regular_file_bounded(path, VOICE_CLONE_RAW_MAX_BYTES, "Voice clone sample").await?;
    let encoded = general_purpose::STANDARD.encode(bytes);
    if encoded.len() > VOICE_CLONE_BASE64_MAX_BYTES {
        bail!(
            "Voice clone sample exceeds 10 MiB base64 limit ({} bytes > {} bytes).",
            encoded.len(),
            VOICE_CLONE_BASE64_MAX_BYTES
        );
    }
    Ok(format!("data:{mime};base64,{encoded}"))
}

#[derive(Debug, Clone)]
pub struct EncodedAsrAudio {
    pub data_uri: String,
    pub format: String,
    pub raw_bytes: usize,
}

pub async fn encode_asr_audio(path: &Path) -> Result<EncodedAsrAudio> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let (mime, format) = match ext.as_str() {
        "mp3" => ("audio/mp3", "mp3"),
        "wav" => ("audio/wav", "wav"),
        "flac" => ("audio/flac", "flac"),
        "ogg" | "opus" => ("audio/ogg", "ogg"),
        "m4a" | "mp4" => ("audio/mp4", "m4a"),
        "webm" => ("audio/webm", "webm"),
        other => bail!(
            "Unsupported audio extension '.{other}' for ASR. Use .mp3, .wav, .flac, .ogg, .m4a, or .webm."
        ),
    };

    let bytes = read_regular_file_bounded(path, ASR_RAW_MAX_BYTES, "Audio file").await?;
    let raw_bytes = bytes.len();
    let encoded = general_purpose::STANDARD.encode(bytes);
    Ok(EncodedAsrAudio {
        data_uri: format!("data:{mime};base64,{encoded}"),
        format: format.to_string(),
        raw_bytes,
    })
}

pub fn describe_voice_for_log(voice: Option<&str>) -> Option<String> {
    voice.map(|v| {
        if v.starts_with("data:") {
            "embedded voice clone sample".to_string()
        } else {
            v.to_string()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infers_models_and_aliases() {
        assert_eq!(infer_tts_model(None, false, false), "mimo-v2.5-tts");
        assert_eq!(
            infer_tts_model(None, false, true),
            "mimo-v2.5-tts-voicedesign"
        );
        assert_eq!(
            infer_tts_model(None, true, false),
            "mimo-v2.5-tts-voiceclone"
        );
        assert_eq!(
            infer_tts_model(Some("mimo-v2.6-tts"), false, false),
            "mimo-v2.6-tts"
        );
    }

    #[test]
    fn normalizes_formats() {
        assert_eq!(normalize_tts_format("WAV").unwrap(), "wav");
        assert_eq!(normalize_tts_format("pcm").unwrap(), "pcm16");
        assert_eq!(normalize_tts_format("mp3").unwrap(), "mp3");
        assert!(normalize_tts_format("aac").is_err());
    }

    #[test]
    fn combines_voice_prompt_and_instruction() {
        assert_eq!(
            combine_instructions(Some("Bright anime voice"), Some("Speak cheerfully")).as_deref(),
            Some("Bright anime voice\n\nSpeak cheerfully")
        );
        assert_eq!(combine_instructions(Some("  "), None), None);
    }

    #[tokio::test]
    async fn encodes_clone_and_asr_audio_with_guards() {
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("sample.wav");
        tokio::fs::write(&wav, b"RIFFdemo").await.unwrap();

        let uri = encode_voice_clone_data_uri(&wav).await.unwrap();
        assert!(uri.starts_with("data:audio/wav;base64,"));

        let asr = encode_asr_audio(&wav).await.unwrap();
        assert_eq!(asr.format, "wav");
        assert_eq!(asr.raw_bytes, 8);
        assert!(asr.data_uri.starts_with("data:audio/wav;base64,"));

        let bad = dir.path().join("bad.ogg");
        tokio::fs::write(&bad, b"OggS").await.unwrap();
        assert!(encode_voice_clone_data_uri(&bad).await.is_err());

        let empty = dir.path().join("empty.wav");
        tokio::fs::write(&empty, b"").await.unwrap();
        assert!(encode_asr_audio(&empty).await.is_err());
    }
}
