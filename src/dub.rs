use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use serde::Serialize;
use tokio::sync::Semaphore;

use crate::client::{MiMoClient, TtsRequest};
use crate::models::{file_extension_for_format, normalize_tts_format};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DubCue {
    pub index: usize,
    pub timing: Option<String>,
    pub voice: Option<String>,
    pub instruction: Option<String>,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DubClipReport {
    pub index: usize,
    pub timing: Option<String>,
    pub voice: String,
    pub text: String,
    pub output: String,
    pub bytes: usize,
    pub skipped: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct DubManifest {
    pub source: String,
    pub model: String,
    pub format: String,
    pub total_cues: usize,
    pub generated: usize,
    pub skipped: usize,
    pub clips: Vec<DubClipReport>,
}

pub struct DubOptions {
    pub input_path: PathBuf,
    pub output_dir: PathBuf,
    pub model: String,
    pub default_voice: String,
    pub default_instruction: Option<String>,
    pub format: String,
    pub jobs: usize,
    pub resume: bool,
}

/// Parses either `.srt` subtitle cues or plain line-by-line / `[Voice] Text` scripts.
///
/// Dialogue syntax supported in plain text / markdown scripts:
/// - `[冰糖] 欢迎来到这里！`
/// - `[Milo | cheerful] Hello everyone!`
/// - Plain lines without brackets use the default voice.
pub fn parse_script(input: &str, is_srt: bool) -> Vec<DubCue> {
    if is_srt {
        parse_srt(input)
    } else {
        parse_dialogue_lines(input)
    }
}

fn parse_srt(input: &str) -> Vec<DubCue> {
    let normalized = input.replace("\r\n", "\n");
    let mut cues = Vec::new();
    for block in normalized.split("\n\n") {
        let lines: Vec<&str> = block
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        let timing_idx = lines.iter().position(|l| l.contains("-->"));
        let (timing, text_lines) = match timing_idx {
            Some(idx) => (Some(lines[idx].to_string()), &lines[idx + 1..]),
            None => (None, &lines[..]),
        };
        let joined = text_lines.join(" ").trim().to_string();
        if joined.is_empty() {
            continue;
        }
        let (voice, instruction, text) = extract_speaker_prefix(&joined);
        if text.is_empty() {
            continue;
        }
        cues.push(DubCue {
            index: cues.len() + 1,
            timing,
            voice,
            instruction,
            text,
        });
    }
    cues
}

fn parse_dialogue_lines(input: &str) -> Vec<DubCue> {
    let mut cues = Vec::new();
    for raw in input.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        let (voice, instruction, text) = extract_speaker_prefix(line);
        if text.is_empty() {
            continue;
        }
        cues.push(DubCue {
            index: cues.len() + 1,
            timing: None,
            voice,
            instruction,
            text,
        });
    }
    cues
}

fn extract_speaker_prefix(line: &str) -> (Option<String>, Option<String>, String) {
    if let Some(rest) = line.strip_prefix('[')
        && let Some((header, tail)) = rest.split_once(']')
    {
        let text = tail.trim().to_string();
        let header = header.trim();
        if header.is_empty() {
            return (None, None, text);
        }
        if let Some((v, ins)) = header.split_once('|') {
            let voice = Some(v.trim().to_string()).filter(|s| !s.is_empty());
            let instruction = Some(ins.trim().to_string()).filter(|s| !s.is_empty());
            return (voice, instruction, text);
        }
        return (Some(header.to_string()), None, text);
    }
    (None, None, line.trim().to_string())
}

pub async fn run_batch_dub(client: &MiMoClient, opts: DubOptions) -> Result<DubManifest> {
    let raw = tokio::fs::read_to_string(&opts.input_path)
        .await
        .with_context(|| format!("Failed to read script {}", opts.input_path.display()))?;
    let is_srt = opts
        .input_path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("srt"));
    let cues = parse_script(&raw, is_srt);
    if cues.is_empty() {
        bail!("No dubbing cues found in {}", opts.input_path.display());
    }

    let format = normalize_tts_format(&opts.format)?;
    let ext = file_extension_for_format(&format);
    tokio::fs::create_dir_all(&opts.output_dir)
        .await
        .with_context(|| {
            format!(
                "Failed to create output directory {}",
                opts.output_dir.display()
            )
        })?;

    let jobs = opts.jobs.clamp(1, 8);
    let sem = Arc::new(Semaphore::new(jobs));
    let client = Arc::new(client.clone());
    let mut handles = Vec::with_capacity(cues.len());

    for cue in cues {
        let sem = Arc::clone(&sem);
        let client = Arc::clone(&client);
        let output_dir = opts.output_dir.clone();
        let model = opts.model.clone();
        let format = format.clone();
        let default_voice = opts.default_voice.clone();
        let default_instruction = opts.default_instruction.clone();
        let resume = opts.resume;

        handles.push(tokio::spawn(async move {
            let _permit = sem.acquire().await.expect("semaphore closed");
            let filename = format!("{:04}.{ext}", cue.index);
            let out_path = output_dir.join(&filename);
            let voice = cue.voice.unwrap_or(default_voice);

            if resume
                && let Ok(meta) = tokio::fs::metadata(&out_path).await
                && meta.len() > 0
            {
                return Ok::<DubClipReport, anyhow::Error>(DubClipReport {
                    index: cue.index,
                    timing: cue.timing,
                    voice,
                    text: cue.text,
                    output: out_path.display().to_string(),
                    bytes: meta.len() as usize,
                    skipped: true,
                });
            }

            let instruction = cue.instruction.or(default_instruction);
            let resp = client
                .synthesize(TtsRequest {
                    model,
                    text: cue.text.clone(),
                    instruction,
                    voice: Some(voice.clone()),
                    audio_format: format,
                    stream: false,
                })
                .await
                .with_context(|| format!("Cue #{:04} synthesis failed", cue.index))?;

            tokio::fs::write(&out_path, &resp.audio_bytes)
                .await
                .with_context(|| format!("Failed to write {}", out_path.display()))?;

            Ok(DubClipReport {
                index: cue.index,
                timing: cue.timing,
                voice,
                text: cue.text,
                output: out_path.display().to_string(),
                bytes: resp.audio_bytes.len(),
                skipped: false,
            })
        }));
    }

    let mut clips = Vec::with_capacity(handles.len());
    for handle in handles {
        let report = handle.await.context("Dub worker task panicked")??;
        clips.push(report);
    }
    clips.sort_by_key(|c| c.index);

    let skipped = clips.iter().filter(|c| c.skipped).count();
    let generated = clips.len() - skipped;
    let manifest = DubManifest {
        source: opts.input_path.display().to_string(),
        model: opts.model,
        format,
        total_cues: clips.len(),
        generated,
        skipped,
        clips,
    };

    let manifest_path = Path::new(&opts.output_dir).join("manifest.json");
    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    tokio::fs::write(&manifest_path, manifest_json)
        .await
        .with_context(|| format!("Failed to write manifest {}", manifest_path.display()))?;

    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_srt_with_speaker_tags() {
        let srt = "1\n00:00:01,000 --> 00:00:03,500\n[冰糖] 欢迎使用 mimo-voice！\n\n2\n00:00:04,000 --> 00:00:06,200\n[Milo | energetic] Fast Rust CLI.\n";
        let cues = parse_script(srt, true);
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].voice.as_deref(), Some("冰糖"));
        assert_eq!(cues[0].text, "欢迎使用 mimo-voice！");
        assert_eq!(
            cues[0].timing.as_deref(),
            Some("00:00:01,000 --> 00:00:03,500")
        );
        assert_eq!(cues[1].voice.as_deref(), Some("Milo"));
        assert_eq!(cues[1].instruction.as_deref(), Some("energetic"));
        assert_eq!(cues[1].text, "Fast Rust CLI.");
    }

    #[test]
    fn parses_dialogue_script_ignoring_comments() {
        let txt = "# Episode 1\n// Intro\n[茉莉 | 温柔] 大家好。\n普通旁白行。\n";
        let cues = parse_script(txt, false);
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].voice.as_deref(), Some("茉莉"));
        assert_eq!(cues[0].instruction.as_deref(), Some("温柔"));
        assert_eq!(cues[1].voice, None);
        assert_eq!(cues[1].text, "普通旁白行。");
    }

    #[tokio::test]
    async fn batch_dub_generates_and_resumes_clips() {
        use crate::config::ResolvedConfig;
        use base64::{Engine as _, engine::general_purpose};
        use serde_json::json;
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        let b64 = general_purpose::STANDARD.encode(b"RIFF_DUB_CLIP");
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{ "message": { "audio": { "data": b64 } } }]
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("dialogue.txt");
        let out_dir = dir.path().join("out");
        tokio::fs::write(&script, "[冰糖] 第一句\n[Milo] Second line\n")
            .await
            .unwrap();

        let cfg = ResolvedConfig {
            api_key: "tp-dub-test".to_string(),
            base_url: format!("{}/v1", server.uri()),
            default_voice: "mimo_default".to_string(),
            default_format: "wav".to_string(),
            tts_model: None,
            asr_model: None,
            timeout_secs: 15,
            max_retries: 0,
            force_http1: false,
        };
        let client = MiMoClient::from_config(&cfg).unwrap();

        let first = run_batch_dub(
            &client,
            DubOptions {
                input_path: script.clone(),
                output_dir: out_dir.clone(),
                model: "mimo-v2.5-tts".to_string(),
                default_voice: "mimo_default".to_string(),
                default_instruction: None,
                format: "wav".to_string(),
                jobs: 2,
                resume: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(first.total_cues, 2);
        assert_eq!(first.generated, 2);
        assert_eq!(first.skipped, 0);
        assert!(out_dir.join("manifest.json").exists());

        let resumed = run_batch_dub(
            &client,
            DubOptions {
                input_path: script,
                output_dir: out_dir,
                model: "mimo-v2.5-tts".to_string(),
                default_voice: "mimo_default".to_string(),
                default_instruction: None,
                format: "wav".to_string(),
                jobs: 2,
                resume: true,
            },
        )
        .await
        .unwrap();
        assert_eq!(resumed.generated, 0);
        assert_eq!(resumed.skipped, 2);
    }
}
