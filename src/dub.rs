use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;

use crate::client::{MiMoClient, TtsRequest};
use crate::fs_safe::{sha256_hex, write_file_atomic};
use crate::models::{file_extension_for_format, infer_tts_model, normalize_tts_format};
use crate::wav::{PcmWav, TimelineClip, mix_timeline};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DubCue {
    pub index: usize,
    pub original_id: Option<String>,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub timing: Option<String>,
    pub voice: Option<String>,
    pub instruction: Option<String>,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DubClipReport {
    pub index: usize,
    pub original_id: Option<String>,
    pub start_ms: Option<u64>,
    pub end_ms: Option<u64>,
    pub timing: Option<String>,
    pub voice: String,
    pub instruction: Option<String>,
    pub text: String,
    pub fingerprint: String,
    pub status: String, // "ok" | "skipped" | "failed"
    pub output: String,
    pub bytes: usize,
    pub sha256: Option<String>,
    pub duration_ms: Option<u64>,
    pub overflow_ms: Option<u64>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MixReport {
    pub output: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub total_duration_ms: u64,
    pub bytes: usize,
    pub overflow_cues: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DubManifest {
    pub source: String,
    pub model: String,
    pub format: String,
    pub total_cues: usize,
    pub generated: usize,
    pub skipped: usize,
    pub failed: usize,
    pub mixed: Option<MixReport>,
    pub clips: Vec<DubClipReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DubDryRunReport {
    pub source: String,
    pub is_srt: bool,
    pub model: String,
    pub format: String,
    pub total_cues: usize,
    pub voices_used: Vec<String>,
    pub mix_output: Option<String>,
    pub sample_cues: Vec<String>,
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
    pub dry_run: bool,
    pub mix_output: Option<PathBuf>,
    pub gap_ms: u64,
}

pub fn cue_fingerprint(
    model: &str,
    format: &str,
    voice: &str,
    instruction: Option<&str>,
    text: &str,
) -> String {
    let payload = format!(
        "v2|{model}|{format}|{voice}|{}|{text}",
        instruction.unwrap_or("")
    );
    sha256_hex(payload.as_bytes())
}

/// Parses `.srt` timestamps (`HH:MM:SS,mmm` or `HH:MM:SS.mmm`) into milliseconds.
pub fn parse_srt_timestamp_ms(raw: &str) -> Result<u64> {
    let clean = raw.trim().replace(',', ".");
    let parts: Vec<&str> = clean.split(':').collect();
    if parts.len() != 3 {
        bail!("Invalid SRT timestamp '{raw}' (expected HH:MM:SS,mmm).");
    }
    let hours: u64 = parts[0]
        .trim()
        .parse()
        .with_context(|| format!("Invalid hours in SRT timestamp '{raw}'"))?;
    let mins: u64 = parts[1]
        .trim()
        .parse()
        .with_context(|| format!("Invalid minutes in SRT timestamp '{raw}'"))?;
    let (secs_str, ms_str) = parts[2]
        .trim()
        .split_once('.')
        .ok_or_else(|| anyhow::anyhow!("Missing milliseconds in SRT timestamp '{raw}'"))?;
    let secs: u64 = secs_str
        .parse()
        .with_context(|| format!("Invalid seconds in SRT timestamp '{raw}'"))?;
    let ms: u64 = ms_str
        .parse()
        .with_context(|| format!("Invalid milliseconds in SRT timestamp '{raw}'"))?;
    if mins >= 60 || secs >= 60 || ms >= 1000 {
        bail!("Out-of-range SRT timestamp '{raw}'.");
    }
    Ok(hours * 3_600_000 + mins * 60_000 + secs * 1_000 + ms)
}

fn parse_srt_timing_line(line: &str) -> Result<(u64, u64, String)> {
    let (left, right) = line
        .split_once("-->")
        .ok_or_else(|| anyhow::anyhow!("Invalid SRT timing line '{line}'"))?;
    let start_ms = parse_srt_timestamp_ms(left)?;
    // Strip optional trailing WebVTT/SRT cue settings after end timestamp.
    let end_token = right.split_whitespace().next().unwrap_or(right);
    let end_ms = parse_srt_timestamp_ms(end_token)?;
    if end_ms < start_ms {
        bail!("SRT cue end time ({end_ms}ms) precedes start time ({start_ms}ms) in '{line}'.");
    }
    Ok((start_ms, end_ms, line.trim().to_string()))
}

/// Parses either `.srt` subtitle cues or plain line-by-line / `[Voice] Text` scripts.
/// Automatically strips a leading UTF-8 BOM.
pub fn parse_script(input: &str, is_srt: bool) -> Result<Vec<DubCue>> {
    let stripped = input.strip_prefix('\u{feff}').unwrap_or(input);
    if is_srt {
        parse_srt(stripped)
    } else {
        Ok(parse_dialogue_lines(stripped))
    }
}

fn parse_srt(input: &str) -> Result<Vec<DubCue>> {
    let normalized = input.replace("\r\n", "\n").replace('\r', "\n");
    let mut blocks: Vec<Vec<String>> = Vec::new();
    let mut current: Vec<String> = Vec::new();

    for raw_line in normalized.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if !current.is_empty() {
                blocks.push(std::mem::take(&mut current));
            }
        } else {
            current.push(trimmed.to_string());
        }
    }
    if !current.is_empty() {
        blocks.push(current);
    }

    let mut cues = Vec::new();
    for (block_idx, lines) in blocks.into_iter().enumerate() {
        let Some(timing_idx) = lines.iter().position(|l| l.contains("-->")) else {
            // Skip stray numeric index lines; fail clearly if non-numeric garbage has no timing.
            if lines.len() == 1 && lines[0].chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            bail!(
                "SRT block #{} is missing a valid 'HH:MM:SS,mmm --> HH:MM:SS,mmm' timing line.",
                block_idx + 1
            );
        };

        let original_id = if timing_idx > 0 {
            Some(lines[timing_idx - 1].clone())
        } else {
            None
        };
        let (start_ms, end_ms, timing) = parse_srt_timing_line(&lines[timing_idx])?;
        let text_lines = &lines[timing_idx + 1..];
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
            original_id,
            start_ms: Some(start_ms),
            end_ms: Some(end_ms),
            timing: Some(timing),
            voice,
            instruction,
            text,
        });
    }
    Ok(cues)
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
            original_id: None,
            start_ms: None,
            end_ms: None,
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

pub async fn dry_run_dub(opts: &DubOptions) -> Result<DubDryRunReport> {
    let raw = tokio::fs::read_to_string(&opts.input_path)
        .await
        .with_context(|| format!("Failed to read script {}", opts.input_path.display()))?;
    let is_srt = opts
        .input_path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("srt"));
    let cues = parse_script(&raw, is_srt)?;
    if cues.is_empty() {
        bail!("No dubbing cues found in {}", opts.input_path.display());
    }
    let format = normalize_tts_format(&opts.format)?;
    if opts.mix_output.is_some() && format != "wav" {
        bail!("--mix currently requires WAV clips (-f wav), got '{format}'.");
    }

    let mut voices_used: Vec<String> = Vec::new();
    for cue in &cues {
        let v = cue
            .voice
            .clone()
            .unwrap_or_else(|| opts.default_voice.clone());
        if !voices_used.contains(&v) {
            voices_used.push(v);
        }
    }
    let sample_cues = cues
        .iter()
        .take(5)
        .map(|c| {
            let v = c.voice.as_deref().unwrap_or(&opts.default_voice);
            match &c.timing {
                Some(t) => format!("#{:04} [{v}] ({t}) {}", c.index, c.text),
                None => format!("#{:04} [{v}] {}", c.index, c.text),
            }
        })
        .collect();

    Ok(DubDryRunReport {
        source: opts.input_path.display().to_string(),
        is_srt,
        model: infer_tts_model(Some(&opts.model), false, false),
        format,
        total_cues: cues.len(),
        voices_used,
        mix_output: opts.mix_output.as_ref().map(|p| p.display().to_string()),
        sample_cues,
    })
}

async fn load_previous_fingerprints(manifest_path: &Path) -> HashMap<usize, (String, String)> {
    let Ok(raw) = tokio::fs::read_to_string(manifest_path).await else {
        return HashMap::new();
    };
    let Ok(prev) = serde_json::from_str::<DubManifest>(&raw) else {
        return HashMap::new();
    };
    let mut map = HashMap::new();
    for clip in prev.clips {
        if clip.status != "failed"
            && let Some(hash) = clip.sha256
        {
            map.insert(clip.index, (clip.fingerprint, hash));
        }
    }
    map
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
    let cues = parse_script(&raw, is_srt)?;
    if cues.is_empty() {
        bail!("No dubbing cues found in {}", opts.input_path.display());
    }

    let format = normalize_tts_format(&opts.format)?;
    if opts.mix_output.is_some() && format != "wav" {
        bail!("--mix requires WAV clips (-f wav), got '{format}'.");
    }
    let model = infer_tts_model(Some(&opts.model), false, false);
    let ext = file_extension_for_format(&format);
    tokio::fs::create_dir_all(&opts.output_dir)
        .await
        .with_context(|| {
            format!(
                "Failed to create output directory {}",
                opts.output_dir.display()
            )
        })?;

    let manifest_path = opts.output_dir.join("manifest.json");
    let prev_map = if opts.resume {
        Arc::new(load_previous_fingerprints(&manifest_path).await)
    } else {
        Arc::new(HashMap::new())
    };

    let jobs = opts.jobs.clamp(1, 8);
    let sem = Arc::new(Semaphore::new(jobs));
    let client = Arc::new(client.clone());
    let mut handles = Vec::with_capacity(cues.len());

    for cue in cues {
        let sem = Arc::clone(&sem);
        let client = Arc::clone(&client);
        let prev_map = Arc::clone(&prev_map);
        let output_dir = opts.output_dir.clone();
        let model = model.clone();
        let format = format.clone();
        let default_voice = opts.default_voice.clone();
        let default_instruction = opts.default_instruction.clone();
        let resume = opts.resume;

        handles.push(tokio::spawn(async move {
            let _permit = sem.acquire().await.expect("semaphore closed");
            let filename = format!("{:04}.{ext}", cue.index);
            let out_path = output_dir.join(&filename);
            let voice = cue.voice.unwrap_or(default_voice);
            let instruction = cue.instruction.or(default_instruction);
            let fp = cue_fingerprint(&model, &format, &voice, instruction.as_deref(), &cue.text);

            // Reliable fingerprint + file SHA-256 resume check.
            if resume
                && let Some((prev_fp, prev_sha)) = prev_map.get(&cue.index)
                && prev_fp == &fp
                && let Ok(existing_bytes) = tokio::fs::read(&out_path).await
                && !existing_bytes.is_empty()
                && sha256_hex(&existing_bytes) == *prev_sha
            {
                let duration_ms = if format == "wav" {
                    PcmWav::parse(&existing_bytes).ok().map(|w| w.duration_ms())
                } else {
                    None
                };
                return DubClipReport {
                    index: cue.index,
                    original_id: cue.original_id,
                    start_ms: cue.start_ms,
                    end_ms: cue.end_ms,
                    timing: cue.timing,
                    voice,
                    instruction,
                    text: cue.text,
                    fingerprint: fp,
                    status: "skipped".to_string(),
                    output: out_path.display().to_string(),
                    bytes: existing_bytes.len(),
                    sha256: Some(prev_sha.clone()),
                    duration_ms,
                    overflow_ms: compute_overflow(duration_ms, cue.start_ms, cue.end_ms),
                    error: None,
                };
            }

            let res = client
                .synthesize(TtsRequest {
                    model,
                    text: cue.text.clone(),
                    instruction: instruction.clone(),
                    voice: Some(voice.clone()),
                    audio_format: format.clone(),
                    stream: false,
                })
                .await;

            match res {
                Ok(resp) => {
                    if let Err(write_err) =
                        write_file_atomic(&out_path, &resp.audio_bytes, true).await
                    {
                        return DubClipReport {
                            index: cue.index,
                            original_id: cue.original_id,
                            start_ms: cue.start_ms,
                            end_ms: cue.end_ms,
                            timing: cue.timing,
                            voice,
                            instruction,
                            text: cue.text,
                            fingerprint: fp,
                            status: "failed".to_string(),
                            output: out_path.display().to_string(),
                            bytes: 0,
                            sha256: None,
                            duration_ms: None,
                            overflow_ms: None,
                            error: Some(format!("{write_err:#}")),
                        };
                    }
                    let sha = sha256_hex(&resp.audio_bytes);
                    let duration_ms = if format == "wav" {
                        PcmWav::parse(&resp.audio_bytes)
                            .ok()
                            .map(|w| w.duration_ms())
                    } else {
                        None
                    };
                    DubClipReport {
                        index: cue.index,
                        original_id: cue.original_id,
                        start_ms: cue.start_ms,
                        end_ms: cue.end_ms,
                        timing: cue.timing,
                        voice,
                        instruction,
                        text: cue.text,
                        fingerprint: fp,
                        status: "ok".to_string(),
                        output: out_path.display().to_string(),
                        bytes: resp.audio_bytes.len(),
                        sha256: Some(sha),
                        duration_ms,
                        overflow_ms: compute_overflow(duration_ms, cue.start_ms, cue.end_ms),
                        error: None,
                    }
                }
                Err(err) => DubClipReport {
                    index: cue.index,
                    original_id: cue.original_id,
                    start_ms: cue.start_ms,
                    end_ms: cue.end_ms,
                    timing: cue.timing,
                    voice,
                    instruction,
                    text: cue.text,
                    fingerprint: fp,
                    status: "failed".to_string(),
                    output: out_path.display().to_string(),
                    bytes: 0,
                    sha256: None,
                    duration_ms: None,
                    overflow_ms: None,
                    error: Some(format!("{err:#}")),
                },
            }
        }));
    }

    let mut clips = Vec::with_capacity(handles.len());
    for handle in handles {
        let report = handle.await.context("Dub worker task panicked")?;
        clips.push(report);
    }
    clips.sort_by_key(|c| c.index);

    let generated = clips.iter().filter(|c| c.status == "ok").count();
    let skipped = clips.iter().filter(|c| c.status == "skipped").count();
    let failed = clips.iter().filter(|c| c.status == "failed").count();

    let mut mixed = None;
    if failed == 0
        && let Some(mix_path) = opts.mix_output.as_ref()
    {
        let mut timeline_clips = Vec::with_capacity(clips.len());
        for clip in &clips {
            let bytes = tokio::fs::read(&clip.output)
                .await
                .with_context(|| format!("Failed to read clip '{}' for --mix", clip.output))?;
            let wav = PcmWav::parse(&bytes)
                .with_context(|| format!("Failed to parse WAV clip '{}' for --mix", clip.output))?;
            timeline_clips.push(TimelineClip {
                index: clip.index,
                start_ms: clip.start_ms,
                end_ms: clip.end_ms,
                wav,
            });
        }
        let (master_wav, stats) = mix_timeline(&timeline_clips, opts.gap_ms)?;
        let encoded = master_wav.encode()?;
        write_file_atomic(mix_path, &encoded, true).await?;
        mixed = Some(MixReport {
            output: mix_path.display().to_string(),
            sample_rate: stats.sample_rate,
            channels: stats.channels,
            total_duration_ms: stats.total_duration_ms,
            bytes: encoded.len(),
            overflow_cues: stats.overflows.len(),
        });
    }

    let manifest = DubManifest {
        source: opts.input_path.display().to_string(),
        model,
        format,
        total_cues: clips.len(),
        generated,
        skipped,
        failed,
        mixed,
        clips,
    };

    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    write_file_atomic(&manifest_path, manifest_json.as_bytes(), true).await?;

    Ok(manifest)
}

fn compute_overflow(
    duration_ms: Option<u64>,
    start_ms: Option<u64>,
    end_ms: Option<u64>,
) -> Option<u64> {
    let dur = duration_ms?;
    let start = start_ms?;
    let end = end_ms?;
    let slot = end.saturating_sub(start);
    if dur > slot { Some(dur - slot) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ResolvedConfig;
    use base64::{Engine as _, engine::general_purpose};
    use serde_json::json;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn dummy_wav_bytes(ms: u64, val: i16) -> Vec<u8> {
        let sr = 16_000u32;
        let frames = ((ms * u64::from(sr)) / 1000) as usize;
        PcmWav {
            sample_rate: sr,
            channels: 1,
            samples: vec![val; frames],
        }
        .encode()
        .unwrap()
    }

    #[test]
    fn parses_srt_with_bom_and_whitespace_separators() {
        let srt = "\u{feff}1\r\n00:00:01,000 --> 00:00:03,500\r\n[冰糖] 欢迎使用 mimo-voice！\r\n   \r\n2\r\n00:00:04,000 --> 00:00:06,200\r\n[Milo | energetic] Fast Rust CLI.\r\n";
        let cues = parse_script(srt, true).unwrap();
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].original_id.as_deref(), Some("1"));
        assert_eq!(cues[0].start_ms, Some(1000));
        assert_eq!(cues[0].end_ms, Some(3500));
        assert_eq!(cues[0].voice.as_deref(), Some("冰糖"));
        assert_eq!(cues[1].voice.as_deref(), Some("Milo"));
        assert_eq!(cues[1].instruction.as_deref(), Some("energetic"));
    }

    #[test]
    fn parses_bom_dialogue_script_and_rejects_bad_srt_timing() {
        let txt = "\u{feff}[茉莉 | 温柔] 大家好。\n# comment\n普通旁白行。\n";
        let cues = parse_script(txt, false).unwrap();
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].voice.as_deref(), Some("茉莉"));

        let bad_srt = "1\n00:00:05,000 --> 00:00:02,000\nreversed\n";
        assert!(parse_script(bad_srt, true).is_err());
    }

    #[tokio::test]
    async fn batch_dub_fingerprint_resume_and_timeline_mix() {
        let server = MockServer::start().await;
        let wav_b64 = general_purpose::STANDARD.encode(dummy_wav_bytes(400, 1200));
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{ "message": { "audio": { "data": wav_b64 } } }]
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let srt = dir.path().join("movie.srt");
        let out_dir = dir.path().join("clips");
        let mix_file = dir.path().join("master.wav");
        tokio::fs::write(
            &srt,
            "1\n00:00:00,500 --> 00:00:01,000\n[冰糖] 第一句\n\n2\n00:00:01,500 --> 00:00:02,000\n[Milo] Second line\n",
        )
        .await
        .unwrap();

        let cfg = ResolvedConfig {
            api_key: "tp-dub-test".to_string(),
            api_key_source: "test".to_string(),
            base_url: format!("{}/v1", server.uri()),
            endpoint_source: "test".to_string(),
            config_path: None,
            config_loaded: false,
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
                input_path: srt.clone(),
                output_dir: out_dir.clone(),
                model: "mimo-v2.5-tts".to_string(),
                default_voice: "mimo_default".to_string(),
                default_instruction: None,
                format: "wav".to_string(),
                jobs: 2,
                resume: false,
                dry_run: false,
                mix_output: Some(mix_file.clone()),
                gap_ms: 250,
            },
        )
        .await
        .unwrap();
        assert_eq!(first.generated, 2);
        assert_eq!(first.failed, 0);
        assert!(mix_file.exists());
        let mixed_wav = PcmWav::parse(&tokio::fs::read(&mix_file).await.unwrap()).unwrap();
        assert_eq!(mixed_wav.duration_ms(), 1900); // 1500ms start + 400ms clip

        // Unchanged script -> resume skips both
        let resumed = run_batch_dub(
            &client,
            DubOptions {
                input_path: srt.clone(),
                output_dir: out_dir.clone(),
                model: "mimo-v2.5-tts".to_string(),
                default_voice: "mimo_default".to_string(),
                default_instruction: None,
                format: "wav".to_string(),
                jobs: 2,
                resume: true,
                dry_run: false,
                mix_output: None,
                gap_ms: 250,
            },
        )
        .await
        .unwrap();
        assert_eq!(resumed.generated, 0);
        assert_eq!(resumed.skipped, 2);

        // Editing cue #2 text MUST invalidate cue #2's fingerprint while skipping cue #1!
        tokio::fs::write(
            &srt,
            "1\n00:00:00,500 --> 00:00:01,000\n[冰糖] 第一句\n\n2\n00:00:01,500 --> 00:00:02,000\n[Milo] Updated line\n",
        )
        .await
        .unwrap();
        let partial_regen = run_batch_dub(
            &client,
            DubOptions {
                input_path: srt,
                output_dir: out_dir,
                model: "mimo-v2.5-tts".to_string(),
                default_voice: "mimo_default".to_string(),
                default_instruction: None,
                format: "wav".to_string(),
                jobs: 2,
                resume: true,
                dry_run: false,
                mix_output: None,
                gap_ms: 250,
            },
        )
        .await
        .unwrap();
        assert_eq!(partial_regen.skipped, 1);
        assert_eq!(partial_regen.generated, 1);
    }

    #[tokio::test]
    async fn batch_dub_persists_manifest_on_partial_failure() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(500).set_body_string("upstream boom"))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("lines.txt");
        let out_dir = dir.path().join("clips");
        tokio::fs::write(&script, "[冰糖] 一\n[白桦] 二\n")
            .await
            .unwrap();

        let cfg = ResolvedConfig {
            api_key: "tp-dub-test".to_string(),
            api_key_source: "test".to_string(),
            base_url: format!("{}/v1", server.uri()),
            endpoint_source: "test".to_string(),
            config_path: None,
            config_loaded: false,
            default_voice: "mimo_default".to_string(),
            default_format: "wav".to_string(),
            tts_model: None,
            asr_model: None,
            timeout_secs: 15,
            max_retries: 0,
            force_http1: false,
        };
        let client = MiMoClient::from_config(&cfg).unwrap();

        let manifest = run_batch_dub(
            &client,
            DubOptions {
                input_path: script,
                output_dir: out_dir.clone(),
                model: "mimo-v2.5-tts".to_string(),
                default_voice: "mimo_default".to_string(),
                default_instruction: None,
                format: "wav".to_string(),
                jobs: 2,
                resume: false,
                dry_run: false,
                mix_output: None,
                gap_ms: 250,
            },
        )
        .await
        .unwrap();

        assert_eq!(manifest.failed, 2);
        assert!(out_dir.join("manifest.json").exists());
        assert!(manifest.clips[0].error.is_some());
    }
}
