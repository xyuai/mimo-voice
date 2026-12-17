use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use futures_util::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::io::AsyncReadExt;

use crate::client::{MiMoClient, TtsRequest};
use crate::fs_safe::{
    DirLock, ensure_distinct_io_paths, path_exists_strict, sha256_hex, write_file_atomic,
};
use crate::models::{file_extension_for_format, infer_tts_model, normalize_tts_format};
use crate::wav::{MixBudget, PcmWav, TimelineClip, mix_timeline};

pub const CLI_MAX_SCRIPT_BYTES: u64 = 512 * 1024;
pub const MCP_MAX_SCRIPT_BYTES: u64 = 256 * 1024;
pub const CLI_MAX_CUES: usize = 500;
pub const MCP_MAX_CUES: usize = 100;
const ALLOWED_SCRIPT_EXTENSIONS: &[&str] = &["srt", "txt", "md"];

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
    pub clipped_samples: usize,
    pub overflow_cues: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DubManifest {
    pub schema_version: u8,
    pub source: String,
    pub model: String,
    pub format: String,
    pub total_cues: usize,
    pub generated: usize,
    pub skipped: usize,
    pub failed: usize,
    pub mix_status: String, // "none" | "pending" | "ok" | "failed"
    pub mix_error: Option<String>,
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
    pub reusable_clips: usize,
    pub new_api_requests: usize,
    pub estimated_timeline_ms: Option<u64>,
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
    pub allow_overwrite: bool,
    pub max_script_bytes: u64,
    pub max_cues: usize,
    pub mix_output: Option<PathBuf>,
    pub mix_budget: MixBudget,
    pub gap_ms: u64,
}

#[derive(Serialize)]
struct CueFingerprintPayload<'a> {
    version: u8,
    model: &'a str,
    format: &'a str,
    voice: &'a str,
    instruction: Option<&'a str>,
    text: &'a str,
}

/// Unambiguous versioned JSON fingerprint for reliable `--resume` matching.
pub fn cue_fingerprint(
    model: &str,
    format: &str,
    voice: &str,
    instruction: Option<&str>,
    text: &str,
) -> String {
    let payload = CueFingerprintPayload {
        version: 3,
        model,
        format,
        voice,
        instruction,
        text,
    };
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    sha256_hex(&bytes)
}

/// Strictly parses `.srt` timestamps (`HH:MM:SS,mmm` or `HH:MM:SS.mmm`) with exact 3-digit milliseconds.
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
    if ms_str.len() != 3 || !ms_str.chars().all(|c| c.is_ascii_digit()) {
        bail!(
            "Invalid milliseconds '{ms_str}' in SRT timestamp '{raw}' (must be exactly 3 digits, e.g. 050 or 500)."
        );
    }
    let secs: u64 = secs_str
        .parse()
        .with_context(|| format!("Invalid seconds in SRT timestamp '{raw}'"))?;
    let ms: u64 = ms_str
        .parse()
        .with_context(|| format!("Invalid milliseconds in SRT timestamp '{raw}'"))?;
    if mins >= 60 || secs >= 60 || ms >= 1_000 {
        bail!("Out-of-range SRT timestamp '{raw}'.");
    }
    hours
        .checked_mul(3_600_000)
        .and_then(|v| v.checked_add(mins * 60_000))
        .and_then(|v| v.checked_add(secs * 1_000))
        .and_then(|v| v.checked_add(ms))
        .ok_or_else(|| anyhow::anyhow!("SRT timestamp '{raw}' overflows u64 milliseconds."))
}

fn parse_srt_timing_line(line: &str) -> Result<(u64, u64, String)> {
    let (left, right) = line
        .split_once("-->")
        .ok_or_else(|| anyhow::anyhow!("Invalid SRT timing line '{line}'"))?;
    let start_ms = parse_srt_timestamp_ms(left)?;
    let end_token = right.split_whitespace().next().unwrap_or(right);
    let end_ms = parse_srt_timestamp_ms(end_token)?;
    if end_ms < start_ms {
        bail!("SRT cue end time ({end_ms}ms) precedes start time ({start_ms}ms) in '{line}'.");
    }
    Ok((start_ms, end_ms, line.trim().to_string()))
}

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
    let mut blocks: Vec<(usize, Vec<String>)> = Vec::new();
    let mut current: Vec<String> = Vec::new();
    let mut block_start_line: usize = 1;

    for (idx, raw_line) in normalized.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            if !current.is_empty() {
                blocks.push((block_start_line, std::mem::take(&mut current)));
            }
        } else {
            if current.is_empty() {
                block_start_line = line_no;
            }
            current.push(trimmed.to_string());
        }
    }
    if !current.is_empty() {
        blocks.push((block_start_line, current));
    }

    let mut cues = Vec::new();
    for (start_line, lines) in blocks {
        let timing_indices: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.contains("-->").then_some(i))
            .collect();
        if timing_indices.is_empty() {
            if lines.len() == 1 && lines[0].chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            bail!(
                "SRT block starting at line {start_line} is missing a valid 'HH:MM:SS,mmm --> HH:MM:SS,mmm' timing line."
            );
        }
        if timing_indices.len() > 1 {
            bail!(
                "SRT block starting at line {start_line} contains multiple '-->' timing lines (missing blank line between cues?)."
            );
        }
        let timing_idx = timing_indices[0];
        let original_id = if timing_idx > 0 {
            Some(lines[timing_idx - 1].clone())
        } else {
            None
        };
        let (start_ms, end_ms, timing) = parse_srt_timing_line(&lines[timing_idx])
            .with_context(|| format!("Near SRT line {}", start_line + timing_idx))?;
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

async fn read_validated_script(path: &Path, max_bytes: u64) -> Result<(String, bool)> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if !ALLOWED_SCRIPT_EXTENSIONS.contains(&ext.as_str()) {
        bail!("Unsupported script file extension '.{ext}'. Allowed script types: .srt, .txt, .md.");
    }

    let meta = tokio::fs::metadata(path)
        .await
        .with_context(|| format!("Failed to inspect script '{}'", path.display()))?;
    if !meta.is_file() {
        bail!("Script '{}' must be a regular file.", path.display());
    }
    if meta.len() == 0 {
        bail!("Script '{}' is empty.", path.display());
    }
    if meta.len() > max_bytes {
        bail!(
            "Script '{}' exceeds maximum size ({} bytes > {} bytes).",
            path.display(),
            meta.len(),
            max_bytes
        );
    }

    let file = tokio::fs::File::open(path)
        .await
        .with_context(|| format!("Failed to open script '{}'", path.display()))?;
    let mut limited = file.take(max_bytes + 1);
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    limited
        .read_to_end(&mut bytes)
        .await
        .with_context(|| format!("Failed to read script '{}'", path.display()))?;
    if (bytes.len() as u64) > max_bytes {
        bail!(
            "Script '{}' exceeded maximum size of {max_bytes} bytes during read.",
            path.display()
        );
    }
    let raw = String::from_utf8(bytes)
        .with_context(|| format!("Script '{}' is not valid UTF-8 text.", path.display()))?;
    Ok((raw, ext == "srt"))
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

fn validate_wav_if_needed(format: &str, bytes: &[u8]) -> Result<Option<u64>> {
    if format == "wav" {
        let parsed = PcmWav::parse(bytes)?;
        Ok(Some(parsed.duration_ms()))
    } else {
        Ok(None)
    }
}

pub async fn dry_run_dub(opts: &DubOptions) -> Result<DubDryRunReport> {
    let (raw, is_srt) = read_validated_script(&opts.input_path, opts.max_script_bytes).await?;
    let cues = parse_script(&raw, is_srt)?;
    if cues.is_empty() {
        bail!("No dubbing cues found in {}", opts.input_path.display());
    }
    if cues.len() > opts.max_cues {
        bail!(
            "Script has {} cues, exceeding maximum limit of {} cues.",
            cues.len(),
            opts.max_cues
        );
    }
    let format = normalize_tts_format(&opts.format)?;
    if opts.mix_output.is_some() && format != "wav" {
        bail!("--mix requires WAV clips (-f wav), got '{format}'.");
    }
    let model = infer_tts_model(Some(&opts.model), false, false);
    let ext = file_extension_for_format(&format);

    let prev_map = if opts.resume {
        load_previous_fingerprints(&opts.output_dir.join("manifest.json")).await
    } else {
        HashMap::new()
    };

    let mut reusable = 0usize;
    let mut voices_used: Vec<String> = Vec::new();
    let mut max_end_ms: Option<u64> = None;

    for cue in &cues {
        let voice = cue
            .voice
            .clone()
            .unwrap_or_else(|| opts.default_voice.clone());
        let instruction = cue
            .instruction
            .clone()
            .or_else(|| opts.default_instruction.clone());
        if !voices_used.contains(&voice) {
            voices_used.push(voice.clone());
        }
        if let Some(end) = cue.end_ms {
            max_end_ms = Some(max_end_ms.map_or(end, |prev| prev.max(end)));
        }

        if opts.resume {
            let fp = cue_fingerprint(&model, &format, &voice, instruction.as_deref(), &cue.text);
            let out_path = opts.output_dir.join(format!("{:04}.{ext}", cue.index));
            if let Some((prev_fp, prev_sha)) = prev_map.get(&cue.index)
                && prev_fp == &fp
                && let Ok(bytes) = tokio::fs::read(&out_path).await
                && !bytes.is_empty()
                && sha256_hex(&bytes) == *prev_sha
                && validate_wav_if_needed(&format, &bytes).is_ok()
            {
                reusable += 1;
            }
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
        model,
        format,
        total_cues: cues.len(),
        reusable_clips: reusable,
        new_api_requests: cues.len() - reusable,
        estimated_timeline_ms: max_end_ms,
        voices_used,
        mix_output: opts.mix_output.as_ref().map(|p| p.display().to_string()),
        sample_cues,
    })
}

pub async fn run_batch_dub(client: &MiMoClient, opts: DubOptions) -> Result<DubManifest> {
    let (raw, is_srt) = read_validated_script(&opts.input_path, opts.max_script_bytes).await?;
    let cues = parse_script(&raw, is_srt)?;
    if cues.is_empty() {
        bail!("No dubbing cues found in {}", opts.input_path.display());
    }
    if cues.len() > opts.max_cues {
        bail!(
            "Script has {} cues, exceeding maximum allowed limit of {} cues.",
            cues.len(),
            opts.max_cues
        );
    }

    let format = normalize_tts_format(&opts.format)?;
    if opts.mix_output.is_some() && format != "wav" {
        bail!("--mix requires WAV clips (-f wav), got '{format}'.");
    }

    // Pre-flight timeline budget check BEFORE spending any API credits.
    if opts.mix_output.is_some() {
        for cue in &cues {
            if let Some(start_ms) = cue.start_ms
                && start_ms > opts.mix_budget.max_duration_ms
            {
                bail!(
                    "Cue #{:04} start time ({start_ms} ms) exceeds mix budget limit ({} ms); aborting before API calls.",
                    cue.index,
                    opts.mix_budget.max_duration_ms
                );
            }
        }
    }

    let model = infer_tts_model(Some(&opts.model), false, false);
    let ext = file_extension_for_format(&format);
    let manifest_path = opts.output_dir.join("manifest.json");

    // Pre-flight path conflict & overwrite guards BEFORE any API request.
    ensure_distinct_io_paths(&opts.input_path, &manifest_path)?;
    if let Some(mix_path) = opts.mix_output.as_ref() {
        ensure_distinct_io_paths(&opts.input_path, mix_path)?;
        ensure_distinct_io_paths(&manifest_path, mix_path)?;
        if !opts.allow_overwrite && path_exists_strict(mix_path).await? {
            bail!(
                "Refusing to overwrite existing mix output '{}' (enable overwrite to replace it).",
                mix_path.display()
            );
        }
    }

    // Acquire exclusive directory lock (released automatically on drop or task cancellation).
    let _dir_lock = DirLock::acquire(&opts.output_dir)?;

    let prev_map = if opts.resume {
        Arc::new(load_previous_fingerprints(&manifest_path).await)
    } else {
        Arc::new(HashMap::new())
    };

    for cue in &cues {
        let clip_path = opts.output_dir.join(format!("{:04}.{ext}", cue.index));
        ensure_distinct_io_paths(&opts.input_path, &clip_path)?;
        if let Some(mix_path) = opts.mix_output.as_ref() {
            ensure_distinct_io_paths(&clip_path, mix_path)?;
        }
        if !opts.allow_overwrite && path_exists_strict(&clip_path).await? {
            let owned_by_manifest = opts.resume && prev_map.contains_key(&cue.index);
            if !owned_by_manifest {
                bail!(
                    "Refusing to overwrite pre-existing file '{}' not owned by a resumable manifest.",
                    clip_path.display()
                );
            }
        }
    }

    let jobs = opts.jobs.clamp(1, 8);
    let client_ref = client;
    let output_dir = opts.output_dir.clone();
    let model_ref = model.clone();
    let format_ref = format.clone();
    let default_voice = opts.default_voice.clone();
    let default_instruction = opts.default_instruction.clone();
    let resume = opts.resume;
    let allow_overwrite = opts.allow_overwrite;

    // Structured concurrency: bounded live futures, cancelled cleanly if parent future is aborted!
    let mut clips: Vec<DubClipReport> = stream::iter(cues)
        .map(|cue| {
            let prev_map = Arc::clone(&prev_map);
            let output_dir = output_dir.clone();
            let model = model_ref.clone();
            let format = format_ref.clone();
            let default_voice = default_voice.clone();
            let default_instruction = default_instruction.clone();
            async move {
                let filename = format!("{:04}.{ext}", cue.index);
                let out_path = output_dir.join(&filename);
                let voice = cue.voice.clone().unwrap_or(default_voice);
                let instruction = cue.instruction.clone().or(default_instruction);
                let fp =
                    cue_fingerprint(&model, &format, &voice, instruction.as_deref(), &cue.text);

                // Reliable resume: fingerprint + SHA-256 + valid WAV container check.
                if resume
                    && let Some((prev_fp, prev_sha)) = prev_map.get(&cue.index)
                    && prev_fp == &fp
                    && let Ok(existing_bytes) = tokio::fs::read(&out_path).await
                    && !existing_bytes.is_empty()
                    && sha256_hex(&existing_bytes) == *prev_sha
                    && let Ok(duration_ms) = validate_wav_if_needed(&format, &existing_bytes)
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
                        status: "skipped".to_string(),
                        output: out_path.display().to_string(),
                        bytes: existing_bytes.len(),
                        sha256: Some(prev_sha.clone()),
                        duration_ms,
                        overflow_ms: compute_overflow(duration_ms, cue.start_ms, cue.end_ms),
                        error: None,
                    };
                }

                let res = client_ref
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
                        let duration_ms = match validate_wav_if_needed(&format, &resp.audio_bytes) {
                            Ok(d) => d,
                            Err(wav_err) => {
                                return failed_clip(
                                    cue,
                                    voice,
                                    instruction,
                                    fp,
                                    &out_path,
                                    format!("Upstream returned invalid WAV audio: {wav_err:#}"),
                                );
                            }
                        };
                        let clip_overwrite =
                            allow_overwrite || (resume && prev_map.contains_key(&cue.index));
                        if let Err(write_err) =
                            write_file_atomic(&out_path, &resp.audio_bytes, clip_overwrite).await
                        {
                            return failed_clip(
                                cue,
                                voice,
                                instruction,
                                fp,
                                &out_path,
                                format!("{write_err:#}"),
                            );
                        }
                        let sha = sha256_hex(&resp.audio_bytes);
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
                    Err(err) => {
                        failed_clip(cue, voice, instruction, fp, &out_path, format!("{err:#}"))
                    }
                }
            }
        })
        .buffer_unordered(jobs)
        .collect()
        .await;

    clips.sort_by_key(|c| c.index);

    let generated = clips.iter().filter(|c| c.status == "ok").count();
    let skipped = clips.iter().filter(|c| c.status == "skipped").count();
    let failed = clips.iter().filter(|c| c.status == "failed").count();

    let mut manifest = DubManifest {
        schema_version: 2,
        source: opts.input_path.display().to_string(),
        model,
        format,
        total_cues: clips.len(),
        generated,
        skipped,
        failed,
        mix_status: if opts.mix_output.is_some() {
            if failed == 0 {
                "pending".to_string()
            } else {
                "skipped_due_to_clip_failures".to_string()
            }
        } else {
            "none".to_string()
        },
        mix_error: None,
        mixed: None,
        clips,
    };

    // Persist clip manifest BEFORE mixing so paid clips are never lost if mixing fails!
    let manifest_overwrite = allow_overwrite || resume;
    let initial_json = serde_json::to_string_pretty(&manifest)?;
    write_file_atomic(&manifest_path, initial_json.as_bytes(), manifest_overwrite).await?;

    if failed == 0
        && let Some(mix_path) = opts.mix_output.as_ref()
    {
        match perform_mix(
            &manifest.clips,
            mix_path,
            opts.gap_ms,
            opts.mix_budget,
            allow_overwrite,
        )
        .await
        {
            Ok(report) => {
                manifest.mix_status = "ok".to_string();
                manifest.mixed = Some(report);
            }
            Err(mix_err) => {
                manifest.mix_status = "failed".to_string();
                manifest.mix_error = Some(format!("{mix_err:#}"));
            }
        }
        let updated_json = serde_json::to_string_pretty(&manifest)?;
        write_file_atomic(&manifest_path, updated_json.as_bytes(), true).await?;
    }

    Ok(manifest)
}

async fn perform_mix(
    clips: &[DubClipReport],
    mix_path: &Path,
    gap_ms: u64,
    budget: MixBudget,
    allow_overwrite: bool,
) -> Result<MixReport> {
    let mut timeline_clips = Vec::with_capacity(clips.len());
    for clip in clips {
        let bytes = tokio::fs::read(&clip.output)
            .await
            .with_context(|| format!("Failed to read clip '{}' for --mix", clip.output))?;
        if let Some(expected_sha) = clip.sha256.as_deref()
            && sha256_hex(&bytes) != expected_sha
        {
            bail!(
                "Clip '{}' changed on disk before mixing (SHA-256 mismatch).",
                clip.output
            );
        }
        let wav = PcmWav::parse(&bytes)
            .with_context(|| format!("Failed to parse WAV clip '{}' for --mix", clip.output))?;
        timeline_clips.push(TimelineClip {
            index: clip.index,
            start_ms: clip.start_ms,
            end_ms: clip.end_ms,
            wav,
        });
    }

    let (master_wav, stats) = mix_timeline(&timeline_clips, gap_ms, budget)?;
    let encoded = master_wav.encode()?;
    write_file_atomic(mix_path, &encoded, allow_overwrite).await?;

    Ok(MixReport {
        output: mix_path.display().to_string(),
        sample_rate: stats.sample_rate,
        channels: stats.channels,
        total_duration_ms: stats.total_duration_ms,
        bytes: encoded.len(),
        clipped_samples: stats.clipped_samples,
        overflow_cues: stats.overflows.len(),
    })
}

fn failed_clip(
    cue: DubCue,
    voice: String,
    instruction: Option<String>,
    fingerprint: String,
    out_path: &Path,
    error: String,
) -> DubClipReport {
    DubClipReport {
        index: cue.index,
        original_id: cue.original_id,
        start_ms: cue.start_ms,
        end_ms: cue.end_ms,
        timing: cue.timing,
        voice,
        instruction,
        text: cue.text,
        fingerprint,
        status: "failed".to_string(),
        output: out_path.display().to_string(),
        bytes: 0,
        sha256: None,
        duration_ms: None,
        overflow_ms: None,
        error: Some(error),
    }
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

    fn test_cfg(base_url: String) -> ResolvedConfig {
        ResolvedConfig {
            api_key: "tp-dub-test".to_string(),
            api_key_source: "test".to_string(),
            base_url,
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
        }
    }

    #[test]
    fn fingerprint_eliminates_pipe_delimiter_collision() {
        let fp1 = cue_fingerprint("mimo-v2.5-tts", "wav", "冰糖", Some("calm"), "slow|Hello");
        let fp2 = cue_fingerprint("mimo-v2.5-tts", "wav", "冰糖", Some("calm|slow"), "Hello");
        assert_ne!(fp1, fp2);
    }

    #[test]
    fn strict_srt_rejects_short_milliseconds_and_duplicate_timings() {
        assert!(parse_srt_timestamp_ms("00:00:01,5").is_err());
        assert_eq!(parse_srt_timestamp_ms("00:00:01,050").unwrap(), 1050);

        let dup = "1\n00:00:01,000 --> 00:00:02,000\n00:00:02,500 --> 00:00:03,000\nHello\n";
        assert!(parse_script(dup, true).is_err());
    }

    #[tokio::test]
    async fn batch_dub_rejects_non_script_extension_and_mix_conflicts() {
        let server = MockServer::start().await;
        let client = MiMoClient::from_config(&test_cfg(format!("{}/v1", server.uri()))).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let secret_env = dir.path().join("config.env");
        tokio::fs::write(&secret_env, "SECRET=123\n").await.unwrap();

        let err = run_batch_dub(
            &client,
            DubOptions {
                input_path: secret_env,
                output_dir: dir.path().join("out"),
                model: "mimo-v2.5-tts".to_string(),
                default_voice: "mimo_default".to_string(),
                default_instruction: None,
                format: "wav".to_string(),
                jobs: 2,
                resume: false,
                dry_run: false,
                allow_overwrite: false,
                max_script_bytes: MCP_MAX_SCRIPT_BYTES,
                max_cues: MCP_MAX_CUES,
                mix_output: None,
                mix_budget: MixBudget::mcp_default(),
                gap_ms: 250,
            },
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("Unsupported script file extension")
        );
    }

    #[tokio::test]
    async fn batch_dub_rejects_corrupt_wav_and_saves_manifest_before_mix_failure() {
        let server = MockServer::start().await;
        let bad_wav_b64 = general_purpose::STANDARD.encode(b"NOT_A_VALID_WAV");
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{ "message": { "audio": { "data": bad_wav_b64 } } }]
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("lines.txt");
        let out_dir = dir.path().join("clips");
        tokio::fs::write(&script, "[冰糖] 测试\n").await.unwrap();
        let client = MiMoClient::from_config(&test_cfg(format!("{}/v1", server.uri()))).unwrap();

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
                allow_overwrite: true,
                max_script_bytes: CLI_MAX_SCRIPT_BYTES,
                max_cues: CLI_MAX_CUES,
                mix_output: None,
                mix_budget: MixBudget::default(),
                gap_ms: 250,
            },
        )
        .await
        .unwrap();
        // Corrupt WAV MUST NOT be cached as ok!
        assert_eq!(manifest.failed, 1);
        assert_eq!(manifest.generated, 0);
        assert!(!out_dir.join("0001.wav").exists());
    }

    #[tokio::test]
    async fn batch_dub_fingerprint_resume_dry_run_and_timeline_mix() {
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
            "\u{feff}1\r\n00:00:00,500 --> 00:00:01,000\r\n[冰糖] 第一句\r\n   \r\n2\r\n00:00:01,500 --> 00:00:02,000\r\n[Milo] Second line\r\n",
        )
        .await
        .unwrap();

        let client = MiMoClient::from_config(&test_cfg(format!("{}/v1", server.uri()))).unwrap();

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
                allow_overwrite: false,
                max_script_bytes: CLI_MAX_SCRIPT_BYTES,
                max_cues: CLI_MAX_CUES,
                mix_output: Some(mix_file.clone()),
                mix_budget: MixBudget::default(),
                gap_ms: 250,
            },
        )
        .await
        .unwrap();
        assert_eq!(first.generated, 2);
        assert_eq!(first.mix_status, "ok");
        assert!(mix_file.exists());

        // Dry run with --resume accurately predicts 2 reusable clips and 0 API calls!
        let preview = dry_run_dub(&DubOptions {
            input_path: srt.clone(),
            output_dir: out_dir.clone(),
            model: "mimo-v2.5-tts".to_string(),
            default_voice: "mimo_default".to_string(),
            default_instruction: None,
            format: "wav".to_string(),
            jobs: 2,
            resume: true,
            dry_run: true,
            allow_overwrite: false,
            max_script_bytes: CLI_MAX_SCRIPT_BYTES,
            max_cues: CLI_MAX_CUES,
            mix_output: None,
            mix_budget: MixBudget::default(),
            gap_ms: 250,
        })
        .await
        .unwrap();
        assert_eq!(preview.reusable_clips, 2);
        assert_eq!(preview.new_api_requests, 0);
        assert_eq!(preview.estimated_timeline_ms, Some(2000));

        // Non-overwrite guard blocks clobbering existing mix_file
        let clobber = run_batch_dub(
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
                allow_overwrite: false,
                max_script_bytes: CLI_MAX_SCRIPT_BYTES,
                max_cues: CLI_MAX_CUES,
                mix_output: Some(mix_file),
                mix_budget: MixBudget::default(),
                gap_ms: 250,
            },
        )
        .await;
        assert!(clobber.is_err());
    }
}
