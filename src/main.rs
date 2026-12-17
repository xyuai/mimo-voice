use std::io::{IsTerminal, Read};
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use serde_json::json;

use mimo_voice::client::{AsrRequest, MiMoClient, TtsRequest};
use mimo_voice::config::{
    BASE_URL_PAYG, BASE_URL_TOKEN_PLAN_AMS, BASE_URL_TOKEN_PLAN_CN, BASE_URL_TOKEN_PLAN_SGP,
    ConfigOverrides, FileConfig, resolve_config, resolve_config_optional_key, run_doctor,
};
use mimo_voice::dub::{CLI_MAX_CUES, CLI_MAX_SCRIPT_BYTES, DubOptions, dry_run_dub, run_batch_dub};
use mimo_voice::fs_safe::{ensure_distinct_io_paths, write_file_atomic};
use mimo_voice::mcp::{self, McpServerOptions};
use mimo_voice::models::{
    BUILTIN_VOICES, MODEL_ASR_DEFAULT, MODEL_TTS_DEFAULT, MODEL_TTS_VOICE_CLONE,
    MODEL_TTS_VOICE_DESIGN, combine_instructions, describe_voice_for_log, encode_asr_audio,
    encode_voice_clone_data_uri, file_extension_for_format, infer_tts_model, normalize_tts_format,
};
use mimo_voice::wav::MixBudget;

#[derive(Parser, Debug)]
#[command(
    name = "mimo-voice",
    version,
    about = "Single-binary Rust CLI & sandboxed stdio MCP server for Xiaomi MiMo-V2.5 TTS, Voice Design, Voice Cloning, SRT Timeline Dubbing/Mixing, and ASR",
    long_about = None
)]
struct Cli {
    #[command(flatten)]
    global: GlobalArgs,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Args, Debug, Clone)]
struct GlobalArgs {
    /// Xiaomi MiMo API key (overrides MIMO_API_KEY / XIAOMI_MIMO_API_KEY and config file)
    #[arg(long, global = true)]
    api_key: Option<String>,

    /// Explicit OpenAI-compatible API base URL (overrides MIMO_BASE_URL and --region)
    #[arg(long, global = true)]
    base_url: Option<String>,

    /// Endpoint region/mode: cn, sgp, ams (Token Plan) or payg (Pay-As-You-Go)
    #[arg(long, global = true)]
    region: Option<String>,

    /// HTTP request timeout in seconds
    #[arg(long, global = true)]
    timeout: Option<u64>,

    /// Print machine-readable JSON output (including errors)
    #[arg(long, global = true)]
    json: bool,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Synthesize speech with built-in MiMo-V2.5-TTS voices (supports style, singing, and streaming pipe)
    Say {
        /// Text to synthesize (omit or pass '-' to read piped stdin)
        text: Option<String>,
        /// Built-in voice ID (e.g. mimo_default, 冰糖, 茉莉, 苏打, 白桦, Mia, Chloe, Milo, Dean)
        #[arg(short = 'v', long)]
        voice: Option<String>,
        /// Natural-language delivery, emotion, speed, or singing instruction
        #[arg(short = 'i', long)]
        instruction: Option<String>,
        /// Audio output format: wav, mp3, or pcm16
        #[arg(short = 'f', long)]
        format: Option<String>,
        /// Output audio file path (default: speech.<format>; ignored when --stdout is set)
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        /// Stream raw audio bytes directly to stdout as SSE chunks arrive (diagnostics go to stderr)
        #[arg(long)]
        stdout: bool,
        /// Use SSE streaming to receive audio chunks
        #[arg(long)]
        stream: bool,
        /// Model override (default: mimo-v2.5-tts)
        #[arg(short = 'm', long)]
        model: Option<String>,
    },
    /// Design a brand-new custom voice from a text prompt (mimo-v2.5-tts-voicedesign)
    Design {
        /// Text to synthesize (omit or pass '-' to read piped stdin)
        text: Option<String>,
        /// Natural-language description of the desired voice timbre and persona
        #[arg(short = 'p', long = "voice-prompt")]
        voice_prompt: String,
        /// Optional extra emotion or pacing instruction
        #[arg(short = 'i', long)]
        instruction: Option<String>,
        /// Audio output format: wav, mp3, or pcm16
        #[arg(short = 'f', long)]
        format: Option<String>,
        /// Output audio file path (default: designed.<format>)
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        /// Model override (default: mimo-v2.5-tts-voicedesign)
        #[arg(short = 'm', long)]
        model: Option<String>,
    },
    /// Clone a voice from a local .mp3 or .wav audio sample (mimo-v2.5-tts-voiceclone)
    Clone {
        /// Text to synthesize (omit or pass '-' to read piped stdin)
        text: Option<String>,
        /// Local reference audio file (.mp3 or .wav, <= 7.5 MiB raw / 10 MiB base64)
        #[arg(short = 's', long = "sample")]
        sample: PathBuf,
        /// Optional emotion, pacing, or scene instruction
        #[arg(short = 'i', long)]
        instruction: Option<String>,
        /// Audio output format: wav, mp3, or pcm16
        #[arg(short = 'f', long)]
        format: Option<String>,
        /// Output audio file path (default: cloned.<format>)
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        /// Model override (default: mimo-v2.5-tts-voiceclone)
        #[arg(short = 'm', long)]
        model: Option<String>,
    },
    /// Transcribe audio to text via MiMo-V2.5-ASR (ZH/EN code-switch, dialects, song lyrics)
    Asr {
        /// Local audio file (.mp3, .wav, .flac, .ogg, .m4a, .webm; uploaded to Xiaomi MiMo API)
        audio: PathBuf,
        /// Optional domain terminology or formatting hint
        #[arg(short = 'p', long)]
        prompt: Option<String>,
        /// Write transcript to a file instead of printing only to stdout
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        /// Model override (default: mimo-v2.5-asr)
        #[arg(short = 'm', long)]
        model: Option<String>,
    },
    /// Batch-dub an .srt/.txt/.md script and optionally mix onto one master WAV timeline
    Dub {
        /// Path to an .srt subtitle or plain text / markdown dialogue script
        script: PathBuf,
        /// Directory to save numbered audio clips and manifest.json
        #[arg(short = 'o', long = "out-dir", default_value = "dub_out")]
        out_dir: PathBuf,
        /// Mix all synthesized WAV clips into a single master timeline WAV track (pure Rust, no FFmpeg)
        #[arg(long = "mix")]
        mix_output: Option<PathBuf>,
        /// Gap in milliseconds between sequential clips for non-SRT dialogue scripts
        #[arg(long = "gap-ms", default_value_t = 250)]
        gap_ms: u64,
        /// Fallback built-in voice when a line has no [Voice] tag
        #[arg(short = 'v', long)]
        voice: Option<String>,
        /// Default delivery instruction for cues without an explicit `[Voice | instruction]`
        #[arg(short = 'i', long)]
        instruction: Option<String>,
        /// Audio output format: wav, mp3, or pcm16
        #[arg(short = 'f', long)]
        format: Option<String>,
        /// Max concurrent synthesis requests (1..=8)
        #[arg(short = 'j', long, default_value_t = 2)]
        jobs: usize,
        /// Skip unchanged clips verified by SHA-256 cue fingerprint and WAV integrity check
        #[arg(long)]
        resume: bool,
        /// Preview cues, reusable clips, voices, and estimated API calls without network requests
        #[arg(long)]
        dry_run: bool,
        /// Model override (default: mimo-v2.5-tts)
        #[arg(short = 'm', long)]
        model: Option<String>,
    },
    /// Inspect local config, redacted API key source, resolved endpoint, and workspace permissions
    Doctor,
    /// List built-in voices, MiMo-V2.5 audio models, and Token Plan endpoints
    Voices,
    /// Run a sandboxed stdio JSON-RPC 2.0 MCP server for Codex, Claude Code, MiMo-Code, and Cursor
    Mcp {
        /// Workspace directory that bounds all MCP file reads and writes (default: current directory)
        #[arg(short = 'w', long, default_value = ".")]
        workspace: PathBuf,
        /// Permit MCP tools to overwrite existing files (ceiling: disabled by default)
        #[arg(long)]
        allow_overwrite: bool,
    },
}

fn read_text_or_stdin(arg: Option<String>) -> Result<String> {
    match arg {
        Some(s) if s != "-" => {
            let trimmed = s.trim().to_string();
            if trimmed.is_empty() {
                bail!("Input text cannot be empty.");
            }
            Ok(trimmed)
        }
        _ => {
            let stdin = std::io::stdin();
            if stdin.is_terminal() {
                bail!(
                    "No text provided and stdin is an interactive terminal. Pass text as an argument or pipe text via stdin (e.g. `echo \"Hello\" | mimo-voice say -`)."
                );
            }
            let mut buf = String::new();
            stdin
                .lock()
                .read_to_string(&mut buf)
                .context("Failed to read text from stdin")?;
            let trimmed = buf.trim().to_string();
            if trimmed.is_empty() {
                bail!("Stdin was empty. Provide non-empty text to synthesize.");
            }
            Ok(trimmed)
        }
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    let json_mode = cli.global.json;
    let is_stdout_audio = matches!(cli.command, Commands::Say { stdout: true, .. });
    match run(cli).await {
        Ok(code) => code,
        Err(err) => {
            if json_mode && !is_stdout_audio {
                let payload = json!({
                    "ok": false,
                    "error": format!("{err:#}"),
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).unwrap_or_default()
                );
            } else {
                eprintln!("Error: {err:#}");
            }
            ExitCode::FAILURE
        }
    }
}

async fn run(cli: Cli) -> Result<ExitCode> {
    let overrides = ConfigOverrides {
        api_key: cli.global.api_key.clone(),
        base_url: cli.global.base_url.clone(),
        region: cli.global.region.clone(),
        timeout_secs: cli.global.timeout,
    };

    match cli.command {
        Commands::Voices => {
            print_voices(cli.global.json)?;
            return Ok(ExitCode::SUCCESS);
        }
        Commands::Doctor => {
            let report = run_doctor(&overrides)?;
            if cli.global.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("mimo-voice doctor (v{})", env!("CARGO_PKG_VERSION"));
                println!(
                    "  Config file   : {} ({})",
                    report.config_path.as_deref().unwrap_or("<none>"),
                    if report.config_exists {
                        "loaded"
                    } else {
                        "not found"
                    }
                );
                println!(
                    "  API Key       : {} [{}]",
                    report.api_key_masked.as_deref().unwrap_or("<missing>"),
                    report.api_key_source
                );
                println!(
                    "  Endpoint      : {} [{}]",
                    report.base_url, report.endpoint_source
                );
                println!(
                    "  Defaults      : voice={}, format={}, timeout={}s, retries={}",
                    report.default_voice,
                    report.default_format,
                    report.timeout_secs,
                    report.max_retries
                );
                println!(
                    "  HTTP mode     : {}",
                    if report.force_http1 {
                        "HTTP/1.1 forced"
                    } else {
                        "HTTP/2 + HTTP/1.1 auto"
                    }
                );
                println!(
                    "  Working dir   : {} ({})",
                    report.cwd,
                    if report.cwd_writable {
                        "writable"
                    } else {
                        "NOT writable"
                    }
                );
            }
            return Ok(ExitCode::SUCCESS);
        }
        Commands::Dub {
            script,
            out_dir,
            mix_output,
            gap_ms,
            voice,
            instruction,
            format,
            jobs,
            resume,
            dry_run: true,
            model,
        } => {
            let (_, _, file_cfg) = FileConfig::load_default()?;
            let report = dry_run_dub(&DubOptions {
                input_path: script,
                output_dir: out_dir,
                model: model
                    .or(file_cfg.tts_model)
                    .unwrap_or_else(|| MODEL_TTS_DEFAULT.to_string()),
                default_voice: voice
                    .or(file_cfg.default_voice)
                    .unwrap_or_else(|| "mimo_default".to_string()),
                default_instruction: instruction,
                format: format
                    .or(file_cfg.default_format)
                    .unwrap_or_else(|| "wav".to_string()),
                jobs,
                resume,
                dry_run: true,
                allow_overwrite: true,
                max_script_bytes: CLI_MAX_SCRIPT_BYTES,
                max_cues: CLI_MAX_CUES,
                mix_output,
                mix_budget: MixBudget::default(),
                gap_ms,
            })
            .await?;

            if cli.global.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Dry-run preview: {} ({}, model={}, format={})",
                    report.source,
                    if report.is_srt { "SRT" } else { "script" },
                    report.model,
                    report.format
                );
                println!("  Total cues         : {}", report.total_cues);
                println!("  Reusable clips     : {}", report.reusable_clips);
                println!("  New API requests   : {}", report.new_api_requests);
                if let Some(ms) = report.estimated_timeline_ms {
                    println!("  Estimated timeline : {} ms", ms);
                }
                println!(
                    "  Voices ({})         : {}",
                    report.voices_used.len(),
                    report.voices_used.join(", ")
                );
                if let Some(m) = &report.mix_output {
                    println!("  Master mix         : {m}");
                }
                for line in &report.sample_cues {
                    println!("  {line}");
                }
            }
            return Ok(ExitCode::SUCCESS);
        }
        _ => {}
    }

    if let Commands::Mcp {
        workspace,
        allow_overwrite,
    } = cli.command
    {
        let cfg = resolve_config_optional_key(&overrides)?;
        mcp::serve_stdio(
            cfg,
            McpServerOptions {
                workspace,
                allow_overwrite,
            },
        )
        .await?;
        return Ok(ExitCode::SUCCESS);
    }

    let cfg = resolve_config(&overrides)?;

    let client = MiMoClient::from_config(&cfg)?;

    match cli.command {
        Commands::Say {
            text,
            voice,
            instruction,
            format,
            output,
            stdout,
            stream,
            model,
        } => {
            if stdout && cli.global.json {
                bail!("Cannot combine --stdout (raw audio pipe) with --json.");
            }
            let text = read_text_or_stdin(text)?;
            let format = normalize_tts_format(format.as_deref().unwrap_or(&cfg.default_format))?;
            let voice = voice.unwrap_or_else(|| cfg.default_voice.clone());
            let model =
                infer_tts_model(model.as_deref().or(cfg.tts_model.as_deref()), false, false);
            if model.to_ascii_lowercase().contains("voiceclone") {
                bail!("Use `mimo-voice clone --sample <mp3|wav>` for voice cloning models.");
            }
            let voice_opt = if model.to_ascii_lowercase().contains("voicedesign") {
                None
            } else {
                Some(voice)
            };

            if stdout {
                let mut out = tokio::io::stdout();
                let summary = client
                    .synthesize_stream_to(
                        TtsRequest {
                            model,
                            text,
                            instruction,
                            voice: voice_opt,
                            audio_format: format,
                            stream: true,
                        },
                        &mut out,
                    )
                    .await?;
                eprintln!(
                    "Streamed {} bytes ({} chunks, model={}, format={}) to stdout",
                    summary.bytes_written,
                    summary.streamed_chunks,
                    summary.model,
                    summary.audio_format
                );
                return Ok(ExitCode::SUCCESS);
            }

            let out_path = output.unwrap_or_else(|| {
                PathBuf::from(format!("speech.{}", file_extension_for_format(&format)))
            });

            let resp = client
                .synthesize(TtsRequest {
                    model,
                    text,
                    instruction,
                    voice: voice_opt,
                    audio_format: format,
                    stream,
                })
                .await?;
            write_file_atomic(&out_path, &resp.audio_bytes, true).await?;

            if cli.global.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "model": resp.model,
                        "voice": describe_voice_for_log(resp.voice.as_deref()),
                        "format": resp.audio_format,
                        "stream": stream,
                        "streamed_chunks": resp.streamed_chunks,
                        "output": out_path.display().to_string(),
                        "bytes": resp.audio_bytes.len(),
                        "transcript": resp.transcript,
                        "base_url": client.base_url(),
                    }))?
                );
            } else {
                println!(
                    "Saved {} ({} bytes, model={}, voice={})",
                    out_path.display(),
                    resp.audio_bytes.len(),
                    resp.model,
                    describe_voice_for_log(resp.voice.as_deref())
                        .unwrap_or_else(|| "designed".to_string())
                );
            }
        }
        Commands::Design {
            text,
            voice_prompt,
            instruction,
            format,
            output,
            model,
        } => {
            let text = read_text_or_stdin(text)?;
            let format = normalize_tts_format(format.as_deref().unwrap_or(&cfg.default_format))?;
            let out_path = output.unwrap_or_else(|| {
                PathBuf::from(format!("designed.{}", file_extension_for_format(&format)))
            });
            let model = infer_tts_model(model.as_deref(), false, true);
            let combined = combine_instructions(Some(&voice_prompt), instruction.as_deref());

            let resp = client
                .synthesize(TtsRequest {
                    model,
                    text,
                    instruction: combined,
                    voice: None,
                    audio_format: format,
                    stream: false,
                })
                .await?;
            write_file_atomic(&out_path, &resp.audio_bytes, true).await?;

            if cli.global.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "model": resp.model,
                        "format": resp.audio_format,
                        "output": out_path.display().to_string(),
                        "bytes": resp.audio_bytes.len(),
                        "transcript": resp.transcript,
                    }))?
                );
            } else {
                println!(
                    "Saved designed voice to {} ({} bytes, model={})",
                    out_path.display(),
                    resp.audio_bytes.len(),
                    resp.model
                );
            }
        }
        Commands::Clone {
            text,
            sample,
            instruction,
            format,
            output,
            model,
        } => {
            let text = read_text_or_stdin(text)?;
            let format = normalize_tts_format(format.as_deref().unwrap_or(&cfg.default_format))?;
            let out_path = output.unwrap_or_else(|| {
                PathBuf::from(format!("cloned.{}", file_extension_for_format(&format)))
            });
            ensure_distinct_io_paths(&sample, &out_path)?;

            let model = infer_tts_model(model.as_deref(), true, false);
            let data_uri = encode_voice_clone_data_uri(&sample).await?;

            let resp = client
                .synthesize(TtsRequest {
                    model,
                    text,
                    instruction,
                    voice: Some(data_uri),
                    audio_format: format,
                    stream: false,
                })
                .await?;
            write_file_atomic(&out_path, &resp.audio_bytes, true).await?;

            if cli.global.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "model": resp.model,
                        "sample": sample.display().to_string(),
                        "format": resp.audio_format,
                        "output": out_path.display().to_string(),
                        "bytes": resp.audio_bytes.len(),
                        "transcript": resp.transcript,
                    }))?
                );
            } else {
                println!(
                    "Saved cloned voice to {} ({} bytes, sample={}, model={})",
                    out_path.display(),
                    resp.audio_bytes.len(),
                    sample.display(),
                    resp.model
                );
            }
        }
        Commands::Asr {
            audio,
            prompt,
            output,
            model,
        } => {
            if let Some(out_path) = output.as_ref() {
                ensure_distinct_io_paths(&audio, out_path)?;
            }
            let encoded = encode_asr_audio(&audio).await?;
            let model = model
                .or(cfg.asr_model)
                .unwrap_or_else(|| MODEL_ASR_DEFAULT.to_string());

            let resp = client
                .transcribe(AsrRequest {
                    model,
                    audio: encoded,
                    prompt,
                })
                .await?;

            if let Some(out_path) = output.as_ref() {
                write_file_atomic(out_path, resp.text.as_bytes(), true).await?;
            }

            if cli.global.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "model": resp.model,
                        "format": resp.format,
                        "input_bytes": resp.input_bytes,
                        "output": output.as_ref().map(|p| p.display().to_string()),
                        "text": resp.text,
                    }))?
                );
            } else {
                println!("{}", resp.text);
            }
        }
        Commands::Dub {
            script,
            out_dir,
            mix_output,
            gap_ms,
            voice,
            instruction,
            format,
            jobs,
            resume,
            dry_run: _,
            model,
        } => {
            let manifest = run_batch_dub(
                &client,
                DubOptions {
                    input_path: script,
                    output_dir: out_dir.clone(),
                    model: model
                        .or(cfg.tts_model)
                        .unwrap_or_else(|| MODEL_TTS_DEFAULT.to_string()),
                    default_voice: voice.unwrap_or(cfg.default_voice),
                    default_instruction: instruction,
                    format: format.unwrap_or(cfg.default_format),
                    jobs,
                    resume,
                    dry_run: false,
                    allow_overwrite: true,
                    max_script_bytes: CLI_MAX_SCRIPT_BYTES,
                    max_cues: CLI_MAX_CUES,
                    mix_output,
                    mix_budget: MixBudget::default(),
                    gap_ms,
                },
            )
            .await?;

            let failed_overall = manifest.failed > 0 || manifest.mix_status == "failed";

            if cli.global.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": !failed_overall,
                        "manifest": manifest,
                    }))?
                );
                return Ok(if failed_overall {
                    ExitCode::FAILURE
                } else {
                    ExitCode::SUCCESS
                });
            }

            println!(
                "Dubbed {} cues ({} generated, {} skipped, {} failed) -> manifest saved in {}",
                manifest.total_cues,
                manifest.generated,
                manifest.skipped,
                manifest.failed,
                out_dir.display()
            );
            if let Some(mix) = &manifest.mixed {
                println!(
                    "Mixed master WAV -> {} ({} ms, {} Hz, {} ch, {} bytes, {} clipped, {} overflow warnings)",
                    mix.output,
                    mix.total_duration_ms,
                    mix.sample_rate,
                    mix.channels,
                    mix.bytes,
                    mix.clipped_samples,
                    mix.overflow_cues
                );
            } else if let Some(err) = &manifest.mix_error {
                eprintln!(
                    "Mixing failed (generated clips were preserved in {}/manifest.json): {err}",
                    out_dir.display()
                );
            }

            if failed_overall {
                return Ok(ExitCode::FAILURE);
            }
        }
        Commands::Voices | Commands::Doctor | Commands::Mcp { .. } => unreachable!(),
    }

    Ok(ExitCode::SUCCESS)
}

fn print_voices(as_json: bool) -> Result<()> {
    if as_json {
        let voices: Vec<_> = BUILTIN_VOICES
            .iter()
            .map(|v| json!({ "id": v.id, "lang": v.lang, "style": v.style }))
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "models": {
                    "tts": MODEL_TTS_DEFAULT,
                    "voice_design": MODEL_TTS_VOICE_DESIGN,
                    "voice_clone": MODEL_TTS_VOICE_CLONE,
                    "asr": MODEL_ASR_DEFAULT,
                },
                "endpoints": {
                    "payg": BASE_URL_PAYG,
                    "cn": BASE_URL_TOKEN_PLAN_CN,
                    "sgp": BASE_URL_TOKEN_PLAN_SGP,
                    "ams": BASE_URL_TOKEN_PLAN_AMS,
                },
                "voices": voices,
            }))?
        );
        return Ok(());
    }

    println!("Xiaomi MiMo-V2.5 Audio Models:");
    println!("  TTS (Built-in / Singing) : {MODEL_TTS_DEFAULT}");
    println!("  TTS (Voice Design)       : {MODEL_TTS_VOICE_DESIGN}");
    println!("  TTS (Voice Clone)        : {MODEL_TTS_VOICE_CLONE}");
    println!("  ASR (Speech-to-Text)     : {MODEL_ASR_DEFAULT}");
    println!();
    println!("Built-in Voices:");
    for v in BUILTIN_VOICES {
        println!("  {:<14} [{:<7}]  {}", v.id, v.lang, v.style);
    }
    println!();
    println!("Endpoint Regions (--region / MIMO_REGION):");
    println!("  cn   -> {BASE_URL_TOKEN_PLAN_CN}  (auto for tp-* keys)");
    println!("  sgp  -> {BASE_URL_TOKEN_PLAN_SGP}");
    println!("  ams  -> {BASE_URL_TOKEN_PLAN_AMS}");
    println!("  payg -> {BASE_URL_PAYG}  (default for non-tp keys)");
    Ok(())
}
