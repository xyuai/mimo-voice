use std::io::Read;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use serde_json::json;

use mimo_voice::client::{AsrRequest, MiMoClient, TtsRequest};
use mimo_voice::config::{
    BASE_URL_PAYG, BASE_URL_TOKEN_PLAN_AMS, BASE_URL_TOKEN_PLAN_CN, BASE_URL_TOKEN_PLAN_SGP,
    ConfigOverrides, resolve_config,
};
use mimo_voice::dub::{DubOptions, run_batch_dub};
use mimo_voice::mcp;
use mimo_voice::models::{
    BUILTIN_VOICES, MODEL_ASR_DEFAULT, MODEL_TTS_DEFAULT, MODEL_TTS_VOICE_CLONE,
    MODEL_TTS_VOICE_DESIGN, combine_instructions, describe_voice_for_log, encode_asr_audio,
    encode_voice_clone_data_uri, file_extension_for_format, infer_tts_model, normalize_tts_format,
};

#[derive(Parser, Debug)]
#[command(
    name = "mimo-voice",
    version,
    about = "Zero-dependency Rust CLI & stdio MCP server for Xiaomi MiMo-V2.5 TTS, Voice Design, Voice Cloning, Batch Dubbing, and ASR",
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

    /// Print machine-readable JSON output
    #[arg(long, global = true)]
    json: bool,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Synthesize speech with built-in MiMo-V2.5-TTS voices (supports style & singing tags)
    Say {
        /// Text to synthesize (omit or pass '-' to read from stdin)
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
        /// Output audio file path (default: speech.<format>)
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
        /// Use SSE streaming to receive audio chunks
        #[arg(long)]
        stream: bool,
        /// Model override (default: mimo-v2.5-tts)
        #[arg(short = 'm', long)]
        model: Option<String>,
    },
    /// Design a brand-new custom voice from a text prompt (mimo-v2.5-tts-voicedesign)
    Design {
        /// Text to synthesize (omit or pass '-' to read from stdin)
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
        /// Text to synthesize (omit or pass '-' to read from stdin)
        text: Option<String>,
        /// Local reference audio file (.mp3 or .wav, <= 10 MB after base64)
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
        /// Local audio file (.mp3, .wav, .flac, .ogg, .m4a, .webm)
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
    /// Batch-dub an .srt subtitle file or `[Voice] Line` dialogue script into numbered clips
    Dub {
        /// Path to an .srt subtitle or plain text / markdown dialogue script
        script: PathBuf,
        /// Directory to save numbered audio clips and manifest.json
        #[arg(short = 'o', long = "out-dir", default_value = "dub_out")]
        out_dir: PathBuf,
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
        /// Skip clips that already exist and are non-empty
        #[arg(long)]
        resume: bool,
        /// Model override (default: mimo-v2.5-tts)
        #[arg(short = 'm', long)]
        model: Option<String>,
    },
    /// List built-in voices, MiMo-V2.5 audio models, and Token Plan endpoints
    Voices,
    /// Run a stdio JSON-RPC 2.0 MCP server for Codex, Claude Code, MiMo-Code, and Cursor
    Mcp,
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
            let mut buf = String::new();
            std::io::stdin()
                .read_to_string(&mut buf)
                .context("Failed to read text from stdin")?;
            let trimmed = buf.trim().to_string();
            if trimmed.is_empty() {
                bail!("No text provided. Pass text as an argument or pipe via stdin.");
            }
            Ok(trimmed)
        }
    }
}

async fn write_audio_file(path: &PathBuf, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("Failed to create directory {}", parent.display()))?;
    }
    tokio::fs::write(path, bytes)
        .await
        .with_context(|| format!("Failed to write {}", path.display()))
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    if matches!(cli.command, Commands::Voices) {
        print_voices(cli.global.json)?;
        return Ok(());
    }

    let overrides = ConfigOverrides {
        api_key: cli.global.api_key,
        base_url: cli.global.base_url,
        region: cli.global.region,
        timeout_secs: cli.global.timeout,
    };
    let cfg = resolve_config(&overrides)?;

    if matches!(cli.command, Commands::Mcp) {
        return mcp::serve_stdio(cfg).await;
    }

    let client = MiMoClient::from_config(&cfg)?;

    match cli.command {
        Commands::Say {
            text,
            voice,
            instruction,
            format,
            output,
            stream,
            model,
        } => {
            let text = read_text_or_stdin(text)?;
            let format = normalize_tts_format(format.as_deref().unwrap_or(&cfg.default_format))?;
            let out_path = output.unwrap_or_else(|| {
                PathBuf::from(format!("speech.{}", file_extension_for_format(&format)))
            });
            let voice = voice.unwrap_or_else(|| cfg.default_voice.clone());
            let model =
                infer_tts_model(model.as_deref().or(cfg.tts_model.as_deref()), false, false);

            let resp = client
                .synthesize(TtsRequest {
                    model,
                    text,
                    instruction,
                    voice: Some(voice),
                    audio_format: format,
                    stream,
                })
                .await?;
            write_audio_file(&out_path, &resp.audio_bytes).await?;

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
                    describe_voice_for_log(resp.voice.as_deref()).unwrap_or_default()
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
            let model = model.unwrap_or_else(|| MODEL_TTS_VOICE_DESIGN.to_string());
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
            write_audio_file(&out_path, &resp.audio_bytes).await?;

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
            let model = model.unwrap_or_else(|| MODEL_TTS_VOICE_CLONE.to_string());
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
            write_audio_file(&out_path, &resp.audio_bytes).await?;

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
                if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    tokio::fs::create_dir_all(parent).await?;
                }
                tokio::fs::write(out_path, &resp.text).await?;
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
            voice,
            instruction,
            format,
            jobs,
            resume,
            model,
        } => {
            let manifest = run_batch_dub(
                &client,
                DubOptions {
                    input_path: script,
                    output_dir: out_dir,
                    model: model
                        .or(cfg.tts_model)
                        .unwrap_or_else(|| MODEL_TTS_DEFAULT.to_string()),
                    default_voice: voice.unwrap_or(cfg.default_voice),
                    default_instruction: instruction,
                    format: format.unwrap_or(cfg.default_format),
                    jobs,
                    resume,
                },
            )
            .await?;

            if cli.global.json {
                println!("{}", serde_json::to_string_pretty(&manifest)?);
            } else {
                println!(
                    "Dubbed {} cues ({} generated, {} skipped) -> manifest saved in {}",
                    manifest.total_cues,
                    manifest.generated,
                    manifest.skipped,
                    PathBuf::from(&manifest.clips[0].output)
                        .parent()
                        .map(|p| p.display().to_string())
                        .unwrap_or_default()
                );
            }
        }
        Commands::Voices | Commands::Mcp => unreachable!(),
    }

    Ok(())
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
