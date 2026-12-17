use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use serde_json::{Map, Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::Mutex;
use tokio::task::AbortHandle;

use crate::client::{AsrRequest, MiMoClient, TtsRequest};
use crate::config::ResolvedConfig;
use crate::dub::{DubOptions, run_batch_dub};
use crate::fs_safe::{
    WorkspaceJail, ensure_distinct_io_paths, unique_output_filename, write_file_atomic,
};
use crate::models::{
    BUILTIN_VOICES, MODEL_ASR_DEFAULT, MODEL_TTS_DEFAULT, MODEL_TTS_VOICE_CLONE,
    MODEL_TTS_VOICE_DESIGN, SUPPORTED_TTS_FORMATS, combine_instructions, describe_voice_for_log,
    encode_asr_audio, encode_voice_clone_data_uri, file_extension_for_format, infer_tts_model,
    normalize_tts_format,
};

const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-03-26", "2024-11-05"];
const LATEST_PROTOCOL_VERSION: &str = "2025-03-26";

#[derive(Debug, Clone)]
pub struct McpServerOptions {
    pub workspace: PathBuf,
    pub allow_overwrite: bool,
}

#[derive(Clone)]
pub struct McpState {
    client: MiMoClient,
    cfg: ResolvedConfig,
    jail: WorkspaceJail,
    allow_overwrite: bool,
    initialized: Arc<AtomicBool>,
    inflight: Arc<Mutex<HashMap<String, AbortHandle>>>,
}

impl McpState {
    pub fn new(cfg: ResolvedConfig, opts: McpServerOptions) -> Result<Self> {
        let client = MiMoClient::from_config(&cfg)?;
        let jail = WorkspaceJail::new(opts.workspace)?;
        Ok(Self {
            client,
            cfg,
            jail,
            allow_overwrite: opts.allow_overwrite,
            initialized: Arc::new(AtomicBool::new(false)),
            inflight: Arc::new(Mutex::new(HashMap::new())),
        })
    }
}

enum ToolError {
    InvalidParams(String),
    Execution(anyhow::Error),
}

pub async fn serve_stdio(cfg: ResolvedConfig, opts: McpServerOptions) -> Result<()> {
    let state = Arc::new(McpState::new(cfg, opts)?);
    let stdin = tokio::io::stdin();
    let stdout = Arc::new(Mutex::new(tokio::io::stdout()));
    let mut lines = BufReader::new(stdin).lines();

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim().to_string();
        if trimmed.is_empty() {
            continue;
        }

        // Fast-path parse to allow spawning slow `tools/call` concurrently while keeping `ping` & cancel responsive.
        let parsed: Value = match serde_json::from_str(&trimmed) {
            Ok(v) => v,
            Err(err) => {
                write_json_line(
                    &stdout,
                    &json_rpc_error(Value::Null, -32700, &format!("Parse error: {err}")),
                )
                .await?;
                continue;
            }
        };

        if let Some(resp) = validate_jsonrpc_envelope(&parsed) {
            write_json_line(&stdout, &resp).await?;
            continue;
        }

        let method = parsed
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let id = parsed.get("id").cloned();

        // Handle cancellation notification immediately.
        if id.is_none() {
            if method == "notifications/cancelled"
                && let Some(req_id) = parsed.get("params").and_then(|p| p.get("requestId"))
            {
                let key = id_key(req_id);
                if let Some(handle) = state.inflight.lock().await.remove(&key) {
                    handle.abort();
                }
            }
            continue;
        }

        let id = id.unwrap();
        if method == "tools/call" {
            let state_clone = Arc::clone(&state);
            let stdout_clone = Arc::clone(&stdout);
            let req_key = id_key(&id);
            let req_key_cleanup = req_key.clone();
            let parsed_clone = parsed;
            let handle = tokio::spawn(async move {
                if let Some(resp) = handle_parsed_message(&parsed_clone, &state_clone).await {
                    let _ = write_json_line(&stdout_clone, &resp).await;
                }
                state_clone.inflight.lock().await.remove(&req_key_cleanup);
            });
            state
                .inflight
                .lock()
                .await
                .insert(req_key, handle.abort_handle());
        } else if let Some(resp) = handle_parsed_message(&parsed, &state).await {
            write_json_line(&stdout, &resp).await?;
        }
    }

    // Abort any dangling tasks on stdin EOF.
    let handles: Vec<AbortHandle> = state
        .inflight
        .lock()
        .await
        .drain()
        .map(|(_, h)| h)
        .collect();
    for h in handles {
        h.abort();
    }
    Ok(())
}

async fn write_json_line(stdout: &Arc<Mutex<tokio::io::Stdout>>, val: &Value) -> Result<()> {
    let mut serialized = serde_json::to_string(val)?;
    serialized.push('\n');
    let mut out = stdout.lock().await;
    out.write_all(serialized.as_bytes()).await?;
    out.flush().await?;
    Ok(())
}

fn id_key(id: &Value) -> String {
    serde_json::to_string(id).unwrap_or_default()
}

fn validate_jsonrpc_envelope(msg: &Value) -> Option<Value> {
    let Some(obj) = msg.as_object() else {
        return Some(json_rpc_error(
            Value::Null,
            -32600,
            "Invalid Request: expected JSON object",
        ));
    };

    let id_for_err = obj
        .get("id")
        .filter(|v| v.is_string() || v.is_number() || v.is_null())
        .cloned()
        .unwrap_or(Value::Null);

    if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
        return Some(json_rpc_error(
            id_for_err,
            -32600,
            "Invalid Request: `jsonrpc` must be \"2.0\"",
        ));
    }

    if let Some(id) = obj.get("id")
        && !(id.is_string() || id.is_number())
    {
        return Some(json_rpc_error(
            Value::Null,
            -32600,
            "Invalid Request: `id` must be a string or number",
        ));
    }

    let valid_method = obj
        .get("method")
        .and_then(Value::as_str)
        .is_some_and(|m| !m.trim().is_empty());
    if !valid_method {
        return Some(json_rpc_error(
            id_for_err,
            -32600,
            "Invalid Request: `method` must be a non-empty string",
        ));
    }

    None
}

pub async fn handle_raw_message(raw: &str, state: &McpState) -> Option<Value> {
    let parsed: Value = match serde_json::from_str(raw) {
        Ok(v) => v,
        Err(err) => {
            return Some(json_rpc_error(
                Value::Null,
                -32700,
                &format!("Parse error: {err}"),
            ));
        }
    };
    if let Some(err_resp) = validate_jsonrpc_envelope(&parsed) {
        return Some(err_resp);
    }
    handle_parsed_message(&parsed, state).await
}

async fn handle_parsed_message(msg: &Value, state: &McpState) -> Option<Value> {
    let method = msg
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let Some(id) = msg.get("id").cloned() else {
        if method == "notifications/initialized" {
            state.initialized.store(true, Ordering::SeqCst);
        }
        return None;
    };

    match method {
        "initialize" => {
            let requested = msg
                .get("params")
                .and_then(|p| p.get("protocolVersion"))
                .and_then(Value::as_str);
            let negotiated = match requested {
                Some(v) if SUPPORTED_PROTOCOL_VERSIONS.contains(&v) => v,
                _ => LATEST_PROTOCOL_VERSION,
            };
            state.initialized.store(true, Ordering::SeqCst);
            Some(json_rpc_ok(
                id,
                json!({
                    "protocolVersion": negotiated,
                    "capabilities": {
                        "tools": {}
                    },
                    "serverInfo": {
                        "name": "mimo-voice",
                        "version": env!("CARGO_PKG_VERSION")
                    }
                }),
            ))
        }
        "ping" => Some(json_rpc_ok(id, json!({}))),
        "tools/list" => {
            if !state.initialized.load(Ordering::SeqCst) {
                return Some(json_rpc_error(
                    id,
                    -32002,
                    "Server not initialized: call `initialize` first.",
                ));
            }
            Some(json_rpc_ok(id, json!({ "tools": tool_definitions() })))
        }
        "tools/call" => {
            if !state.initialized.load(Ordering::SeqCst) {
                return Some(json_rpc_error(
                    id,
                    -32002,
                    "Server not initialized: call `initialize` first.",
                ));
            }
            let Some(params) = msg.get("params").and_then(Value::as_object) else {
                return Some(json_rpc_error(
                    id,
                    -32602,
                    "Invalid params: `params` must be an object.",
                ));
            };
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return Some(json_rpc_error(
                    id,
                    -32602,
                    "Invalid params: `params.name` must be a string.",
                ));
            };
            let empty_map = Map::new();
            let args = match params.get("arguments") {
                None => &empty_map,
                Some(Value::Object(map)) => map,
                Some(_) => {
                    return Some(json_rpc_error(
                        id,
                        -32602,
                        "Invalid params: `params.arguments` must be an object.",
                    ));
                }
            };

            match dispatch_tool(name, args, state).await {
                Ok(payload) => {
                    let text =
                        serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_string());
                    Some(json_rpc_ok(
                        id,
                        json!({
                            "content": [{ "type": "text", "text": text }],
                            "isError": false
                        }),
                    ))
                }
                Err(ToolError::InvalidParams(msg_err)) => {
                    Some(json_rpc_error(id, -32602, &msg_err))
                }
                Err(ToolError::Execution(err)) => Some(json_rpc_ok(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": format!("Error: {err:#}") }],
                        "isError": true
                    }),
                )),
            }
        }
        other => Some(json_rpc_error(
            id,
            -32601,
            &format!("Method not found: {other}"),
        )),
    }
}

pub fn tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "mimo_tts",
            "description": "Synthesize speech using Xiaomi MiMo-V2.5-TTS built-in voices (supports style/emotion instructions and singing tags) and save the audio file inside the authorized MCP workspace.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "text": { "type": "string", "description": "Spoken text to synthesize." },
                    "output": { "type": "string", "description": "Output path inside MCP workspace (default: unique mimo_tts_<ts>.<ext>)." },
                    "voice": { "type": "string", "description": "Built-in voice ID: mimo_default, 冰糖, 茉莉, 苏打, 白桦, Mia, Chloe, Milo, Dean." },
                    "instruction": { "type": "string", "description": "Optional style, emotion, speed, or singing instruction." },
                    "format": { "type": "string", "enum": SUPPORTED_TTS_FORMATS, "description": "Audio format (wav, mp3, pcm16)." },
                    "stream": { "type": "boolean", "description": "Use SSE streaming (default: false)." },
                    "overwrite": { "type": "boolean", "description": "Allow replacing an existing file (default: false unless server --allow-overwrite is set)." },
                    "model": { "type": "string", "description": "Optional TTS model override (default: mimo-v2.5-tts)." }
                },
                "required": ["text"]
            }
        }),
        json!({
            "name": "mimo_voice_design",
            "description": "Create a custom voice from a natural-language description via Xiaomi MiMo-V2.5 Voice Design (mimo-v2.5-tts-voicedesign) and save audio inside the MCP workspace.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "text": { "type": "string", "description": "Spoken text to synthesize." },
                    "voice_prompt": { "type": "string", "description": "Natural-language description of the target voice timbre and persona." },
                    "instruction": { "type": "string", "description": "Optional extra delivery instruction." },
                    "output": { "type": "string", "description": "Output path inside MCP workspace." },
                    "format": { "type": "string", "enum": SUPPORTED_TTS_FORMATS },
                    "overwrite": { "type": "boolean" },
                    "model": { "type": "string", "description": "Optional model override (default: mimo-v2.5-tts-voicedesign)." }
                },
                "required": ["text", "voice_prompt"]
            }
        }),
        json!({
            "name": "mimo_voice_clone",
            "description": "Clone a voice from a local .mp3 or .wav audio sample inside the MCP workspace (<= 7.5 MiB raw / 10 MiB base64) via mimo-v2.5-tts-voiceclone.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "text": { "type": "string", "description": "Spoken text to synthesize." },
                    "sample_path": { "type": "string", "description": "Path to .mp3 or .wav sample inside MCP workspace." },
                    "instruction": { "type": "string", "description": "Optional delivery instruction." },
                    "output": { "type": "string", "description": "Output path inside MCP workspace." },
                    "format": { "type": "string", "enum": SUPPORTED_TTS_FORMATS },
                    "overwrite": { "type": "boolean" },
                    "model": { "type": "string", "description": "Optional model override (default: mimo-v2.5-tts-voiceclone)." }
                },
                "required": ["text", "sample_path"]
            }
        }),
        json!({
            "name": "mimo_asr",
            "description": "Transcribe a local audio file inside the MCP workspace via Xiaomi MiMo-V2.5-ASR (uploads audio to Xiaomi MiMo API; supports ZH/EN code-switch, dialects, and lyrics).",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "audio_path": { "type": "string", "description": "Path to audio file inside MCP workspace (.mp3, .wav, .flac, .ogg, .m4a, .webm)." },
                    "prompt": { "type": "string", "description": "Optional terminology or formatting hint." },
                    "model": { "type": "string", "description": "Optional ASR model override (default: mimo-v2.5-asr)." }
                },
                "required": ["audio_path"]
            }
        }),
        json!({
            "name": "mimo_dub",
            "description": "Batch-dub an .srt subtitle or [Voice] dialogue script inside the MCP workspace, with SHA-256 fingerprint resume and optional pure-Rust timeline WAV mixing.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "script_path": { "type": "string", "description": "Path to .srt or dialogue script inside MCP workspace." },
                    "out_dir": { "type": "string", "description": "Output directory inside MCP workspace (default: dub_out)." },
                    "mix_output": { "type": "string", "description": "Optional path inside MCP workspace for the mixed master WAV timeline track." },
                    "voice": { "type": "string", "description": "Default built-in voice ID." },
                    "instruction": { "type": "string", "description": "Default delivery instruction." },
                    "format": { "type": "string", "enum": SUPPORTED_TTS_FORMATS },
                    "jobs": { "type": "integer", "minimum": 1, "maximum": 8 },
                    "resume": { "type": "boolean" },
                    "gap_ms": { "type": "integer", "minimum": 0 },
                    "model": { "type": "string" }
                },
                "required": ["script_path"]
            }
        }),
        json!({
            "name": "mimo_voices",
            "description": "List available Xiaomi MiMo-V2.5 audio models, built-in voice IDs, and the active MCP workspace root.",
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            }
        }),
    ]
}

async fn dispatch_tool(
    name: &str,
    args: &Map<String, Value>,
    state: &McpState,
) -> std::result::Result<Value, ToolError> {
    match name {
        "mimo_voices" => {
            reject_unknown_keys(args, &[])?;
            let voices: Vec<_> = BUILTIN_VOICES
                .iter()
                .map(|v| json!({ "id": v.id, "lang": v.lang, "style": v.style }))
                .collect();
            Ok(json!({
                "workspace": state.jail.root().display().to_string(),
                "base_url": state.client.base_url(),
                "models": {
                    "tts": MODEL_TTS_DEFAULT,
                    "voice_design": MODEL_TTS_VOICE_DESIGN,
                    "voice_clone": MODEL_TTS_VOICE_CLONE,
                    "asr": MODEL_ASR_DEFAULT,
                },
                "voices": voices,
            }))
        }
        "mimo_tts" => {
            reject_unknown_keys(
                args,
                &[
                    "text",
                    "output",
                    "voice",
                    "instruction",
                    "format",
                    "stream",
                    "overwrite",
                    "model",
                ],
            )?;
            let text = req_str(args, "text")?;
            let format_raw = opt_str(args, "format")?.unwrap_or(&state.cfg.default_format);
            let format = normalize_tts_format(format_raw)
                .map_err(|e| ToolError::InvalidParams(e.to_string()))?;
            let output =
                resolve_mcp_output(&state.jail, opt_str(args, "output")?, "mimo_tts", &format)?;
            let overwrite = opt_bool(args, "overwrite")?.unwrap_or(state.allow_overwrite);
            let voice = opt_str(args, "voice")?
                .map(str::to_string)
                .unwrap_or_else(|| state.cfg.default_voice.clone());
            let model = infer_tts_model(
                opt_str(args, "model")?.or(state.cfg.tts_model.as_deref()),
                false,
                false,
            );
            let stream = opt_bool(args, "stream")?.unwrap_or(false);

            let resp = state
                .client
                .synthesize(TtsRequest {
                    model,
                    text: text.to_string(),
                    instruction: opt_str(args, "instruction")?.map(str::to_string),
                    voice: Some(voice),
                    audio_format: format,
                    stream,
                })
                .await
                .map_err(ToolError::Execution)?;

            write_file_atomic(&output, &resp.audio_bytes, overwrite)
                .await
                .map_err(ToolError::Execution)?;
            Ok(json!({
                "ok": true,
                "model": resp.model,
                "voice": describe_voice_for_log(resp.voice.as_deref()),
                "format": resp.audio_format,
                "output": output.display().to_string(),
                "bytes": resp.audio_bytes.len(),
                "streamed_chunks": resp.streamed_chunks,
                "transcript": resp.transcript,
                "base_url": state.client.base_url(),
            }))
        }
        "mimo_voice_design" => {
            reject_unknown_keys(
                args,
                &[
                    "text",
                    "voice_prompt",
                    "instruction",
                    "output",
                    "format",
                    "overwrite",
                    "model",
                ],
            )?;
            let text = req_str(args, "text")?;
            let voice_prompt = req_str(args, "voice_prompt")?;
            let format_raw = opt_str(args, "format")?.unwrap_or(&state.cfg.default_format);
            let format = normalize_tts_format(format_raw)
                .map_err(|e| ToolError::InvalidParams(e.to_string()))?;
            let output = resolve_mcp_output(
                &state.jail,
                opt_str(args, "output")?,
                "mimo_design",
                &format,
            )?;
            let overwrite = opt_bool(args, "overwrite")?.unwrap_or(state.allow_overwrite);
            let model = infer_tts_model(opt_str(args, "model")?, false, true);
            let instruction =
                combine_instructions(Some(voice_prompt), opt_str(args, "instruction")?);

            let resp = state
                .client
                .synthesize(TtsRequest {
                    model,
                    text: text.to_string(),
                    instruction,
                    voice: None,
                    audio_format: format,
                    stream: false,
                })
                .await
                .map_err(ToolError::Execution)?;

            write_file_atomic(&output, &resp.audio_bytes, overwrite)
                .await
                .map_err(ToolError::Execution)?;
            Ok(json!({
                "ok": true,
                "model": resp.model,
                "format": resp.audio_format,
                "output": output.display().to_string(),
                "bytes": resp.audio_bytes.len(),
                "transcript": resp.transcript,
            }))
        }
        "mimo_voice_clone" => {
            reject_unknown_keys(
                args,
                &[
                    "text",
                    "sample_path",
                    "instruction",
                    "output",
                    "format",
                    "overwrite",
                    "model",
                ],
            )?;
            let text = req_str(args, "text")?;
            let sample_raw = req_str(args, "sample_path")?;
            let sample_path = state
                .jail
                .resolve_existing_file(sample_raw)
                .map_err(|e| ToolError::InvalidParams(e.to_string()))?;
            let format_raw = opt_str(args, "format")?.unwrap_or(&state.cfg.default_format);
            let format = normalize_tts_format(format_raw)
                .map_err(|e| ToolError::InvalidParams(e.to_string()))?;
            let output =
                resolve_mcp_output(&state.jail, opt_str(args, "output")?, "mimo_clone", &format)?;
            ensure_distinct_io_paths(&sample_path, &output)
                .map_err(|e| ToolError::InvalidParams(e.to_string()))?;
            let overwrite = opt_bool(args, "overwrite")?.unwrap_or(state.allow_overwrite);
            let model = infer_tts_model(opt_str(args, "model")?, true, false);
            let data_uri = encode_voice_clone_data_uri(&sample_path)
                .await
                .map_err(ToolError::Execution)?;

            let resp = state
                .client
                .synthesize(TtsRequest {
                    model,
                    text: text.to_string(),
                    instruction: opt_str(args, "instruction")?.map(str::to_string),
                    voice: Some(data_uri),
                    audio_format: format,
                    stream: false,
                })
                .await
                .map_err(ToolError::Execution)?;

            write_file_atomic(&output, &resp.audio_bytes, overwrite)
                .await
                .map_err(ToolError::Execution)?;
            Ok(json!({
                "ok": true,
                "model": resp.model,
                "sample": sample_path.display().to_string(),
                "format": resp.audio_format,
                "output": output.display().to_string(),
                "bytes": resp.audio_bytes.len(),
                "transcript": resp.transcript,
            }))
        }
        "mimo_asr" => {
            reject_unknown_keys(args, &["audio_path", "prompt", "model"])?;
            let audio_raw = req_str(args, "audio_path")?;
            let audio_path = state
                .jail
                .resolve_existing_file(audio_raw)
                .map_err(|e| ToolError::InvalidParams(e.to_string()))?;
            let model = opt_str(args, "model")?
                .map(str::to_string)
                .or_else(|| state.cfg.asr_model.clone())
                .unwrap_or_else(|| MODEL_ASR_DEFAULT.to_string());
            let audio = encode_asr_audio(&audio_path)
                .await
                .map_err(ToolError::Execution)?;

            let resp = state
                .client
                .transcribe(AsrRequest {
                    model,
                    audio,
                    prompt: opt_str(args, "prompt")?.map(str::to_string),
                })
                .await
                .map_err(ToolError::Execution)?;

            Ok(json!({
                "ok": true,
                "model": resp.model,
                "format": resp.format,
                "input_bytes": resp.input_bytes,
                "text": resp.text,
            }))
        }
        "mimo_dub" => {
            reject_unknown_keys(
                args,
                &[
                    "script_path",
                    "out_dir",
                    "mix_output",
                    "voice",
                    "instruction",
                    "format",
                    "jobs",
                    "resume",
                    "gap_ms",
                    "model",
                ],
            )?;
            let script_raw = req_str(args, "script_path")?;
            let script_path = state
                .jail
                .resolve_existing_file(script_raw)
                .map_err(|e| ToolError::InvalidParams(e.to_string()))?;
            let out_dir_raw = opt_str(args, "out_dir")?.unwrap_or("dub_out");
            let out_dir = state
                .jail
                .resolve_output_path(out_dir_raw)
                .map_err(|e| ToolError::InvalidParams(e.to_string()))?;
            let mix_output = match opt_str(args, "mix_output")? {
                Some(m) => Some(
                    state
                        .jail
                        .resolve_output_path(m)
                        .map_err(|e| ToolError::InvalidParams(e.to_string()))?,
                ),
                None => None,
            };
            let format = opt_str(args, "format")?
                .unwrap_or(&state.cfg.default_format)
                .to_string();
            let jobs = opt_u64(args, "jobs")?.unwrap_or(2) as usize;
            let resume = opt_bool(args, "resume")?.unwrap_or(true);
            let gap_ms = opt_u64(args, "gap_ms")?.unwrap_or(250);
            let model = opt_str(args, "model")?
                .map(str::to_string)
                .or_else(|| state.cfg.tts_model.clone())
                .unwrap_or_else(|| MODEL_TTS_DEFAULT.to_string());
            let voice = opt_str(args, "voice")?
                .map(str::to_string)
                .unwrap_or_else(|| state.cfg.default_voice.clone());

            let manifest = run_batch_dub(
                &state.client,
                DubOptions {
                    input_path: script_path,
                    output_dir: out_dir,
                    model,
                    default_voice: voice,
                    default_instruction: opt_str(args, "instruction")?.map(str::to_string),
                    format,
                    jobs,
                    resume,
                    dry_run: false,
                    mix_output,
                    gap_ms,
                },
            )
            .await
            .map_err(ToolError::Execution)?;

            Ok(serde_json::to_value(manifest).map_err(|e| ToolError::Execution(e.into()))?)
        }
        unknown => Err(ToolError::InvalidParams(format!(
            "Unknown MCP tool '{unknown}'"
        ))),
    }
}

fn reject_unknown_keys(
    args: &Map<String, Value>,
    allowed: &[&str],
) -> std::result::Result<(), ToolError> {
    for key in args.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(ToolError::InvalidParams(format!(
                "Unexpected argument '{key}'."
            )));
        }
    }
    Ok(())
}

fn req_str<'a>(
    args: &'a Map<String, Value>,
    field: &str,
) -> std::result::Result<&'a str, ToolError> {
    match args.get(field) {
        Some(Value::String(s)) if !s.trim().is_empty() => Ok(s.trim()),
        Some(Value::String(_)) => Err(ToolError::InvalidParams(format!(
            "Parameter '{field}' cannot be empty."
        ))),
        Some(_) => Err(ToolError::InvalidParams(format!(
            "Parameter '{field}' must be a string."
        ))),
        None => Err(ToolError::InvalidParams(format!(
            "Missing required string parameter '{field}'."
        ))),
    }
}

fn opt_str<'a>(
    args: &'a Map<String, Value>,
    field: &str,
) -> std::result::Result<Option<&'a str>, ToolError> {
    match args.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(trimmed))
            }
        }
        Some(_) => Err(ToolError::InvalidParams(format!(
            "Parameter '{field}' must be a string."
        ))),
    }
}

fn opt_bool(
    args: &Map<String, Value>,
    field: &str,
) -> std::result::Result<Option<bool>, ToolError> {
    match args.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(ToolError::InvalidParams(format!(
            "Parameter '{field}' must be a boolean."
        ))),
    }
}

fn opt_u64(args: &Map<String, Value>, field: &str) -> std::result::Result<Option<u64>, ToolError> {
    match args.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) if n.is_u64() => Ok(n.as_u64()),
        Some(_) => Err(ToolError::InvalidParams(format!(
            "Parameter '{field}' must be a non-negative integer."
        ))),
    }
}

fn resolve_mcp_output(
    jail: &WorkspaceJail,
    explicit: Option<&str>,
    prefix: &str,
    format: &str,
) -> std::result::Result<PathBuf, ToolError> {
    let ext = file_extension_for_format(format);
    let raw = match explicit {
        Some(p) => p.to_string(),
        None => unique_output_filename(prefix, ext),
    };
    jail.resolve_output_path(&raw)
        .map_err(|e| ToolError::InvalidParams(e.to_string()))
}

fn json_rpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn json_rpc_error(id: Value, code: i32, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::{Engine as _, engine::general_purpose};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn test_state(base_url: String, workspace: PathBuf) -> McpState {
        let cfg = ResolvedConfig {
            api_key: "tp-mcp-test".to_string(),
            api_key_source: "test".to_string(),
            base_url,
            endpoint_source: "test".to_string(),
            config_path: None,
            config_loaded: false,
            default_voice: "冰糖".to_string(),
            default_format: "wav".to_string(),
            tts_model: None,
            asr_model: None,
            timeout_secs: 15,
            max_retries: 0,
            force_http1: false,
        };
        McpState::new(
            cfg,
            McpServerOptions {
                workspace,
                allow_overwrite: false,
            },
        )
        .unwrap()
    }

    #[tokio::test]
    async fn mcp_protocol_validation_lifecycle_and_negotiation() {
        let dir = tempfile::tempdir().unwrap();
        let state = test_state(
            "https://example.invalid/v1".to_string(),
            dir.path().to_path_buf(),
        );

        // Invalid jsonrpc version -> -32600
        let bad = handle_raw_message(r#"{"jsonrpc":"1.0","id":1,"method":"ping"}"#, &state)
            .await
            .unwrap();
        assert_eq!(bad["error"]["code"], -32600);

        // Calling tools/list before initialize -> -32002
        let pre = handle_raw_message(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#, &state)
            .await
            .unwrap();
        assert_eq!(pre["error"]["code"], -32002);

        // Unknown protocol version falls back to LATEST_PROTOCOL_VERSION
        let init = handle_raw_message(
            r#"{"jsonrpc":"2.0","id":3,"method":"initialize","params":{"protocolVersion":"9999-01-01"}}"#,
            &state,
        )
        .await
        .unwrap();
        assert_eq!(init["result"]["protocolVersion"], LATEST_PROTOCOL_VERSION);

        let list = handle_raw_message(r#"{"jsonrpc":"2.0","id":4,"method":"tools/list"}"#, &state)
            .await
            .unwrap();
        assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 6);
    }

    #[tokio::test]
    async fn mcp_sandbox_blocks_traversal_and_overwrite_and_writes_unique_files() {
        let server = MockServer::start().await;
        let b64 = general_purpose::STANDARD.encode(b"RIFF_MCP_AUDIO");
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{
                    "message": { "audio": { "data": b64, "transcript": "Hello MCP" } }
                }]
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let state = test_state(format!("{}/v1", server.uri()), dir.path().to_path_buf());
        let _ = handle_raw_message(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#,
            &state,
        )
        .await;

        // Path traversal rejected with -32602
        let escape = handle_raw_message(
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "mimo_tts",
                    "arguments": { "text": "Hi", "output": "../evil.wav" }
                }
            })
            .to_string(),
            &state,
        )
        .await
        .unwrap();
        assert_eq!(escape["error"]["code"], -32602);

        // Wrong argument type rejected with -32602 (never silently falls back!)
        let wrong_type = handle_raw_message(
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "mimo_tts",
                    "arguments": { "text": "Hi", "output": 12345 }
                }
            })
            .to_string(),
            &state,
        )
        .await
        .unwrap();
        assert_eq!(wrong_type["error"]["code"], -32602);

        // Two default calls create two distinct files without clobbering
        let c1 = handle_raw_message(
            &json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": { "name": "mimo_tts", "arguments": { "text": "One" } }
            })
            .to_string(),
            &state,
        )
        .await
        .unwrap();
        let c2 = handle_raw_message(
            &json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": { "name": "mimo_tts", "arguments": { "text": "Two" } }
            })
            .to_string(),
            &state,
        )
        .await
        .unwrap();
        assert_eq!(c1["result"]["isError"], false);
        assert_eq!(c2["result"]["isError"], false);
        let p1: Value =
            serde_json::from_str(c1["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        let p2: Value =
            serde_json::from_str(c2["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_ne!(p1["output"], p2["output"]);

        // Explicit overwrite attempt on existing file fails cleanly when overwrite=false
        let clobber = handle_raw_message(
            &json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "mimo_tts",
                    "arguments": { "text": "Overwrite?", "output": "fixed.wav" }
                }
            })
            .to_string(),
            &state,
        )
        .await
        .unwrap();
        assert_eq!(clobber["result"]["isError"], false);

        let clobber2 = handle_raw_message(
            &json!({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "mimo_tts",
                    "arguments": { "text": "Overwrite again", "output": "fixed.wav" }
                }
            })
            .to_string(),
            &state,
        )
        .await
        .unwrap();
        assert_eq!(clobber2["result"]["isError"], true);
    }
}
