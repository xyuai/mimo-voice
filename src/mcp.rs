use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use anyhow::{Result, bail};
use serde_json::{Map, Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{Mutex, Notify, Semaphore, mpsc};
use tokio::task::AbortHandle;

use crate::client::{AsrRequest, MiMoClient, TtsRequest};
use crate::config::ResolvedConfig;
use crate::dub::{DubOptions, MCP_MAX_CUES, MCP_MAX_SCRIPT_BYTES, run_batch_dub};
use crate::fs_safe::{
    WorkspaceJail, ensure_distinct_io_paths, unique_dir_name, unique_output_filename,
    write_file_atomic,
};
use crate::models::{
    BUILTIN_VOICES, MODEL_ASR_DEFAULT, MODEL_TTS_DEFAULT, MODEL_TTS_VOICE_CLONE,
    MODEL_TTS_VOICE_DESIGN, SUPPORTED_TTS_FORMATS, combine_instructions, describe_voice_for_log,
    encode_asr_audio, encode_voice_clone_data_uri, file_extension_for_format, infer_tts_model,
    normalize_tts_format,
};
use crate::wav::MixBudget;

const SUPPORTED_PROTOCOL_VERSIONS: &[&str] =
    &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
const LATEST_PROTOCOL_VERSION: &str = "2025-06-18";
const SERVER_INSTRUCTIONS: &str = "Sandboxed Xiaomi MiMo-V2.5 audio server. Call `mimo_voices` first to inspect available built-in voice IDs, models, workspace path, overwrite policy, and whether MIMO_API_KEY is configured. Use `mimo_tts` for single preset-voice clips, `mimo_voice_design` for text-described custom voices, `mimo_voice_clone` to clone a local .mp3/.wav reference sample, `mimo_dub` for multi-line .srt/.txt/.md batch dubbing and WAV timeline mixing, and `mimo_asr` for speech-to-text transcription. All file inputs and outputs are confined to the configured MCP workspace; existing files are never overwritten unless the server was started with `--allow-overwrite` and `overwrite: true` is passed.";
const MAX_STDIO_MESSAGE_BYTES: usize = 2 * 1024 * 1024;
const MAX_CONCURRENT_TOOLS: usize = 4;
const MAX_MCP_GAP_MS: u64 = 60_000;

const LIFECYCLE_UNINITIALIZED: u8 = 0;
const LIFECYCLE_AWAITING_INITIALIZED: u8 = 1;
const LIFECYCLE_READY: u8 = 2;

#[derive(Debug, Clone)]
pub struct McpServerOptions {
    pub workspace: PathBuf,
    pub allow_overwrite: bool,
}

struct InflightEntry {
    token: u64,
    abort: AbortHandle,
}

#[derive(Clone)]
pub struct McpState {
    client: Option<MiMoClient>,
    cfg: Option<ResolvedConfig>,
    jail: WorkspaceJail,
    allow_overwrite_ceiling: bool,
    lifecycle: Arc<AtomicU8>,
    next_task_token: Arc<AtomicU64>,
    inflight: Arc<Mutex<HashMap<String, InflightEntry>>>,
    tool_slots: Arc<Semaphore>,
}

impl McpState {
    pub fn new(cfg: Option<ResolvedConfig>, opts: McpServerOptions) -> Result<Self> {
        let client = cfg.as_ref().map(MiMoClient::from_config).transpose()?;
        let jail = WorkspaceJail::new(opts.workspace)?;
        Ok(Self {
            client,
            cfg,
            jail,
            allow_overwrite_ceiling: opts.allow_overwrite,
            lifecycle: Arc::new(AtomicU8::new(LIFECYCLE_UNINITIALIZED)),
            next_task_token: Arc::new(AtomicU64::new(1)),
            inflight: Arc::new(Mutex::new(HashMap::new())),
            tool_slots: Arc::new(Semaphore::new(MAX_CONCURRENT_TOOLS)),
        })
    }

    fn require_client(&self) -> std::result::Result<(&MiMoClient, &ResolvedConfig), ToolError> {
        match (&self.client, &self.cfg) {
            (Some(client), Some(cfg)) => Ok((client, cfg)),
            _ => Err(ToolError::Execution(anyhow::anyhow!(
                "Missing Xiaomi MiMo API key. Set MIMO_API_KEY (or XIAOMI_MIMO_API_KEY), pass --api-key, or configure ~/.mimo-voice/config.toml before calling cloud audio tools."
            ))),
        }
    }

    fn default_format(&self) -> &str {
        self.cfg
            .as_ref()
            .map(|c| c.default_format.as_str())
            .unwrap_or("wav")
    }

    fn resolve_overwrite(&self, requested: Option<bool>) -> std::result::Result<bool, ToolError> {
        match requested {
            Some(true) if !self.allow_overwrite_ceiling => Err(ToolError::InvalidParams(
                "Overwrite denied: MCP server was started without --allow-overwrite.".to_string(),
            )),
            Some(true) => Ok(true),
            Some(false) => Ok(false),
            None => Ok(self.allow_overwrite_ceiling),
        }
    }
}

enum ToolError {
    InvalidParams(String),
    Execution(anyhow::Error),
}

struct ToolSuccess {
    payload: Value,
    is_error: bool,
}

/// Reads a single newline-delimited UTF-8 message from `reader` with a hard byte cap.
async fn read_bounded_line<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<String>> {
    let mut buf = Vec::new();
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            break;
        }
        if let Some(nl) = available.iter().position(|&b| b == b'\n') {
            if buf.len().saturating_add(nl) > max_bytes {
                reader.consume(nl + 1);
                bail!("Incoming MCP stdio message exceeded {max_bytes} byte limit.");
            }
            buf.extend_from_slice(&available[..nl]);
            reader.consume(nl + 1);
            break;
        } else {
            let len = available.len();
            if buf.len().saturating_add(len) > max_bytes {
                reader.consume(len);
                bail!("Incoming MCP stdio message exceeded {max_bytes} byte limit.");
            }
            buf.extend_from_slice(available);
            reader.consume(len);
        }
    }
    if buf.ends_with(b"\r") {
        buf.pop();
    }
    Ok(Some(String::from_utf8(buf)?))
}

pub async fn serve_stdio(cfg: Option<ResolvedConfig>, opts: McpServerOptions) -> Result<()> {
    let state = Arc::new(McpState::new(cfg, opts)?);
    let stdin = tokio::io::stdin();
    let mut reader = BufReader::new(stdin);

    // Dedicated stdout writer task: single owner guarantees complete NDJSON lines
    // that cannot be torn in half if an individual tool worker is cancelled.
    let (tx, mut rx) = mpsc::channel::<Value>(64);
    let writer_task = tokio::spawn(async move {
        let mut stdout = tokio::io::stdout();
        while let Some(val) = rx.recv().await {
            let Ok(mut serialized) = serde_json::to_string(&val) else {
                continue;
            };
            serialized.push('\n');
            if stdout.write_all(serialized.as_bytes()).await.is_err() {
                break;
            }
            if stdout.flush().await.is_err() {
                break;
            }
        }
    });

    loop {
        let line = match read_bounded_line(&mut reader, MAX_STDIO_MESSAGE_BYTES).await {
            Ok(Some(s)) => s,
            Ok(None) => break,
            Err(err) => {
                let _ = tx
                    .send(json_rpc_error(
                        Value::Null,
                        -32600,
                        &format!("Invalid Request: {err}"),
                    ))
                    .await;
                continue;
            }
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let parsed: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                if tx
                    .send(json_rpc_error(
                        Value::Null,
                        -32700,
                        &format!("Parse error: {err}"),
                    ))
                    .await
                    .is_err()
                {
                    break;
                }
                continue;
            }
        };

        if let Some(resp) = validate_jsonrpc_envelope(&parsed) {
            if tx.send(resp).await.is_err() {
                break;
            }
            continue;
        }

        let method = parsed
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let id = parsed.get("id").cloned();

        // Notifications (no `id`) never emit a response.
        if id.is_none() {
            handle_notification(&method, &parsed, &state).await;
            continue;
        }

        let id = id.unwrap();
        if method == "tools/call" {
            let req_key = id_key(&id);
            let Ok(permit) = Arc::clone(&state.tool_slots).try_acquire_owned() else {
                if tx
                    .send(json_rpc_error(
                        id,
                        -32000,
                        "Server busy: maximum concurrent MCP tool executions reached.",
                    ))
                    .await
                    .is_err()
                {
                    break;
                }
                continue;
            };

            let token = state.next_task_token.fetch_add(1, Ordering::Relaxed);
            let start_gate = Arc::new(Notify::new());
            let gate_wait = Arc::clone(&start_gate);

            {
                let mut map = state.inflight.lock().await;
                if map.contains_key(&req_key) {
                    drop(permit);
                    if tx
                        .send(json_rpc_error(
                            id,
                            -32600,
                            "Invalid Request: duplicate in-flight request id.",
                        ))
                        .await
                        .is_err()
                    {
                        break;
                    }
                    continue;
                }

                let state_clone = Arc::clone(&state);
                let tx_clone = tx.clone();
                let req_key_cleanup = req_key.clone();
                let parsed_clone = parsed;
                let handle = tokio::spawn(async move {
                    let _permit = permit;
                    gate_wait.notified().await;
                    if let Some(resp) = handle_parsed_message(&parsed_clone, &state_clone).await {
                        let _ = tx_clone.send(resp).await;
                    }
                    let mut map = state_clone.inflight.lock().await;
                    if map.get(&req_key_cleanup).is_some_and(|e| e.token == token) {
                        map.remove(&req_key_cleanup);
                    }
                });

                map.insert(
                    req_key,
                    InflightEntry {
                        token,
                        abort: handle.abort_handle(),
                    },
                );
            }
            // Registration is guaranteed committed before the worker executes or cleans up.
            start_gate.notify_one();
        } else if let Some(resp) = handle_parsed_message(&parsed, &state).await
            && tx.send(resp).await.is_err()
        {
            break;
        }
    }

    // Abort all in-flight tasks on EOF and flush writer cleanly.
    let handles: Vec<AbortHandle> = state
        .inflight
        .lock()
        .await
        .drain()
        .map(|(_, e)| e.abort)
        .collect();
    for h in handles {
        h.abort();
    }
    drop(tx);
    let _ = writer_task.await;
    Ok(())
}

async fn handle_notification(method: &str, msg: &Value, state: &McpState) {
    match method {
        "notifications/initialized" => {
            let _ = state.lifecycle.compare_exchange(
                LIFECYCLE_AWAITING_INITIALIZED,
                LIFECYCLE_READY,
                Ordering::SeqCst,
                Ordering::SeqCst,
            );
        }
        "notifications/cancelled" => {
            if let Some(req_id) = msg.get("params").and_then(|p| p.get("requestId")) {
                let key = id_key(req_id);
                if let Some(entry) = state.inflight.lock().await.remove(&key) {
                    entry.abort.abort();
                }
            }
        }
        _ => {}
    }
}

fn id_key(id: &Value) -> String {
    serde_json::to_string(id).unwrap_or_default()
}

fn is_valid_jsonrpc_id(id: &Value) -> bool {
    match id {
        Value::String(_) => true,
        Value::Number(n) => n.is_i64() || n.is_u64(),
        _ => false,
    }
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
        .filter(|v| is_valid_jsonrpc_id(v))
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
        && !is_valid_jsonrpc_id(id)
    {
        return Some(json_rpc_error(
            Value::Null,
            -32600,
            "Invalid Request: `id` must be an integer or string",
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
    let method = parsed
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if parsed.get("id").is_none() {
        handle_notification(method, &parsed, state).await;
        return None;
    }
    handle_parsed_message(&parsed, state).await
}

async fn handle_parsed_message(msg: &Value, state: &McpState) -> Option<Value> {
    let method = msg
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let id = msg.get("id")?.clone();

    match method {
        "initialize" => {
            let current = state.lifecycle.load(Ordering::SeqCst);
            if current != LIFECYCLE_UNINITIALIZED {
                return Some(json_rpc_error(id, -32600, "Server already initialized."));
            }
            if let Some(params) = msg.get("params")
                && !params.is_object()
            {
                return Some(json_rpc_error(
                    id,
                    -32602,
                    "Invalid params: `initialize` params must be an object.",
                ));
            }
            let requested = msg
                .get("params")
                .and_then(|p| p.get("protocolVersion"))
                .and_then(Value::as_str);
            let negotiated = match requested {
                Some(v) if SUPPORTED_PROTOCOL_VERSIONS.contains(&v) => v,
                _ => LATEST_PROTOCOL_VERSION,
            };
            state
                .lifecycle
                .store(LIFECYCLE_AWAITING_INITIALIZED, Ordering::SeqCst);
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
                    },
                    "instructions": SERVER_INSTRUCTIONS
                }),
            ))
        }
        "ping" => Some(json_rpc_ok(id, json!({}))),
        "tools/list" => {
            if state.lifecycle.load(Ordering::SeqCst) != LIFECYCLE_READY {
                return Some(json_rpc_error(
                    id,
                    -32002,
                    "Server not ready: complete `initialize` followed by `notifications/initialized` first.",
                ));
            }
            Some(json_rpc_ok(id, json!({ "tools": tool_definitions() })))
        }
        "tools/call" => {
            if state.lifecycle.load(Ordering::SeqCst) != LIFECYCLE_READY {
                return Some(json_rpc_error(
                    id,
                    -32002,
                    "Server not ready: complete `initialize` followed by `notifications/initialized` first.",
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
                Ok(success) => {
                    let text = serde_json::to_string_pretty(&success.payload)
                        .unwrap_or_else(|_| "{}".to_string());
                    Some(json_rpc_ok(
                        id,
                        json!({
                            "content": [{ "type": "text", "text": text }],
                            "structuredContent": success.payload,
                            "isError": success.is_error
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
            "title": "MiMo Text-to-Speech (Built-in Voices)",
            "description": "Synthesize a single utterance with Xiaomi MiMo-V2.5 built-in voices and write audio inside the MCP workspace (requires MIMO_API_KEY). Use this for preset-voice synthesis after checking `mimo_voices`; use `mimo_voice_design` to invent a voice from text, `mimo_voice_clone` to match an audio sample, or `mimo_dub` for multi-line scripts. Fails instead of overwriting existing files unless started with `--allow-overwrite` and `overwrite: true`.",
            "annotations": {
                "title": "MiMo Text-to-Speech (Built-in Voices)",
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": false,
                "openWorldHint": true
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Non-empty spoken text to synthesize into audio."
                    },
                    "output": {
                        "type": "string",
                        "description": "Relative or workspace-scoped output file path (default: auto-generated unique filename `mimo_tts_<timestamp>_<seq>.<ext>` inside the MCP workspace)."
                    },
                    "voice": {
                        "type": "string",
                        "default": "mimo_default",
                        "description": "Built-in voice ID from `mimo_voices` (e.g., `mimo_default`, `冰糖`, `茉莉`, `苏打`, `白桦`, `Mia`, `Chloe`, `Milo`, `Dean`). Defaults to server config `default_voice` (`mimo_default`)."
                    },
                    "instruction": {
                        "type": "string",
                        "description": "Optional speaking style, emotion, pace, dialect, or singing instruction applied to the utterance."
                    },
                    "format": {
                        "type": "string",
                        "enum": SUPPORTED_TTS_FORMATS,
                        "default": "wav",
                        "description": "Output audio format: `wav` (default), `mp3`, or `pcm16` (recommended when `stream: true`)."
                    },
                    "stream": {
                        "type": "boolean",
                        "default": false,
                        "description": "When `true`, consume Server-Sent Events (SSE) audio chunks from the upstream API before writing the assembled file; defaults to `false`."
                    },
                    "overwrite": {
                        "type": "boolean",
                        "default": false,
                        "description": "Allow replacing an existing file at `output`. Rejected with JSON-RPC `-32602` unless the server was launched with `--allow-overwrite`."
                    },
                    "model": {
                        "type": "string",
                        "default": MODEL_TTS_DEFAULT,
                        "description": "Optional TTS model ID override (defaults to `mimo-v2.5-tts` or config `tts_model`)."
                    }
                },
                "required": ["text"]
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "ok": { "type": "boolean", "description": "True when synthesis and file write succeeded." },
                    "model": { "type": "string", "description": "Resolved MiMo TTS model used." },
                    "voice": { "type": "string", "description": "Built-in voice identifier used." },
                    "format": { "type": "string", "description": "Audio format written (`wav`, `mp3`, or `pcm16`)." },
                    "output": { "type": "string", "description": "Resolved absolute path of the written audio file inside the MCP workspace." },
                    "bytes": { "type": "integer", "description": "Size of the written audio file in bytes." },
                    "streamed_chunks": { "type": "integer", "description": "Number of SSE audio chunks received (`0` for non-streaming calls)." },
                    "transcript": { "type": ["string", "null"], "description": "Optional model transcript returned alongside audio, or null." }
                },
                "required": ["ok", "model", "voice", "format", "output", "bytes", "streamed_chunks", "transcript"]
            }
        }),
        json!({
            "name": "mimo_voice_design",
            "title": "MiMo Voice Design & Synthesis",
            "description": "Design a custom voice from a natural-language `voice_prompt` and immediately synthesize `text` into an audio file inside the MCP workspace via `mimo-v2.5-tts-voicedesign` (requires MIMO_API_KEY; ephemeral per call, does not save a reusable voice ID in `mimo_voices`). Use when you want an original voice without a reference clip; use `mimo_tts` for built-in voices or `mimo_voice_clone` to clone a local audio sample.",
            "annotations": {
                "title": "MiMo Voice Design & Synthesis",
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": false,
                "openWorldHint": true
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Non-empty spoken text to synthesize using the newly designed custom voice."
                    },
                    "voice_prompt": {
                        "type": "string",
                        "description": "Natural-language description of the desired speaker persona, timbre, age, gender, and tone (e.g., `Warm calm female narrator with clear articulation`)."
                    },
                    "instruction": {
                        "type": "string",
                        "description": "Optional per-utterance delivery instruction (emotion, speed, emphasis) combined with `voice_prompt`."
                    },
                    "output": {
                        "type": "string",
                        "description": "Workspace-scoped output audio path (default: auto-generated unique `mimo_design_<timestamp>_<seq>.<ext>`)."
                    },
                    "format": {
                        "type": "string",
                        "enum": SUPPORTED_TTS_FORMATS,
                        "default": "wav",
                        "description": "Output audio format: `wav` (default), `mp3`, or `pcm16`."
                    },
                    "overwrite": {
                        "type": "boolean",
                        "default": false,
                        "description": "Allow replacing an existing file at `output`. Rejected unless the server was started with `--allow-overwrite`."
                    },
                    "model": {
                        "type": "string",
                        "default": MODEL_TTS_VOICE_DESIGN,
                        "description": "Optional voice-design model override (defaults to `mimo-v2.5-tts-voicedesign`)."
                    }
                },
                "required": ["text", "voice_prompt"]
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "ok": { "type": "boolean", "description": "True when synthesis and file write succeeded." },
                    "model": { "type": "string", "description": "Resolved MiMo voice-design model used." },
                    "format": { "type": "string", "description": "Audio format written (`wav`, `mp3`, or `pcm16`)." },
                    "output": { "type": "string", "description": "Resolved absolute path of the generated audio file inside the MCP workspace." },
                    "bytes": { "type": "integer", "description": "Size of the generated audio file in bytes." },
                    "transcript": { "type": ["string", "null"], "description": "Optional model transcript returned alongside audio, or null." }
                },
                "required": ["ok", "model", "format", "output", "bytes", "transcript"]
            }
        }),
        json!({
            "name": "mimo_voice_clone",
            "title": "MiMo Voice Clone & Synthesis",
            "description": "Clone a speaker's voice from a local `.mp3` or `.wav` sample (`<= 7.5 MB` raw) inside the MCP workspace and immediately synthesize `text` into a new audio file via `mimo-v2.5-tts-voiceclone` (requires MIMO_API_KEY; uploads sample to Xiaomi MiMo cloud API; ephemeral per call and does not register a persistent voice in `mimo_voices`). Use when you have an authorized reference clip; use `mimo_tts` for built-in voices or `mimo_voice_design` for text-described voices.",
            "annotations": {
                "title": "MiMo Voice Clone & Synthesis",
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": false,
                "openWorldHint": true
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Non-empty spoken text to synthesize in the cloned speaker's voice."
                    },
                    "sample_path": {
                        "type": "string",
                        "description": "Path to an existing `.mp3` or `.wav` reference audio file inside the MCP workspace (`<= 7.5 MB` raw / `<= 10 MiB` base64; symlinks rejected)."
                    },
                    "instruction": {
                        "type": "string",
                        "description": "Optional speaking style, emotion, or pacing instruction for the synthesized utterance."
                    },
                    "output": {
                        "type": "string",
                        "description": "Workspace-scoped output audio path distinct from `sample_path` (default: unique `mimo_clone_<timestamp>_<seq>.<ext>`)."
                    },
                    "format": {
                        "type": "string",
                        "enum": SUPPORTED_TTS_FORMATS,
                        "default": "wav",
                        "description": "Output audio format: `wav` (default), `mp3`, or `pcm16`."
                    },
                    "overwrite": {
                        "type": "boolean",
                        "default": false,
                        "description": "Allow replacing an existing file at `output`. Rejected unless the server was started with `--allow-overwrite`."
                    },
                    "model": {
                        "type": "string",
                        "default": MODEL_TTS_VOICE_CLONE,
                        "description": "Optional voice-clone model override (defaults to `mimo-v2.5-tts-voiceclone`)."
                    }
                },
                "required": ["text", "sample_path"]
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "ok": { "type": "boolean", "description": "True when cloning synthesis and file write succeeded." },
                    "model": { "type": "string", "description": "Resolved MiMo voice-clone model used." },
                    "sample": { "type": "string", "description": "Resolved path of the workspace reference audio file." },
                    "format": { "type": "string", "description": "Audio format written (`wav`, `mp3`, or `pcm16`)." },
                    "output": { "type": "string", "description": "Resolved absolute path of the generated audio file inside the MCP workspace." },
                    "bytes": { "type": "integer", "description": "Size of the generated audio file in bytes." },
                    "transcript": { "type": ["string", "null"], "description": "Optional model transcript returned alongside audio, or null." }
                },
                "required": ["ok", "model", "sample", "format", "output", "bytes", "transcript"]
            }
        }),
        json!({
            "name": "mimo_asr",
            "title": "MiMo Audio Transcription (ASR)",
            "description": "Transcribe a local audio file (`.mp3`, `.wav`, `.flac`, `.ogg`, `.opus`, `.m4a`, `.mp4`, or `.webm`, `<= 25 MiB`) inside the MCP workspace into plain text via Xiaomi `mimo-v2.5-asr` (requires MIMO_API_KEY; uploads audio to Xiaomi MiMo cloud API; read-only locally, writes no files). Use for speech-to-text; use `mimo_tts` or `mimo_dub` for text-to-speech. Returns JSON containing plain transcript `text` without timestamps.",
            "annotations": {
                "title": "MiMo Audio Transcription (ASR)",
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": true
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "audio_path": {
                        "type": "string",
                        "description": "Path to an existing audio file inside the MCP workspace (`.mp3`, `.wav`, `.flac`, `.ogg`, `.opus`, `.m4a`, `.mp4`, or `.webm`; max 25 MiB; symlinks rejected)."
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Optional context or vocabulary hint (e.g., proper nouns, technical terms, or expected language) to guide transcription accuracy."
                    },
                    "model": {
                        "type": "string",
                        "default": MODEL_ASR_DEFAULT,
                        "description": "Optional ASR model override (defaults to `mimo-v2.5-asr` or config `asr_model`)."
                    }
                },
                "required": ["audio_path"]
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "ok": { "type": "boolean", "description": "True when transcription succeeded." },
                    "model": { "type": "string", "description": "Resolved MiMo ASR model used." },
                    "format": { "type": "string", "description": "Detected input audio format sent to the API." },
                    "input_bytes": { "type": "integer", "description": "Raw size of the uploaded audio file in bytes." },
                    "text": { "type": "string", "description": "Plain-text transcript (no per-word timestamps)." }
                },
                "required": ["ok", "model", "format", "input_bytes", "text"]
            }
        }),
        json!({
            "name": "mimo_dub",
            "title": "MiMo Batch Script Dubbing & WAV Mixing",
            "description": "Batch-dub a multi-line `.srt`, `.txt`, or `.md` script (`<= 256 KiB`, `<= 100` cues) inside the MCP workspace into numbered audio clips, a SHA-256 `manifest.json`, and an optional pure-Rust timeline-mixed master WAV (`mix_output`; requires MIMO_API_KEY). Use instead of repeated `mimo_tts` calls for subtitles or multi-speaker dialogues; split scripts larger than 100 cues or 256 KiB first. Writes files inside `out_dir` and returns a concise JSON summary without echoing full script text.",
            "annotations": {
                "title": "MiMo Batch Script Dubbing & WAV Mixing",
                "readOnlyHint": false,
                "destructiveHint": false,
                "idempotentHint": false,
                "openWorldHint": true
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "script_path": {
                        "type": "string",
                        "description": "Path to an existing `.srt`, `.txt`, or `.md` script inside the MCP workspace (`<= 256 KiB`, `<= 100` cues; supports `[Voice | instruction] line` tags)."
                    },
                    "out_dir": {
                        "type": "string",
                        "description": "Output directory inside the MCP workspace for numbered clips and `manifest.json` (default: unique `mimo_dub_<timestamp>_<seq>`)."
                    },
                    "mix_output": {
                        "type": "string",
                        "description": "Optional workspace-scoped master `.wav` path to assemble all generated WAV clips onto a bounded pure-Rust timeline (requires `format: \"wav\"`)."
                    },
                    "voice": {
                        "type": "string",
                        "default": "mimo_default",
                        "description": "Fallback built-in voice ID from `mimo_voices` for cues that do not specify an inline `[Voice]` tag."
                    },
                    "instruction": {
                        "type": "string",
                        "description": "Optional fallback delivery/style instruction for cues without an inline `[Voice | instruction]` tag."
                    },
                    "format": {
                        "type": "string",
                        "enum": SUPPORTED_TTS_FORMATS,
                        "default": "wav",
                        "description": "Per-clip audio format: `wav` (default; required when `mix_output` is set), `mp3`, or `pcm16`."
                    },
                    "jobs": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 8,
                        "default": 2,
                        "description": "Maximum concurrent TTS synthesis requests (`1` to `8`, default `2`)."
                    },
                    "resume": {
                        "type": "boolean",
                        "default": true,
                        "description": "When `true` (default), reuse existing clips in `out_dir` whose SHA-256 cue fingerprint matches `manifest.json`."
                    },
                    "overwrite": {
                        "type": "boolean",
                        "default": false,
                        "description": "Allow overwriting existing non-resumed clip files or `mix_output`. Rejected unless the server was started with `--allow-overwrite`."
                    },
                    "gap_ms": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 60000,
                        "default": 250,
                        "description": "Silence gap in milliseconds inserted between sequential non-SRT cues when mixing (`0` to `60000`, default `250`)."
                    },
                    "model": {
                        "type": "string",
                        "default": MODEL_TTS_DEFAULT,
                        "description": "Optional TTS model ID override for batch cues (defaults to `mimo-v2.5-tts` or config `tts_model`)."
                    }
                },
                "required": ["script_path"]
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "ok": { "type": "boolean", "description": "True when all cues succeeded and any requested WAV mix succeeded." },
                    "out_dir": { "type": "string", "description": "Resolved output directory containing clips and `manifest.json`." },
                    "manifest_path": { "type": "string", "description": "Path to the written `manifest.json` inside `out_dir`." },
                    "total_cues": { "type": "integer", "description": "Total parsed cues in the script." },
                    "generated": { "type": "integer", "description": "Number of cues freshly synthesized in this run." },
                    "skipped": { "type": "integer", "description": "Number of cues reused via SHA-256 `--resume`." },
                    "failed": { "type": "integer", "description": "Number of cues that failed synthesis." },
                    "mix_status": { "type": "string", "description": "Master timeline mix status (`not_requested`, `mixed`, or `failed`)." },
                    "mix_error": { "type": ["string", "null"], "description": "Error message if mixing failed, otherwise null." },
                    "mixed": { "type": ["object", "null"], "description": "Master WAV metadata (`output`, `total_duration_ms`, `sample_rate`, `channels`, `bytes`, `clipped_samples`, `overflow_cues`) when mixed, otherwise null." },
                    "failed_samples": {
                        "type": "array",
                        "description": "Up to 5 sample cue failure records (`index`, `error`).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "index": { "type": "integer" },
                                "error": { "type": ["string", "null"] }
                            }
                        }
                    }
                },
                "required": ["ok", "out_dir", "manifest_path", "total_cues", "generated", "skipped", "failed", "mix_status", "mix_error", "mixed", "failed_samples"]
            }
        }),
        json!({
            "name": "mimo_voices",
            "title": "List MiMo Voices, Models & Workspace State",
            "description": "Inspect live MCP workspace path, overwrite policy, API key readiness (`api_key_configured`), active endpoint, supported MiMo-V2.5 model IDs, and all built-in voice IDs (read-only, zero parameters, no network call or API key required). Call this discovery tool first before `mimo_tts`, `mimo_dub`, `mimo_voice_design`, `mimo_voice_clone`, or `mimo_asr` to pick valid voice IDs and verify server readiness.",
            "annotations": {
                "title": "List MiMo Voices, Models & Workspace State",
                "readOnlyHint": true,
                "destructiveHint": false,
                "idempotentHint": true,
                "openWorldHint": false
            },
            "inputSchema": {
                "type": "object",
                "additionalProperties": false,
                "properties": {}
            },
            "outputSchema": {
                "type": "object",
                "properties": {
                    "workspace": { "type": "string", "description": "Canonical root directory confining all MCP file reads and writes." },
                    "allow_overwrite": { "type": "boolean", "description": "Whether the server was started with `--allow-overwrite`." },
                    "api_key_configured": { "type": "boolean", "description": "Whether a Xiaomi MiMo API key is currently configured for cloud audio tools." },
                    "base_url": { "type": ["string", "null"], "description": "Active Xiaomi MiMo API base URL, or null when no API key is configured." },
                    "models": {
                        "type": "object",
                        "description": "Default Xiaomi MiMo-V2.5 model identifiers.",
                        "properties": {
                            "tts": { "type": "string" },
                            "voice_design": { "type": "string" },
                            "voice_clone": { "type": "string" },
                            "asr": { "type": "string" }
                        },
                        "required": ["tts", "voice_design", "voice_clone", "asr"]
                    },
                    "voices": {
                        "type": "array",
                        "description": "Built-in voice presets usable in `mimo_tts` and `mimo_dub`.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": { "type": "string" },
                                "lang": { "type": "string" },
                                "style": { "type": "string" }
                            },
                            "required": ["id", "lang", "style"]
                        }
                    }
                },
                "required": ["workspace", "allow_overwrite", "api_key_configured", "base_url", "models", "voices"]
            }
        }),
    ]
}

async fn dispatch_tool(
    name: &str,
    args: &Map<String, Value>,
    state: &McpState,
) -> std::result::Result<ToolSuccess, ToolError> {
    match name {
        "mimo_voices" => {
            reject_unknown_keys(args, &[])?;
            let voices: Vec<_> = BUILTIN_VOICES
                .iter()
                .map(|v| json!({ "id": v.id, "lang": v.lang, "style": v.style }))
                .collect();
            Ok(ToolSuccess {
                payload: json!({
                    "workspace": state.jail.root().display().to_string(),
                    "allow_overwrite": state.allow_overwrite_ceiling,
                    "api_key_configured": state.client.is_some(),
                    "base_url": state.client.as_ref().map(|c| c.base_url()),
                    "models": {
                        "tts": MODEL_TTS_DEFAULT,
                        "voice_design": MODEL_TTS_VOICE_DESIGN,
                        "voice_clone": MODEL_TTS_VOICE_CLONE,
                        "asr": MODEL_ASR_DEFAULT,
                    },
                    "voices": voices,
                }),
                is_error: false,
            })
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
            let format_raw = opt_str(args, "format")?.unwrap_or(state.default_format());
            let format = normalize_tts_format(format_raw)
                .map_err(|e| ToolError::InvalidParams(e.to_string()))?;
            let output =
                resolve_mcp_output(&state.jail, opt_str(args, "output")?, "mimo_tts", &format)?;
            let overwrite = state.resolve_overwrite(opt_bool(args, "overwrite")?)?;
            let voice_arg = opt_str(args, "voice")?;
            let model_arg = opt_str(args, "model")?;
            let instruction = opt_str(args, "instruction")?.map(str::to_string);
            let stream = opt_bool(args, "stream")?.unwrap_or(false);

            let (client, cfg) = state.require_client()?;
            let voice = voice_arg
                .map(str::to_string)
                .unwrap_or_else(|| cfg.default_voice.clone());
            let model = infer_tts_model(model_arg.or(cfg.tts_model.as_deref()), false, false);

            let resp = client
                .synthesize(TtsRequest {
                    model,
                    text: text.to_string(),
                    instruction,
                    voice: Some(voice),
                    audio_format: format,
                    stream,
                })
                .await
                .map_err(ToolError::Execution)?;

            write_file_atomic(&output, &resp.audio_bytes, overwrite)
                .await
                .map_err(ToolError::Execution)?;
            Ok(ToolSuccess {
                payload: json!({
                    "ok": true,
                    "model": resp.model,
                    "voice": describe_voice_for_log(resp.voice.as_deref()),
                    "format": resp.audio_format,
                    "output": output.display().to_string(),
                    "bytes": resp.audio_bytes.len(),
                    "streamed_chunks": resp.streamed_chunks,
                    "transcript": resp.transcript,
                }),
                is_error: false,
            })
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
            let format_raw = opt_str(args, "format")?.unwrap_or(state.default_format());
            let format = normalize_tts_format(format_raw)
                .map_err(|e| ToolError::InvalidParams(e.to_string()))?;
            let output = resolve_mcp_output(
                &state.jail,
                opt_str(args, "output")?,
                "mimo_design",
                &format,
            )?;
            let overwrite = state.resolve_overwrite(opt_bool(args, "overwrite")?)?;
            let model = infer_tts_model(opt_str(args, "model")?, false, true);
            let instruction =
                combine_instructions(Some(voice_prompt), opt_str(args, "instruction")?);

            let (client, _) = state.require_client()?;
            let resp = client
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
            Ok(ToolSuccess {
                payload: json!({
                    "ok": true,
                    "model": resp.model,
                    "format": resp.audio_format,
                    "output": output.display().to_string(),
                    "bytes": resp.audio_bytes.len(),
                    "transcript": resp.transcript,
                }),
                is_error: false,
            })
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
            let format_raw = opt_str(args, "format")?.unwrap_or(state.default_format());
            let format = normalize_tts_format(format_raw)
                .map_err(|e| ToolError::InvalidParams(e.to_string()))?;
            let output =
                resolve_mcp_output(&state.jail, opt_str(args, "output")?, "mimo_clone", &format)?;
            ensure_distinct_io_paths(&sample_path, &output)
                .map_err(|e| ToolError::InvalidParams(e.to_string()))?;
            let overwrite = state.resolve_overwrite(opt_bool(args, "overwrite")?)?;
            let model = infer_tts_model(opt_str(args, "model")?, true, false);
            let instruction = opt_str(args, "instruction")?.map(str::to_string);

            let (client, _) = state.require_client()?;
            let data_uri = encode_voice_clone_data_uri(&sample_path)
                .await
                .map_err(ToolError::Execution)?;

            let resp = client
                .synthesize(TtsRequest {
                    model,
                    text: text.to_string(),
                    instruction,
                    voice: Some(data_uri),
                    audio_format: format,
                    stream: false,
                })
                .await
                .map_err(ToolError::Execution)?;

            write_file_atomic(&output, &resp.audio_bytes, overwrite)
                .await
                .map_err(ToolError::Execution)?;
            Ok(ToolSuccess {
                payload: json!({
                    "ok": true,
                    "model": resp.model,
                    "sample": sample_path.display().to_string(),
                    "format": resp.audio_format,
                    "output": output.display().to_string(),
                    "bytes": resp.audio_bytes.len(),
                    "transcript": resp.transcript,
                }),
                is_error: false,
            })
        }
        "mimo_asr" => {
            reject_unknown_keys(args, &["audio_path", "prompt", "model"])?;
            let audio_raw = req_str(args, "audio_path")?;
            let audio_path = state
                .jail
                .resolve_existing_file(audio_raw)
                .map_err(|e| ToolError::InvalidParams(e.to_string()))?;
            let model_arg = opt_str(args, "model")?;
            let prompt = opt_str(args, "prompt")?.map(str::to_string);

            let (client, cfg) = state.require_client()?;
            let model = model_arg
                .map(str::to_string)
                .or_else(|| cfg.asr_model.clone())
                .unwrap_or_else(|| MODEL_ASR_DEFAULT.to_string());
            let audio = encode_asr_audio(&audio_path)
                .await
                .map_err(ToolError::Execution)?;

            let resp = client
                .transcribe(AsrRequest {
                    model,
                    audio,
                    prompt,
                })
                .await
                .map_err(ToolError::Execution)?;

            Ok(ToolSuccess {
                payload: json!({
                    "ok": true,
                    "model": resp.model,
                    "format": resp.format,
                    "input_bytes": resp.input_bytes,
                    "text": resp.text,
                }),
                is_error: false,
            })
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
                    "overwrite",
                    "gap_ms",
                    "model",
                ],
            )?;
            let script_raw = req_str(args, "script_path")?;
            let script_path = state
                .jail
                .resolve_existing_file(script_raw)
                .map_err(|e| ToolError::InvalidParams(e.to_string()))?;

            let out_dir_raw = match opt_str(args, "out_dir")? {
                Some(d) => d.to_string(),
                None => unique_dir_name("mimo_dub"),
            };
            let out_dir = state
                .jail
                .resolve_output_path(&out_dir_raw)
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

            let format_raw = opt_str(args, "format")?.unwrap_or(state.default_format());
            let format = normalize_tts_format(format_raw)
                .map_err(|e| ToolError::InvalidParams(e.to_string()))?;
            let jobs_u64 = opt_u64(args, "jobs")?.unwrap_or(2);
            if !(1..=8).contains(&jobs_u64) {
                return Err(ToolError::InvalidParams(
                    "Parameter 'jobs' must be an integer between 1 and 8.".to_string(),
                ));
            }
            let gap_ms = opt_u64(args, "gap_ms")?.unwrap_or(250);
            if gap_ms > MAX_MCP_GAP_MS {
                return Err(ToolError::InvalidParams(format!(
                    "Parameter 'gap_ms' exceeds maximum allowed value ({MAX_MCP_GAP_MS} ms)."
                )));
            }
            let resume = opt_bool(args, "resume")?.unwrap_or(true);
            let overwrite = state.resolve_overwrite(opt_bool(args, "overwrite")?)?;
            let model_arg = opt_str(args, "model")?;
            let voice_arg = opt_str(args, "voice")?;
            let default_instruction = opt_str(args, "instruction")?.map(str::to_string);

            let (client, cfg) = state.require_client()?;
            let model = model_arg
                .map(str::to_string)
                .or_else(|| cfg.tts_model.clone())
                .unwrap_or_else(|| MODEL_TTS_DEFAULT.to_string());
            let voice = voice_arg
                .map(str::to_string)
                .unwrap_or_else(|| cfg.default_voice.clone());

            let manifest = run_batch_dub(
                client,
                DubOptions {
                    input_path: script_path,
                    output_dir: out_dir.clone(),
                    model,
                    default_voice: voice,
                    default_instruction,
                    format,
                    jobs: jobs_u64 as usize,
                    resume,
                    dry_run: false,
                    allow_overwrite: overwrite,
                    max_script_bytes: MCP_MAX_SCRIPT_BYTES,
                    max_cues: MCP_MAX_CUES,
                    mix_output,
                    mix_budget: MixBudget::mcp_default(),
                    gap_ms,
                },
            )
            .await
            .map_err(ToolError::Execution)?;

            let has_error = manifest.failed > 0 || manifest.mix_status == "failed";
            let failed_samples: Vec<_> = manifest
                .clips
                .iter()
                .filter(|c| c.status == "failed")
                .take(5)
                .map(|c| json!({ "index": c.index, "error": c.error }))
                .collect();

            // Return a concise structured summary + manifest_path (avoid echoing full script text).
            Ok(ToolSuccess {
                payload: json!({
                    "ok": !has_error,
                    "out_dir": out_dir.display().to_string(),
                    "manifest_path": out_dir.join("manifest.json").display().to_string(),
                    "total_cues": manifest.total_cues,
                    "generated": manifest.generated,
                    "skipped": manifest.skipped,
                    "failed": manifest.failed,
                    "mix_status": manifest.mix_status,
                    "mix_error": manifest.mix_error,
                    "mixed": manifest.mixed,
                    "failed_samples": failed_samples,
                }),
                is_error: has_error,
            })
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
        None => Ok(None),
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
        None => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(ToolError::InvalidParams(format!(
            "Parameter '{field}' must be a boolean."
        ))),
    }
}

fn opt_u64(args: &Map<String, Value>, field: &str) -> std::result::Result<Option<u64>, ToolError> {
    match args.get(field) {
        None => Ok(None),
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

    fn test_state(base_url: String, workspace: PathBuf, allow_overwrite: bool) -> McpState {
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
            Some(cfg),
            McpServerOptions {
                workspace,
                allow_overwrite,
            },
        )
        .unwrap()
    }

    async fn handshake(state: &McpState) {
        let init = handle_raw_message(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#,
            state,
        )
        .await
        .unwrap();
        assert_eq!(init["result"]["protocolVersion"], "2025-03-26");
        let notif = handle_raw_message(
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            state,
        )
        .await;
        assert!(notif.is_none());
    }

    #[tokio::test]
    async fn mcp_enforces_two_stage_lifecycle_and_strict_ids() {
        let dir = tempfile::tempdir().unwrap();
        let state = test_state(
            "https://example.invalid/v1".to_string(),
            dir.path().to_path_buf(),
            false,
        );

        // Float ID rejected with -32600
        let float_id = handle_raw_message(r#"{"jsonrpc":"2.0","id":1.5,"method":"ping"}"#, &state)
            .await
            .unwrap();
        assert_eq!(float_id["error"]["code"], -32600);

        // tools/list rejected before initialize
        let pre = handle_raw_message(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#, &state)
            .await
            .unwrap();
        assert_eq!(pre["error"]["code"], -32002);

        // Initialize transitions to AwaitingInitialized (still rejects tools/list until notifications/initialized!)
        let init = handle_raw_message(
            r#"{"jsonrpc":"2.0","id":3,"method":"initialize","params":{"protocolVersion":"9999-01-01"}}"#,
            &state,
        )
        .await
        .unwrap();
        assert_eq!(init["result"]["protocolVersion"], LATEST_PROTOCOL_VERSION);

        let mid = handle_raw_message(r#"{"jsonrpc":"2.0","id":4,"method":"tools/list"}"#, &state)
            .await
            .unwrap();
        assert_eq!(mid["error"]["code"], -32002);

        // After notifications/initialized -> Ready
        assert!(
            handle_raw_message(
                r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
                &state
            )
            .await
            .is_none()
        );
        let list = handle_raw_message(r#"{"jsonrpc":"2.0","id":5,"method":"tools/list"}"#, &state)
            .await
            .unwrap();
        assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 6);
    }

    #[tokio::test]
    async fn mcp_enforces_overwrite_ceiling_and_mimo_dub_error_flag() {
        let server = MockServer::start().await;
        let b64 = general_purpose::STANDARD.encode(b"RIFF_MCP_AUDIO");
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{
                    "finish_reason": "stop",
                    "message": { "audio": { "data": b64 } }
                }]
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let state = test_state(
            format!("{}/v1", server.uri()),
            dir.path().to_path_buf(),
            false,
        );
        handshake(&state).await;

        // Server ceiling is allow_overwrite=false -> overwrite:true MUST be rejected with -32602!
        let denied = handle_raw_message(
            &json!({
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "mimo_tts",
                    "arguments": { "text": "Hi", "overwrite": true }
                }
            })
            .to_string(),
            &state,
        )
        .await
        .unwrap();
        assert_eq!(denied["error"]["code"], -32602);

        // mimo_dub with failing upstream (bad WAV bytes) MUST return isError: true
        let script = dir.path().join("lines.txt");
        tokio::fs::write(&script, "[冰糖] 你好\n").await.unwrap();
        let dub_resp = handle_raw_message(
            &json!({
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {
                    "name": "mimo_dub",
                    "arguments": { "script_path": "lines.txt" }
                }
            })
            .to_string(),
            &state,
        )
        .await
        .unwrap();
        assert_eq!(dub_resp["result"]["isError"], true);
        let summary: Value =
            serde_json::from_str(dub_resp["result"]["content"][0]["text"].as_str().unwrap())
                .unwrap();
        assert_eq!(summary["failed"], 1);
        assert!(summary.get("clips").is_none()); // Does not echo full script text
    }

    #[tokio::test]
    async fn mcp_supports_keyless_inspection_and_errors_cleanly_on_cloud_tools() {
        let dir = tempfile::tempdir().unwrap();
        let state = McpState::new(
            None,
            McpServerOptions {
                workspace: dir.path().to_path_buf(),
                allow_overwrite: false,
            },
        )
        .unwrap();
        handshake(&state).await;

        let list = handle_raw_message(r#"{"jsonrpc":"2.0","id":20,"method":"tools/list"}"#, &state)
            .await
            .unwrap();
        assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 6);

        let voices = handle_raw_message(
            r#"{"jsonrpc":"2.0","id":21,"method":"tools/call","params":{"name":"mimo_voices","arguments":{}}}"#,
            &state,
        )
        .await
        .unwrap();
        assert_eq!(voices["result"]["isError"], false);
        assert_eq!(
            voices["result"]["structuredContent"]["api_key_configured"],
            false
        );
        let body: Value =
            serde_json::from_str(voices["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(body["api_key_configured"], false);
        assert!(body["base_url"].is_null());

        // Invalid params still return -32602 even when no API key is configured.
        let invalid = handle_raw_message(
            r#"{"jsonrpc":"2.0","id":22,"method":"tools/call","params":{"name":"mimo_tts","arguments":{"text":"Hi","overwrite":true}}}"#,
            &state,
        )
        .await
        .unwrap();
        assert_eq!(invalid["error"]["code"], -32602);

        // Valid cloud tool call without an API key returns isError: true with a clear setup hint.
        let missing_key = handle_raw_message(
            r#"{"jsonrpc":"2.0","id":23,"method":"tools/call","params":{"name":"mimo_tts","arguments":{"text":"Hi"}}}"#,
            &state,
        )
        .await
        .unwrap();
        assert_eq!(missing_key["result"]["isError"], true);
        let err_text = missing_key["result"]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(err_text.contains("MIMO_API_KEY"));
    }

    #[test]
    fn mcp_tool_definitions_have_complete_annotations_params_and_output_schemas() {
        let defs = tool_definitions();
        assert_eq!(defs.len(), 6);
        for tool in defs {
            let name = tool["name"].as_str().expect("tool name");
            assert!(
                tool["description"].as_str().is_some_and(|s| s.len() >= 40),
                "{name} must have descriptive summary"
            );
            let ann = tool["annotations"]
                .as_object()
                .unwrap_or_else(|| panic!("{name} missing annotations"));
            for key in [
                "title",
                "readOnlyHint",
                "destructiveHint",
                "idempotentHint",
                "openWorldHint",
            ] {
                assert!(ann.contains_key(key), "{name} missing annotation {key}");
            }
            let props = tool["inputSchema"]["properties"]
                .as_object()
                .unwrap_or_else(|| panic!("{name} missing inputSchema.properties"));
            for (prop_name, prop_schema) in props {
                assert!(
                    prop_schema["description"]
                        .as_str()
                        .is_some_and(|d| !d.trim().is_empty()),
                    "{name}.{prop_name} missing parameter description"
                );
            }
            assert!(
                tool["outputSchema"]["properties"].is_object(),
                "{name} missing outputSchema"
            );
        }
    }
}
