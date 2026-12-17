use std::path::PathBuf;

use anyhow::{Context, Result};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

use crate::client::{AsrRequest, MiMoClient, TtsRequest};
use crate::config::ResolvedConfig;
use crate::models::{
    DEFAULT_FORMAT, MODEL_ASR_DEFAULT, MODEL_TTS_DEFAULT, MODEL_TTS_VOICE_CLONE,
    MODEL_TTS_VOICE_DESIGN, SUPPORTED_TTS_FORMATS, combine_instructions, describe_voice_for_log,
    encode_asr_audio, encode_voice_clone_data_uri, file_extension_for_format, normalize_tts_format,
};

const PROTOCOL_VERSION: &str = "2024-11-05";

pub async fn serve_stdio(cfg: ResolvedConfig) -> Result<()> {
    let client = MiMoClient::from_config(&cfg)?;
    let stdin = tokio::io::stdin();
    let mut stdout = tokio::io::stdout();
    let mut lines = BufReader::new(stdin).lines();

    while let Some(line) = lines.next_line().await? {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let response = handle_raw_message(trimmed, &client, &cfg).await;
        if let Some(resp_value) = response {
            let mut serialized = serde_json::to_string(&resp_value)?;
            serialized.push('\n');
            stdout.write_all(serialized.as_bytes()).await?;
            stdout.flush().await?;
        }
    }
    Ok(())
}

pub async fn handle_raw_message(
    raw: &str,
    client: &MiMoClient,
    cfg: &ResolvedConfig,
) -> Option<Value> {
    let msg: Value = match serde_json::from_str(raw) {
        Ok(v) => v,
        Err(err) => {
            return Some(json_rpc_error(
                Value::Null,
                -32700,
                &format!("Parse error: {err}"),
            ));
        }
    };

    let id = msg.get("id").cloned();
    let method = msg
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or_default();

    // JSON-RPC notifications (no `id`) receive no response.
    let id = match id {
        Some(id_val) => id_val,
        None => return None,
    };

    match method {
        "initialize" => {
            let client_ver = msg
                .get("params")
                .and_then(|p| p.get("protocolVersion"))
                .and_then(Value::as_str)
                .unwrap_or(PROTOCOL_VERSION);
            Some(json_rpc_ok(
                id,
                json!({
                    "protocolVersion": client_ver,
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
        "tools/list" => Some(json_rpc_ok(id, json!({ "tools": tool_definitions() }))),
        "tools/call" => {
            let params = msg.get("params").cloned().unwrap_or(Value::Null);
            let name = params
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));

            match dispatch_tool(name, &args, client, cfg).await {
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
                Err(err) => Some(json_rpc_ok(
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
            "description": "Synthesize speech using Xiaomi MiMo-V2.5-TTS built-in voices (supports expressive instructions, style tags, and singing mode) and write the audio file to disk.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Spoken text to synthesize. May include MiMo audio/style tags."
                    },
                    "output": {
                        "type": "string",
                        "description": "Output audio file path (default: speech.<format> in current directory)."
                    },
                    "voice": {
                        "type": "string",
                        "description": "Built-in voice ID: mimo_default, 冰糖, 茉莉, 苏打, 白桦, Mia, Chloe, Milo, Dean."
                    },
                    "instruction": {
                        "type": "string",
                        "description": "Optional natural-language style, tone, speed, or singing instruction."
                    },
                    "format": {
                        "type": "string",
                        "enum": SUPPORTED_TTS_FORMATS,
                        "description": "Output audio format (wav, mp3, pcm16). Default: wav."
                    },
                    "stream": {
                        "type": "boolean",
                        "description": "Use SSE streaming to collect audio chunks. Default: false."
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional TTS model override (default: mimo-v2.5-tts)."
                    }
                },
                "required": ["text"]
            }
        }),
        json!({
            "name": "mimo_voice_design",
            "description": "Create a custom voice from a natural-language description using Xiaomi MiMo-V2.5 Voice Design (mimo-v2.5-tts-voicedesign) and synthesize speech to a file.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Spoken text to synthesize."
                    },
                    "voice_prompt": {
                        "type": "string",
                        "description": "Natural-language description of the target voice timbre, age, gender, and persona."
                    },
                    "instruction": {
                        "type": "string",
                        "description": "Optional additional emotion/delivery direction."
                    },
                    "output": {
                        "type": "string",
                        "description": "Output audio file path."
                    },
                    "format": {
                        "type": "string",
                        "enum": SUPPORTED_TTS_FORMATS,
                        "description": "Output audio format (wav, mp3, pcm16). Default: wav."
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional model override (default: mimo-v2.5-tts-voicedesign)."
                    }
                },
                "required": ["text", "voice_prompt"]
            }
        }),
        json!({
            "name": "mimo_voice_clone",
            "description": "Clone a voice from a local .mp3 or .wav audio sample (<= 10 MB base64) using Xiaomi MiMo-V2.5 Voice Clone (mimo-v2.5-tts-voiceclone) and synthesize speech to a file.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Spoken text to synthesize in the cloned voice."
                    },
                    "sample_path": {
                        "type": "string",
                        "description": "Local path to a .mp3 or .wav reference audio sample."
                    },
                    "instruction": {
                        "type": "string",
                        "description": "Optional emotion, pacing, or scene instruction."
                    },
                    "output": {
                        "type": "string",
                        "description": "Output audio file path."
                    },
                    "format": {
                        "type": "string",
                        "enum": SUPPORTED_TTS_FORMATS,
                        "description": "Output audio format (wav, mp3, pcm16). Default: wav."
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional model override (default: mimo-v2.5-tts-voiceclone)."
                    }
                },
                "required": ["text", "sample_path"]
            }
        }),
        json!({
            "name": "mimo_asr",
            "description": "Transcribe a local audio file (.mp3, .wav, .flac, .ogg, .m4a, .webm) to text using Xiaomi MiMo-V2.5-ASR. Supports ZH/EN code-switching, Chinese dialects, song lyrics, and noisy audio.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "audio_path": {
                        "type": "string",
                        "description": "Local path to the audio file to transcribe."
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Optional terminology or formatting hint."
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional ASR model override (default: mimo-v2.5-asr)."
                    }
                },
                "required": ["audio_path"]
            }
        }),
    ]
}

async fn dispatch_tool(
    name: &str,
    args: &Value,
    client: &MiMoClient,
    cfg: &ResolvedConfig,
) -> Result<Value> {
    match name {
        "mimo_tts" => {
            let text = req_str(args, "text")?;
            let format =
                normalize_tts_format(opt_str(args, "format").unwrap_or(&cfg.default_format))?;
            let output = resolve_output_path(opt_str(args, "output"), &format);
            let voice = opt_str(args, "voice")
                .map(str::to_string)
                .unwrap_or_else(|| cfg.default_voice.clone());
            let model = opt_str(args, "model")
                .map(str::to_string)
                .or_else(|| cfg.tts_model.clone())
                .unwrap_or_else(|| MODEL_TTS_DEFAULT.to_string());
            let stream = args.get("stream").and_then(Value::as_bool).unwrap_or(false);

            let resp = client
                .synthesize(TtsRequest {
                    model,
                    text: text.to_string(),
                    instruction: opt_str(args, "instruction").map(str::to_string),
                    voice: Some(voice),
                    audio_format: format,
                    stream,
                })
                .await?;

            write_output_bytes(&output, &resp.audio_bytes).await?;
            Ok(json!({
                "ok": true,
                "model": resp.model,
                "voice": describe_voice_for_log(resp.voice.as_deref()),
                "format": resp.audio_format,
                "output": output.display().to_string(),
                "bytes": resp.audio_bytes.len(),
                "streamed_chunks": resp.streamed_chunks,
                "transcript": resp.transcript,
                "base_url": client.base_url(),
            }))
        }
        "mimo_voice_design" => {
            let text = req_str(args, "text")?;
            let voice_prompt = req_str(args, "voice_prompt")?;
            let format = normalize_tts_format(opt_str(args, "format").unwrap_or(DEFAULT_FORMAT))?;
            let output = resolve_output_path(opt_str(args, "output"), &format);
            let model = opt_str(args, "model")
                .unwrap_or(MODEL_TTS_VOICE_DESIGN)
                .to_string();
            let instruction =
                combine_instructions(Some(voice_prompt), opt_str(args, "instruction"));

            let resp = client
                .synthesize(TtsRequest {
                    model,
                    text: text.to_string(),
                    instruction,
                    voice: None,
                    audio_format: format,
                    stream: false,
                })
                .await?;

            write_output_bytes(&output, &resp.audio_bytes).await?;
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
            let text = req_str(args, "text")?;
            let sample_path = PathBuf::from(req_str(args, "sample_path")?);
            let format = normalize_tts_format(opt_str(args, "format").unwrap_or(DEFAULT_FORMAT))?;
            let output = resolve_output_path(opt_str(args, "output"), &format);
            let model = opt_str(args, "model")
                .unwrap_or(MODEL_TTS_VOICE_CLONE)
                .to_string();
            let data_uri = encode_voice_clone_data_uri(&sample_path).await?;

            let resp = client
                .synthesize(TtsRequest {
                    model,
                    text: text.to_string(),
                    instruction: opt_str(args, "instruction").map(str::to_string),
                    voice: Some(data_uri),
                    audio_format: format,
                    stream: false,
                })
                .await?;

            write_output_bytes(&output, &resp.audio_bytes).await?;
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
            let audio_path = PathBuf::from(req_str(args, "audio_path")?);
            let model = opt_str(args, "model")
                .map(str::to_string)
                .or_else(|| cfg.asr_model.clone())
                .unwrap_or_else(|| MODEL_ASR_DEFAULT.to_string());
            let audio = encode_asr_audio(&audio_path).await?;

            let resp = client
                .transcribe(AsrRequest {
                    model,
                    audio,
                    prompt: opt_str(args, "prompt").map(str::to_string),
                })
                .await?;

            Ok(json!({
                "ok": true,
                "model": resp.model,
                "format": resp.format,
                "input_bytes": resp.input_bytes,
                "text": resp.text,
            }))
        }
        unknown => anyhow::bail!("Unknown MCP tool '{unknown}'"),
    }
}

fn req_str<'a>(args: &'a Value, field: &str) -> Result<&'a str> {
    args.get(field)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow::anyhow!("Missing required string parameter '{field}'"))
}

fn opt_str<'a>(args: &'a Value, field: &str) -> Option<&'a str> {
    args.get(field)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn resolve_output_path(explicit: Option<&str>, format: &str) -> PathBuf {
    match explicit {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(format!("speech.{}", file_extension_for_format(format))),
    }
}

async fn write_output_bytes(path: &PathBuf, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("Failed to create directory {}", parent.display()))?;
    }
    tokio::fs::write(path, bytes)
        .await
        .with_context(|| format!("Failed to write audio file {}", path.display()))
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

    fn test_cfg(base_url: String) -> ResolvedConfig {
        ResolvedConfig {
            api_key: "tp-mcp-test".to_string(),
            base_url,
            default_voice: "冰糖".to_string(),
            default_format: "wav".to_string(),
            tts_model: None,
            asr_model: None,
            timeout_secs: 15,
            max_retries: 0,
            force_http1: false,
        }
    }

    #[tokio::test]
    async fn mcp_initialize_and_tools_list() {
        let cfg = test_cfg("https://example.invalid/v1".to_string());
        let client = MiMoClient::from_config(&cfg).unwrap();

        let init = handle_raw_message(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#,
            &client,
            &cfg,
        )
        .await
        .unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "mimo-voice");
        assert_eq!(init["result"]["protocolVersion"], "2025-03-26");

        let notif = handle_raw_message(
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            &client,
            &cfg,
        )
        .await;
        assert!(notif.is_none());

        let list = handle_raw_message(
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
            &client,
            &cfg,
        )
        .await
        .unwrap();
        let tools = list["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 4);
    }

    #[tokio::test]
    async fn mcp_tool_call_tts_writes_file() {
        let server = MockServer::start().await;
        let b64 = general_purpose::STANDARD.encode(b"RIFF_MCP_AUDIO");
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{
                    "message": {
                        "audio": { "data": b64, "transcript": "Hello MCP" }
                    }
                }]
            })))
            .mount(&server)
            .await;

        let dir = tempfile::tempdir().unwrap();
        let out_file = dir.path().join("mcp_out.wav");
        let cfg = test_cfg(format!("{}/v1", server.uri()));
        let client = MiMoClient::from_config(&cfg).unwrap();

        let req = json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "mimo_tts",
                "arguments": {
                    "text": "Hello MCP",
                    "output": out_file.display().to_string()
                }
            }
        });
        let resp = handle_raw_message(&req.to_string(), &client, &cfg)
            .await
            .unwrap();
        assert_eq!(resp["result"]["isError"], false);
        assert_eq!(tokio::fs::read(&out_file).await.unwrap(), b"RIFF_MCP_AUDIO");
    }
}
