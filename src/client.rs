use std::time::Duration;

use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose};
use futures_util::StreamExt;
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderValue};
use serde_json::{Value, json};

use crate::config::ResolvedConfig;
use crate::models::{EncodedAsrAudio, MODEL_ASR_DEFAULT, normalize_tts_format};

const ERROR_BODY_MAX_CHARS: usize = 600;

#[derive(Debug, Clone)]
pub struct TtsRequest {
    pub model: String,
    pub text: String,
    pub instruction: Option<String>,
    pub voice: Option<String>,
    pub audio_format: String,
    pub stream: bool,
}

#[derive(Debug, Clone)]
pub struct TtsResponse {
    pub model: String,
    pub audio_format: String,
    pub audio_bytes: Vec<u8>,
    pub transcript: Option<String>,
    pub voice: Option<String>,
    pub streamed_chunks: usize,
}

#[derive(Debug, Clone)]
pub struct AsrRequest {
    pub model: String,
    pub audio: EncodedAsrAudio,
    pub prompt: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AsrResponse {
    pub model: String,
    pub text: String,
    pub format: String,
    pub input_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct MiMoClient {
    http: reqwest::Client,
    base_url: String,
    max_retries: u32,
}

impl MiMoClient {
    pub fn from_config(cfg: &ResolvedConfig) -> Result<Self> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        let api_key_header = HeaderValue::from_str(&cfg.api_key)
            .context("API key contains invalid HTTP header characters")?;
        headers.insert("api-key", api_key_header);

        let mut builder = reqwest::Client::builder()
            .default_headers(headers)
            .timeout(Duration::from_secs(cfg.timeout_secs))
            .user_agent(concat!("mimo-voice/", env!("CARGO_PKG_VERSION")));
        if cfg.force_http1 {
            builder = builder.http1_only();
        }
        let http = builder
            .build()
            .context("Failed to initialize HTTP client")?;
        Ok(Self {
            http,
            base_url: cfg.base_url.clone(),
            max_retries: cfg.max_retries,
        })
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn chat_completions_url(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
    }

    async fn post_with_retry(&self, url: &str, body: &Value) -> Result<reqwest::Response> {
        let mut attempt: u32 = 0;
        loop {
            let res = self.http.post(url).json(body).send().await;
            match res {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        return Ok(resp);
                    }
                    let retryable = status.as_u16() == 429 || status.is_server_error();
                    let err_text = read_bounded_error(resp).await;
                    if retryable && attempt < self.max_retries {
                        let delay_ms = 600u64 * (1u64 << attempt.min(4));
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                        attempt += 1;
                        continue;
                    }
                    bail!("Xiaomi MiMo API error (HTTP {status}): {err_text}");
                }
                Err(err) => {
                    if attempt < self.max_retries && (err.is_timeout() || err.is_connect()) {
                        let delay_ms = 600u64 * (1u64 << attempt.min(4));
                        tokio::time::sleep(Duration::from_millis(delay_ms)).await;
                        attempt += 1;
                        continue;
                    }
                    return Err(err).context("Failed to send request to Xiaomi MiMo API");
                }
            }
        }
    }

    pub async fn synthesize(&self, req: TtsRequest) -> Result<TtsResponse> {
        let model = req.model.trim().to_string();
        if model.is_empty() {
            bail!("TTS model cannot be empty.");
        }
        let text = req.text.trim().to_string();
        if text.is_empty() {
            bail!("Text to synthesize cannot be empty.");
        }

        let audio_format = normalize_tts_format(&req.audio_format)?;
        let model_lower = model.to_ascii_lowercase();
        let instruction = req
            .instruction
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let voice = req
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        if model_lower.contains("voicedesign") && instruction.is_none() {
            bail!(
                "Model '{model}' requires a voice design description (--voice-prompt or --instruction)."
            );
        }
        if model_lower.contains("voiceclone") && voice.is_none() {
            bail!("Model '{model}' requires a voice sample (--sample <mp3|wav>).");
        }

        let mut audio = json!({
            "format": audio_format,
        });
        if let Some(v) = voice.as_deref() {
            audio["voice"] = json!(v);
        }

        let mut body = json!({
            "model": model,
            "messages": [
                { "role": "user", "content": instruction.unwrap_or("") },
                { "role": "assistant", "content": text }
            ],
            "audio": audio
        });
        if req.stream {
            body["stream"] = json!(true);
        }

        let url = self.chat_completions_url();
        let response = self.post_with_retry(&url, &body).await?;

        if req.stream {
            let (audio_bytes, transcript, chunks) = parse_sse_audio_stream(response).await?;
            Ok(TtsResponse {
                model,
                audio_format,
                audio_bytes,
                transcript,
                voice,
                streamed_chunks: chunks,
            })
        } else {
            let text_body = response.text().await.unwrap_or_default();
            let payload: Value = serde_json::from_str(&text_body)
                .context("Failed to parse JSON response from Xiaomi MiMo TTS API")?;
            let (audio_bytes, transcript) = parse_speech_audio_payload(&payload)?;
            Ok(TtsResponse {
                model,
                audio_format,
                audio_bytes,
                transcript,
                voice,
                streamed_chunks: 0,
            })
        }
    }

    pub async fn transcribe(&self, req: AsrRequest) -> Result<AsrResponse> {
        let model = if req.model.trim().is_empty() {
            MODEL_ASR_DEFAULT.to_string()
        } else {
            req.model.trim().to_string()
        };

        let mut content = vec![json!({
            "type": "input_audio",
            "input_audio": {
                "data": req.audio.data_uri,
                "format": req.audio.format,
            }
        })];

        if let Some(prompt) = req
            .prompt
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            content.push(json!({
                "type": "text",
                "text": prompt,
            }));
        }

        let body = json!({
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": content
                }
            ]
        });

        let url = self.chat_completions_url();
        let response = self.post_with_retry(&url, &body).await?;
        let text_body = response.text().await.unwrap_or_default();
        let payload: Value = serde_json::from_str(&text_body)
            .context("Failed to parse JSON response from Xiaomi MiMo ASR API")?;
        let transcript = parse_asr_transcript(&payload)?;

        Ok(AsrResponse {
            model,
            text: transcript,
            format: req.audio.format,
            input_bytes: req.audio.raw_bytes,
        })
    }
}

async fn read_bounded_error(resp: reqwest::Response) -> String {
    let raw = resp.text().await.unwrap_or_default();
    let trimmed = raw.trim();
    if trimmed.chars().count() > ERROR_BODY_MAX_CHARS {
        let truncated: String = trimmed.chars().take(ERROR_BODY_MAX_CHARS).collect();
        format!("{truncated}...")
    } else if trimmed.is_empty() {
        "<empty body>".to_string()
    } else {
        trimmed.to_string()
    }
}

fn decode_base64_audio(raw: &str) -> Result<Vec<u8>> {
    let trimmed = raw.trim();
    let b64 = trimmed
        .split_once(',')
        .map(|(_, rest)| rest.trim())
        .unwrap_or(trimmed);
    general_purpose::STANDARD
        .decode(b64)
        .context("Failed to decode base64 audio payload")
}

pub fn parse_speech_audio_payload(payload: &Value) -> Result<(Vec<u8>, Option<String>)> {
    let audio = payload
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| {
            choice
                .get("message")
                .and_then(|m| m.get("audio"))
                .or_else(|| choice.get("delta").and_then(|d| d.get("audio")))
        })
        .or_else(|| payload.get("audio"))
        .context("Response did not include choices[0].message.audio")?;

    let data = audio
        .get("data")
        .and_then(Value::as_str)
        .context("Response audio object did not include `data`")?;
    let bytes = decode_base64_audio(data)?;
    let transcript = audio
        .get("transcript")
        .and_then(Value::as_str)
        .map(str::to_string);
    Ok((bytes, transcript))
}

async fn parse_sse_audio_stream(
    response: reqwest::Response,
) -> Result<(Vec<u8>, Option<String>, usize)> {
    let mut audio_bytes = Vec::new();
    let mut transcript = String::new();
    let mut chunk_count = 0usize;
    let mut line_buf = String::new();
    let mut stream = response.bytes_stream();

    while let Some(item) = stream.next().await {
        let bytes = item.context("Error reading SSE stream chunk")?;
        let text = String::from_utf8_lossy(&bytes);
        line_buf.push_str(&text);

        while let Some(pos) = line_buf.find('\n') {
            let line = line_buf[..pos].trim().to_string();
            line_buf.drain(..=pos);
            process_sse_line(&line, &mut audio_bytes, &mut transcript, &mut chunk_count)?;
        }
    }
    let tail = line_buf.trim().to_string();
    if !tail.is_empty() {
        process_sse_line(&tail, &mut audio_bytes, &mut transcript, &mut chunk_count)?;
    }

    if audio_bytes.is_empty() {
        bail!("Streaming TTS response completed without any audio chunks.");
    }
    let transcript_opt = if transcript.is_empty() {
        None
    } else {
        Some(transcript)
    };
    Ok((audio_bytes, transcript_opt, chunk_count))
}

fn process_sse_line(
    line: &str,
    audio_bytes: &mut Vec<u8>,
    transcript: &mut String,
    chunk_count: &mut usize,
) -> Result<()> {
    let Some(data) = line.strip_prefix("data:") else {
        return Ok(());
    };
    let payload_str = data.trim();
    if payload_str.is_empty() || payload_str == "[DONE]" {
        return Ok(());
    }
    let payload: Value =
        serde_json::from_str(payload_str).context("Failed to parse SSE JSON chunk")?;
    let Some(audio) = payload
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| {
            choice
                .get("delta")
                .and_then(|d| d.get("audio"))
                .or_else(|| choice.get("message").and_then(|m| m.get("audio")))
        })
    else {
        return Ok(());
    };

    if let Some(chunk_b64) = audio.get("data").and_then(Value::as_str)
        && !chunk_b64.trim().is_empty()
    {
        let decoded = decode_base64_audio(chunk_b64)?;
        audio_bytes.extend_from_slice(&decoded);
        *chunk_count += 1;
    }
    if let Some(t) = audio.get("transcript").and_then(Value::as_str) {
        transcript.push_str(t);
    }
    Ok(())
}

pub fn parse_asr_transcript(payload: &Value) -> Result<String> {
    let content = payload
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("message"))
        .and_then(|msg| msg.get("content"))
        .context("ASR response did not include choices[0].message.content")?;

    if let Some(text) = content.as_str() {
        return Ok(text.trim().to_string());
    }

    if let Some(parts) = content.as_array() {
        let joined: Vec<&str> = parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect();
        if !joined.is_empty() {
            return Ok(joined.join("").trim().to_string());
        }
    }

    bail!("ASR response content was neither text nor a list of text parts.");
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn test_config(base_url: String) -> ResolvedConfig {
        ResolvedConfig {
            api_key: "tp-test-key".to_string(),
            base_url,
            default_voice: "mimo_default".to_string(),
            default_format: "wav".to_string(),
            tts_model: None,
            asr_model: None,
            timeout_secs: 15,
            max_retries: 0,
            force_http1: false,
        }
    }

    #[tokio::test]
    async fn synthesizes_non_streaming_tts() {
        let server = MockServer::start().await;
        let audio_b64 = general_purpose::STANDARD.encode(b"WAVDATA123");
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(header("api-key", "tp-test-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{
                    "message": {
                        "audio": {
                            "data": audio_b64,
                            "transcript": "你好世界"
                        }
                    }
                }]
            })))
            .mount(&server)
            .await;

        let client = MiMoClient::from_config(&test_config(format!("{}/v1", server.uri()))).unwrap();
        let resp = client
            .synthesize(TtsRequest {
                model: "mimo-v2.5-tts".to_string(),
                text: "你好世界".to_string(),
                instruction: Some("温柔开心".to_string()),
                voice: Some("冰糖".to_string()),
                audio_format: "wav".to_string(),
                stream: false,
            })
            .await
            .unwrap();

        assert_eq!(resp.audio_bytes, b"WAVDATA123");
        assert_eq!(resp.transcript.as_deref(), Some("你好世界"));
        assert_eq!(resp.streamed_chunks, 0);
    }

    #[tokio::test]
    async fn synthesizes_streaming_sse_tts() {
        let server = MockServer::start().await;
        let c1 = general_purpose::STANDARD.encode(b"CHUNK1_");
        let c2 = general_purpose::STANDARD.encode(b"CHUNK2");
        let sse_body = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"audio\":{{\"data\":\"{c1}\",\"transcript\":\"你\"}}}}}}]}}\n\n\
             data: {{\"choices\":[{{\"delta\":{{\"audio\":{{\"data\":\"{c2}\",\"transcript\":\"好\"}}}}}}]}}\n\n\
             data: [DONE]\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse_body),
            )
            .mount(&server)
            .await;

        let client = MiMoClient::from_config(&test_config(format!("{}/v1", server.uri()))).unwrap();
        let resp = client
            .synthesize(TtsRequest {
                model: "mimo-v2.5-tts".to_string(),
                text: "你好".to_string(),
                instruction: None,
                voice: Some("mimo_default".to_string()),
                audio_format: "pcm16".to_string(),
                stream: true,
            })
            .await
            .unwrap();

        assert_eq!(resp.audio_bytes, b"CHUNK1_CHUNK2");
        assert_eq!(resp.transcript.as_deref(), Some("你好"));
        assert_eq!(resp.streamed_chunks, 2);
    }

    #[tokio::test]
    async fn transcribes_asr_audio() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{
                    "message": {
                        "content": "这是一段粤语混合测试 Hello World。"
                    }
                }]
            })))
            .mount(&server)
            .await;

        let client = MiMoClient::from_config(&test_config(format!("{}/v1", server.uri()))).unwrap();
        let resp = client
            .transcribe(AsrRequest {
                model: "mimo-v2.5-asr".to_string(),
                audio: EncodedAsrAudio {
                    data_uri: "data:audio/mp3;base64,SUQz".to_string(),
                    format: "mp3".to_string(),
                    raw_bytes: 3,
                },
                prompt: Some("Preserve English tech terms".to_string()),
            })
            .await
            .unwrap();

        assert_eq!(resp.text, "这是一段粤语混合测试 Hello World。");
        assert_eq!(resp.model, "mimo-v2.5-asr");
    }
}
