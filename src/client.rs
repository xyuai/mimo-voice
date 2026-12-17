use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use base64::{Engine as _, engine::general_purpose};
use futures_util::StreamExt;
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderValue, RETRY_AFTER};
use reqwest::redirect;
use serde_json::{Value, json};
use tokio::io::{AsyncWrite, AsyncWriteExt};

use crate::config::ResolvedConfig;
use crate::models::{EncodedAsrAudio, MODEL_ASR_DEFAULT, normalize_tts_format};

const ERROR_BODY_MAX_READ_BYTES: usize = 16 * 1024;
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
pub struct StreamSummary {
    pub model: String,
    pub audio_format: String,
    pub bytes_written: usize,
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
        let mut api_key_header = HeaderValue::from_str(&cfg.api_key)
            .context("API key contains invalid HTTP header characters")?;
        api_key_header.set_sensitive(true);
        headers.insert("api-key", api_key_header);

        let mut builder = reqwest::Client::builder()
            .default_headers(headers)
            .redirect(redirect::Policy::none())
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

    /// Sends a POST request with bounded retries on 429 / 5xx and connection failures.
    /// Does not retry read timeouts on POST to avoid duplicate billing.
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
                    if status.is_redirection() {
                        bail!(
                            "Refusing to follow HTTP {status} redirect to protect custom api-key header; verify your --base-url / --region."
                        );
                    }
                    let retryable = status.as_u16() == 429 || status.is_server_error();
                    let retry_after = parse_retry_after(resp.headers().get(RETRY_AFTER));
                    let err_text = read_bounded_error(resp).await;
                    if retryable && attempt < self.max_retries {
                        let delay = retry_after.unwrap_or_else(|| backoff_with_jitter(attempt));
                        tokio::time::sleep(delay).await;
                        attempt += 1;
                        continue;
                    }
                    bail!("Xiaomi MiMo API error (HTTP {status}): {err_text}");
                }
                Err(err) => {
                    if attempt < self.max_retries && err.is_connect() {
                        tokio::time::sleep(backoff_with_jitter(attempt)).await;
                        attempt += 1;
                        continue;
                    }
                    return Err(err).context("Failed to send request to Xiaomi MiMo API");
                }
            }
        }
    }

    fn prepare_tts_payload(req: &TtsRequest) -> Result<(String, String, Option<String>, Value)> {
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
        if model_lower.contains("voiceclone") {
            let valid_clone_uri = voice
                .as_deref()
                .is_some_and(|v| v.starts_with("data:audio/"));
            if !valid_clone_uri {
                bail!(
                    "Model '{model}' requires a voice clone audio sample (use `mimo-voice clone --sample <mp3|wav>`)."
                );
            }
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

        Ok((model, audio_format, voice, body))
    }

    pub async fn synthesize(&self, req: TtsRequest) -> Result<TtsResponse> {
        let (model, audio_format, voice, body) = Self::prepare_tts_payload(&req)?;
        let url = self.chat_completions_url();
        let response = self.post_with_retry(&url, &body).await?;

        if req.stream {
            let mut buf = Vec::new();
            let (transcript, chunks) = stream_sse_audio_to_writer(response, &mut buf).await?;
            Ok(TtsResponse {
                model,
                audio_format,
                audio_bytes: buf,
                transcript,
                voice,
                streamed_chunks: chunks,
            })
        } else {
            let text_body = response
                .text()
                .await
                .context("Failed to read response body from Xiaomi MiMo TTS API")?;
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

    /// Streams decoded SSE audio chunks incrementally directly into `writer` as they arrive.
    pub async fn synthesize_stream_to<W: AsyncWrite + Unpin>(
        &self,
        mut req: TtsRequest,
        writer: &mut W,
    ) -> Result<StreamSummary> {
        req.stream = true;
        let (model, audio_format, voice, body) = Self::prepare_tts_payload(&req)?;
        let url = self.chat_completions_url();
        let response = self.post_with_retry(&url, &body).await?;

        let mut counting = CountingWriter {
            inner: writer,
            written: 0,
        };
        let (transcript, chunks) = stream_sse_audio_to_writer(response, &mut counting).await?;
        counting.inner.flush().await?;

        Ok(StreamSummary {
            model,
            audio_format,
            bytes_written: counting.written,
            transcript,
            voice,
            streamed_chunks: chunks,
        })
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
        let text_body = response
            .text()
            .await
            .context("Failed to read response body from Xiaomi MiMo ASR API")?;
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

struct CountingWriter<'a, W: AsyncWrite + Unpin> {
    inner: &'a mut W,
    written: usize,
}

impl<W: AsyncWrite + Unpin> AsyncWrite for CountingWriter<'_, W> {
    fn poll_write(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        let poll = std::pin::Pin::new(&mut *self.inner).poll_write(cx, buf);
        if let std::task::Poll::Ready(Ok(n)) = poll {
            self.written += n;
        }
        poll
    }

    fn poll_flush(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::pin::Pin::new(&mut *self.inner).poll_flush(cx)
    }

    fn poll_shutdown(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::pin::Pin::new(&mut *self.inner).poll_shutdown(cx)
    }
}

fn parse_retry_after(header: Option<&HeaderValue>) -> Option<Duration> {
    let raw = header?.to_str().ok()?.trim();
    let secs: u64 = raw.parse().ok()?;
    Some(Duration::from_secs(secs.min(30)))
}

fn backoff_with_jitter(attempt: u32) -> Duration {
    let base = 600u64 * (1u64 << attempt.min(4));
    let jitter = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| (d.subsec_millis() as u64) % 250)
        .unwrap_or(0);
    Duration::from_millis(base + jitter)
}

async fn read_bounded_error(resp: reqwest::Response) -> String {
    let mut stream = resp.bytes_stream();
    let mut collected = Vec::new();
    while let Some(Ok(chunk)) = stream.next().await {
        let remaining = ERROR_BODY_MAX_READ_BYTES.saturating_sub(collected.len());
        if remaining == 0 {
            break;
        }
        let take = chunk.len().min(remaining);
        collected.extend_from_slice(&chunk[..take]);
        if collected.len() >= ERROR_BODY_MAX_READ_BYTES {
            break;
        }
    }
    let raw = String::from_utf8_lossy(&collected);
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        "<empty body>".to_string()
    } else if trimmed.chars().count() > ERROR_BODY_MAX_CHARS {
        let truncated: String = trimmed.chars().take(ERROR_BODY_MAX_CHARS).collect();
        format!("{truncated}...")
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
    if b64.is_empty() {
        bail!("Audio payload contained empty base64 data.");
    }
    let bytes = general_purpose::STANDARD
        .decode(b64)
        .context("Failed to decode base64 audio payload")?;
    if bytes.is_empty() {
        bail!("Decoded audio payload is empty (0 bytes).");
    }
    Ok(bytes)
}

pub fn parse_speech_audio_payload(payload: &Value) -> Result<(Vec<u8>, Option<String>)> {
    if let Some(err) = payload.get("error") {
        bail!("Upstream API returned error object: {err}");
    }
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

#[derive(Default)]
struct SseEventState {
    event_name: Option<String>,
    data_lines: Vec<String>,
    transcript: String,
    chunk_count: usize,
    total_bytes: usize,
    saw_done: bool,
    saw_finish_reason: bool,
}

async fn flush_sse_event<W: AsyncWrite + Unpin>(
    state: &mut SseEventState,
    writer: &mut W,
) -> Result<()> {
    let event_name = state.event_name.take();
    if state.data_lines.is_empty() {
        return Ok(());
    }
    let data = state.data_lines.join("\n");
    state.data_lines.clear();
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    if trimmed == "[DONE]" {
        state.saw_done = true;
        return Ok(());
    }

    if event_name.as_deref() == Some("error") {
        bail!("Upstream SSE stream emitted error event: {trimmed}");
    }

    let payload: Value = serde_json::from_str(trimmed)
        .with_context(|| format!("Failed to parse SSE JSON event: {trimmed}"))?;
    if let Some(err) = payload.get("error") {
        bail!("Upstream SSE stream returned error object: {err}");
    }

    let Some(choice) = payload
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
    else {
        return Ok(());
    };

    if choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .is_some_and(|r| !r.is_empty())
    {
        state.saw_finish_reason = true;
    }

    if let Some(audio) = choice
        .get("delta")
        .and_then(|d| d.get("audio"))
        .or_else(|| choice.get("message").and_then(|m| m.get("audio")))
    {
        if let Some(chunk_b64) = audio.get("data").and_then(Value::as_str)
            && !chunk_b64.trim().is_empty()
        {
            let decoded = decode_base64_audio(chunk_b64)?;
            writer
                .write_all(&decoded)
                .await
                .context("Failed to write streamed audio chunk")?;
            writer.flush().await.ok();
            state.total_bytes += decoded.len();
            state.chunk_count += 1;
        }
        if let Some(t) = audio.get("transcript").and_then(Value::as_str) {
            state.transcript.push_str(t);
        }
    }
    Ok(())
}

/// Byte-buffered SSE stream parser: prevents UTF-8 corruption across TCP chunk boundaries,
/// supports multi-line `data:` events and CR/LF/CRLF line endings, and detects stream errors.
async fn stream_sse_audio_to_writer<W: AsyncWrite + Unpin>(
    response: reqwest::Response,
    writer: &mut W,
) -> Result<(Option<String>, usize)> {
    let mut raw_buf: Vec<u8> = Vec::new();
    let mut state = SseEventState::default();
    let mut stream = response.bytes_stream();

    while let Some(item) = stream.next().await {
        let bytes = item.context("Error reading SSE stream chunk")?;
        raw_buf.extend_from_slice(&bytes);

        while let Some((line_end, sep_len)) = find_line_break(&raw_buf) {
            let line_bytes: Vec<u8> = raw_buf.drain(..line_end).collect();
            raw_buf.drain(..sep_len);
            let line = String::from_utf8(line_bytes)
                .context("SSE stream contained invalid UTF-8 bytes")?;
            feed_sse_line(&line, &mut state, writer).await?;
        }
    }

    if !raw_buf.is_empty() {
        let line =
            String::from_utf8(raw_buf).context("SSE stream trailing bytes were invalid UTF-8")?;
        feed_sse_line(&line, &mut state, writer).await?;
    }
    flush_sse_event(&mut state, writer).await?;

    if state.total_bytes == 0 {
        bail!("Streaming TTS response completed without any audio bytes.");
    }
    if !state.saw_done && !state.saw_finish_reason {
        bail!(
            "Streaming TTS ended prematurely before [DONE] or finish_reason ({} bytes received); refusing to treat partial audio as complete.",
            state.total_bytes
        );
    }

    let transcript = if state.transcript.is_empty() {
        None
    } else {
        Some(state.transcript)
    };
    Ok((transcript, state.chunk_count))
}

fn find_line_break(buf: &[u8]) -> Option<(usize, usize)> {
    for (i, &b) in buf.iter().enumerate() {
        if b == b'\n' {
            return Some((i, 1));
        }
        if b == b'\r' {
            if i + 1 < buf.len() && buf[i + 1] == b'\n' {
                return Some((i, 2));
            }
            // Wait if `\r` is the very last byte in case `\n` arrives in the next TCP chunk.
            if i + 1 == buf.len() {
                return None;
            }
            return Some((i, 1));
        }
    }
    None
}

async fn feed_sse_line<W: AsyncWrite + Unpin>(
    line: &str,
    state: &mut SseEventState,
    writer: &mut W,
) -> Result<()> {
    if line.is_empty() {
        return flush_sse_event(state, writer).await;
    }
    if line.starts_with(':') {
        return Ok(());
    }
    if let Some(rest) = line.strip_prefix("event:") {
        state.event_name = Some(rest.trim().to_string());
    } else if let Some(rest) = line.strip_prefix("data:") {
        let value = rest.strip_prefix(' ').unwrap_or(rest);
        state.data_lines.push(value.to_string());
    }
    Ok(())
}

pub fn parse_asr_transcript(payload: &Value) -> Result<String> {
    if let Some(err) = payload.get("error") {
        bail!("Upstream ASR API returned error object: {err}");
    }
    let content = payload
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("message"))
        .and_then(|msg| msg.get("content"))
        .context("ASR response did not include choices[0].message.content")?;

    let text = if let Some(s) = content.as_str() {
        s.trim().to_string()
    } else if let Some(parts) = content.as_array() {
        let joined: Vec<&str> = parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect();
        joined.join("").trim().to_string()
    } else {
        bail!("ASR response content was neither text nor a list of text parts.");
    };

    if text.is_empty() {
        bail!("ASR response returned an empty transcript.");
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn test_config(base_url: String) -> ResolvedConfig {
        ResolvedConfig {
            api_key: "tp-test-key".to_string(),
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
            max_retries: 1,
            force_http1: false,
        }
    }

    #[tokio::test]
    async fn synthesizes_non_streaming_tts_and_rejects_empty_audio() {
        let server = MockServer::start().await;
        let audio_b64 = general_purpose::STANDARD.encode(b"WAVDATA123");
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(header("api-key", "tp-test-key"))
            .and(body_partial_json(json!({
                "model": "mimo-v2.5-tts",
                "audio": { "format": "wav", "voice": "冰糖" }
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{
                    "message": {
                        "audio": { "data": audio_b64, "transcript": "你好世界" }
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

        // Empty base64 must fail
        assert!(
            parse_speech_audio_payload(&json!({
                "choices": [{ "message": { "audio": { "data": "" } } }]
            }))
            .is_err()
        );
    }

    #[tokio::test]
    async fn streams_sse_with_utf8_multiline_and_rejects_midstream_errors() {
        let server = MockServer::start().await;
        let c1 = general_purpose::STANDARD.encode(b"PCM1_");
        let c2 = general_purpose::STANDARD.encode(b"PCM2");
        let sse_body = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"audio\":{{\"data\":\"{c1}\",\"transcript\":\"樱花\"}}}}}}]}}\r\n\r\n\
             data: {{\"choices\":[{{\"delta\":{{\"audio\":{{\"data\":\"{c2}\",\"transcript\":\"晴空\"}}}}}}]}}\r\n\r\n\
             data: [DONE]\r\n\r\n"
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
        let mut out = Vec::new();
        let summary = client
            .synthesize_stream_to(
                TtsRequest {
                    model: "mimo-v2.5-tts".to_string(),
                    text: "樱花晴空".to_string(),
                    instruction: None,
                    voice: Some("mimo_default".to_string()),
                    audio_format: "pcm16".to_string(),
                    stream: true,
                },
                &mut out,
            )
            .await
            .unwrap();

        assert_eq!(out, b"PCM1_PCM2");
        assert_eq!(summary.bytes_written, 9);
        assert_eq!(summary.transcript.as_deref(), Some("樱花晴空"));
        assert_eq!(summary.streamed_chunks, 2);

        // Premature EOF without [DONE] or finish_reason must fail
        let server2 = MockServer::start().await;
        let partial = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"audio\":{{\"data\":\"{c1}\"}}}}}}]}}\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(partial))
            .mount(&server2)
            .await;
        let client2 =
            MiMoClient::from_config(&test_config(format!("{}/v1", server2.uri()))).unwrap();
        let mut out2 = Vec::new();
        assert!(
            client2
                .synthesize_stream_to(
                    TtsRequest {
                        model: "mimo-v2.5-tts".to_string(),
                        text: "hi".to_string(),
                        instruction: None,
                        voice: Some("mimo_default".to_string()),
                        audio_format: "pcm16".to_string(),
                        stream: true,
                    },
                    &mut out2,
                )
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn sse_preserves_chinese_utf8_split_across_raw_bytes() {
        // Simulate feeding a 3-byte UTF-8 Chinese char ("樱" = E6 A8 B1) split across raw byte chunks.
        let c1 = general_purpose::STANDARD.encode(b"AB");
        let full = format!(
            "data: {{\"choices\":[{{\"delta\":{{\"audio\":{{\"data\":\"{c1}\",\"transcript\":\"樱\"}}}}}}]}}\n\ndata: [DONE]\n\n"
        );
        let raw = full.as_bytes();
        let mut raw_buf = Vec::new();
        let mut state = SseEventState::default();
        let mut out = Vec::new();

        for byte in raw {
            raw_buf.push(*byte);
            while let Some((end, sep)) = find_line_break(&raw_buf) {
                let line_bytes: Vec<u8> = raw_buf.drain(..end).collect();
                raw_buf.drain(..sep);
                let line = String::from_utf8(line_bytes).unwrap();
                feed_sse_line(&line, &mut state, &mut out).await.unwrap();
            }
        }
        flush_sse_event(&mut state, &mut out).await.unwrap();
        assert_eq!(out, b"AB");
        assert_eq!(state.transcript, "樱");
        assert!(state.saw_done);
    }

    #[tokio::test]
    async fn transcribes_asr_with_payload_and_header_assertions() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(header("api-key", "tp-test-key"))
            .and(body_partial_json(json!({
                "model": "mimo-v2.5-asr",
                "messages": [{
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": "data:audio/mp3;base64,SUQz",
                                "format": "mp3"
                            }
                        },
                        {
                            "type": "text",
                            "text": "Preserve Rust terms"
                        }
                    ]
                }]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{
                    "message": { "content": "这是一段粤语混合测试 Hello World。" }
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
                prompt: Some("Preserve Rust terms".to_string()),
            })
            .await
            .unwrap();

        assert_eq!(resp.text, "这是一段粤语混合测试 Hello World。");
    }

    #[tokio::test]
    async fn blocks_redirects_and_rejects_clone_without_data_uri() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(307).insert_header("location", "https://evil.example/steal"),
            )
            .mount(&server)
            .await;

        let client = MiMoClient::from_config(&test_config(format!("{}/v1", server.uri()))).unwrap();
        let err = client
            .synthesize(TtsRequest {
                model: "mimo-v2.5-tts".to_string(),
                text: "test".to_string(),
                instruction: None,
                voice: Some("mimo_default".to_string()),
                audio_format: "wav".to_string(),
                stream: false,
            })
            .await
            .unwrap_err();
        assert!(err.to_string().contains("redirect"));

        let clone_err = client
            .synthesize(TtsRequest {
                model: "mimo-v2.5-tts-voiceclone".to_string(),
                text: "test".to_string(),
                instruction: None,
                voice: Some("mimo_default".to_string()),
                audio_format: "wav".to_string(),
                stream: false,
            })
            .await
            .unwrap_err();
        assert!(clone_err.to_string().contains("voice clone"));
    }
}
