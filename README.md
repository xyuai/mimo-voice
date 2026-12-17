<div align="center">

# 🎙️ mimo-voice

**Single-binary Rust CLI & sandboxed stdio MCP server for Xiaomi MiMo-V2.5 Audio — TTS · Voice Design · Voice Cloning · Pure-Rust SRT Timeline Dubbing/Mixing · Low-Latency Streaming Pipe · ASR**

[![CI](https://github.com/xyuai/mimo-voice/actions/workflows/ci.yml/badge.svg)](https://github.com/xyuai/mimo-voice/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/xyuai/mimo-voice?style=flat-square&color=f472b6)](https://github.com/xyuai/mimo-voice/releases)
[![xyuai/mimo-voice MCP server](https://glama.ai/mcp/servers/xyuai/mimo-voice/badges/score.svg)](https://glama.ai/mcp/servers/xyuai/mimo-voice)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8?style=flat-square)](./LICENSE)
[![Rust 1.88+](https://img.shields.io/badge/Rust-1.88%2B%20Single%20Binary-a78bfa?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)

English | [简体中文](./README_zh.md)

</div>

---

## Why `mimo-voice`?

**Single binary · No Python, Node.js, OpenSSL, or FFmpeg required.**

`mimo-voice` turns Xiaomi's **MiMo-V2.5** speech stack into a production-ready creator CLI and trustworthy AI agent tool:

- **Pure-Rust SRT Timeline Dubbing & Mixing (`dub --mix`)** — turn any `.srt` subtitle file or `[Voice | instruction]` dialogue script into both numbered clips and a **single master WAV timeline track** with automatic millisecond silence alignment, overflow-window warnings, SHA-256 fingerprint `--resume`, atomic writes, and zero-cost `--dry-run` previews.
- **True Low-Latency Streaming Pipe (`say --stream --stdout`)** — stream decoded SSE audio chunks straight to `stdout` as they arrive (diagnostics on `stderr`). **`-f pcm16` is recommended for streaming**; WAV/MP3 container streaming is experimental depending on upstream framing.
- **Full MiMo-V2.5 Speech Stack (`say`, `design`, `clone`, `asr`)** — built-in voices + style/singing tags (`mimo-v2.5-tts`), natural-language Voice Design (`mimo-v2.5-tts-voicedesign`), `.mp3`/`.wav` Voice Cloning (`mimo-v2.5-tts-voiceclone`, <= 7.5 MiB raw / 10 MiB base64), and **MiMo-V2.5-ASR** (`mimo-v2.5-asr`: ZH/EN code-switching, Cantonese/Wu/Hokkien/Sichuanese dialects, song lyrics, noisy audio).
- **Sandboxed Concurrent MCP Server (`mimo-voice mcp --workspace ./audio`)** — exposes 6 tools (`mimo_tts`, `mimo_voice_design`, `mimo_voice_clone`, `mimo_asr`, `mimo_dub`, `mimo_voices`) with strict workspace path confinement, no-overwrite protection, unique filenames, concurrent `ping`/cancellation support, and MCP `2025-03-26` / `2024-11-05` negotiation.
- **1-Minute Diagnostics (`mimo-voice doctor`)** — inspect config file status, masked API key source, layered endpoint precedence (`CLI > ENV > config.toml > tp-* auto`), and directory permissions.

> **Privacy & Billing Notice:** Audio files passed to `asr` or `clone`, as well as subtitle/script lines passed to `dub`, are sent to the configured Xiaomi MiMo cloud API endpoint. Requests incur usage against your Token Plan or pay-as-you-go balance; ensure you have consent for any voice cloning reference sample.

---

## Installation

### Prebuilt Binaries (Windows / macOS / Linux + `SHA256SUMS.txt`)

Download the latest archive from [GitHub Releases](https://github.com/xyuai/mimo-voice/releases) and place `mimo-voice` on your `PATH`.

### Build from Source (Rust 1.88+)

```bash
cargo install --git https://github.com/xyuai/mimo-voice
```

---

## Quick Start

```bash
# Linux / macOS (Token Plan keys start with `tp-`; pay-as-you-go keys auto-route to api.xiaomimimo.com)
export MIMO_API_KEY="tp-your-key-here"

# Windows PowerShell
$env:MIMO_API_KEY = "tp-your-key-here"

# Verify config, endpoint routing, and workspace permissions
mimo-voice doctor
```

### 1. SRT Subtitle → Full Master WAV Track (`dub --mix`)

```text
# demo.srt
1
00:00:00,500 --> 00:00:03,000
[冰糖 | 轻快] 大家好，欢迎来到今天的开源分享！

2
00:00:03,500 --> 00:00:06,200
[Milo | energetic] Pure-Rust timeline dubbing, zero FFmpeg needed.
```

```bash
# Preview cues & voices first (zero API calls)
mimo-voice dub ./demo.srt --dry-run --mix ./master.wav

# Synthesize concurrently with SHA-256 fingerprint resume + pure-Rust timeline WAV mix
mimo-voice dub ./demo.srt -o ./clips --resume --mix ./master.wav -j 3
```

Generates `clips/0001.wav`, `clips/0002.wav`, `clips/manifest.json` (with SHA-256 fingerprints, durations, and slot overflow warnings), plus a single ready-to-use **`master.wav`** aligned to the exact SRT timestamps.

### 2. Built-in Voice TTS & True Streaming Pipe (`say`)

```bash
# Save to file
mimo-voice say "欢迎使用 mimo-voice，一秒生成自然语音！" -v 冰糖 -i "轻快愉悦" -o hello.wav

# Stream PCM16 audio chunks directly to stdout as SSE events arrive
echo "Build succeeded! All tests passed." | mimo-voice say - --stream --stdout -f pcm16 -v Milo > out.pcm
```

### 3. Custom Voice Design (`design`) & Voice Cloning (`clone`)

```bash
mimo-voice design "夜空下的樱花飘落得真慢啊。" \
  --voice-prompt "温柔清澈的二次元少女声线，略带一丝笑意" \
  -o sakura.wav

mimo-voice clone "这是用参考音频克隆出来的声音。" \
  --sample ./reference.wav \
  -i "自然、亲切地讲述" \
  -o cloned.wav
```

### 4. Speech Recognition (`asr`)

```bash
mimo-voice asr ./meeting.mp3
mimo-voice asr ./demo.wav --prompt "Keep Rust, MCP, and MiMo terms accurate." -o transcript.txt
```

---

## Sandboxed MCP Server (`mimo-voice mcp`)

Always pin `--workspace` to a dedicated audio directory so AI agents can only read/write inside that folder (parent traversal, UNC/ADS paths, and symlink escapes are rejected). By default the server runs in **strict no-overwrite mode** (even `overwrite: true` in a tool call is rejected unless the server is explicitly started with `--allow-overwrite`), `mimo_dub` limits scripts to `.srt`/`.txt`/`.md` (`<= 256 KiB`, `<= 100 cues`), and WAV mixing enforces pre-allocation duration/memory budgets.

### Try Online on Glama MCP Directory

<a href="https://glama.ai/mcp/servers/xyuai/mimo-voice">
  <img width="380" height="200" src="https://glama.ai/mcp/servers/xyuai/mimo-voice/badges/card.svg" alt="mimo-voice MCP server" />
</a>

`mimo-voice` is listed on the [Glama MCP Server Directory](https://glama.ai/mcp/servers/xyuai/mimo-voice). Before installing locally, you can:

- Browse the server's tools, metadata, and quality score on [Glama (`xyuai/mimo-voice`)](https://glama.ai/mcp/servers/xyuai/mimo-voice)
- Test and inspect the MCP protocol online using [Glama MCP Inspector](https://glama.ai/mcp/inspector)

### Exposed Tools

| Tool | Model | Purpose |
| :--- | :--- | :--- |
| `mimo_tts` | `mimo-v2.5-tts` | Built-in voices, style instructions, singing tags, optional SSE streaming |
| `mimo_voice_design` | `mimo-v2.5-tts-voicedesign` | Create a custom voice from a text prompt |
| `mimo_voice_clone` | `mimo-v2.5-tts-voiceclone` | Clone a voice from a `.mp3`/`.wav` sample inside `--workspace` |
| `mimo_asr` | `mimo-v2.5-asr` | Transcribe local audio inside `--workspace` |
| `mimo_dub` | `mimo-v2.5-tts` | Batch SRT/dialogue dubbing + optional `--mix` WAV inside `--workspace` |
| `mimo_voices` | — | List built-in voices, models, and active workspace/endpoint |

### Codex CLI (`~/.codex/config.toml`)

```toml
[mcp_servers.mimo-voice]
command = "mimo-voice"
args = ["mcp", "--workspace", "/path/to/audio-workspace"]

[mcp_servers.mimo-voice.env]
MIMO_API_KEY = "tp-your-key-here"
```

### Claude Code / Cursor / Windsurf (`mcp.json`)

```json
{
  "mcpServers": {
    "mimo-voice": {
      "command": "mimo-voice",
      "args": ["mcp", "--workspace", "/path/to/audio-workspace"],
      "env": {
        "MIMO_API_KEY": "tp-your-key-here"
      }
    }
  }
}
```

---

## Configuration & Endpoint Precedence

Precedence is strictly **CLI flags > Environment variables > `~/.mimo-voice/config.toml` > API key auto-detection**:

| Flag | Env Variable | Description |
| :--- | :--- | :--- |
| `--api-key` | `MIMO_API_KEY` / `XIAOMI_MIMO_API_KEY` | Xiaomi MiMo API key (`tp-*` auto-routes to Token Plan CN) |
| `--region` | `MIMO_REGION` / `MIMO_MODE` | `cn`, `sgp`, `ams` (Token Plan), or `payg` (`api.xiaomimimo.com`) |
| `--base-url` | `MIMO_BASE_URL` | Custom OpenAI-compatible base URL |
| — | `MIMO_FORCE_HTTP1=1` | Force HTTP/1.1 if edge proxies drop long-lived HTTP/2 streams |

---

## License

MIT © [xyuai](https://github.com/xyuai)
