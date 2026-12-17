<div align="center">

# 🎙️ mimo-voice

**Zero-dependency Rust CLI & native stdio MCP server for Xiaomi MiMo-V2.5 Audio (TTS · Voice Design · Voice Cloning · Batch Dubbing · ASR)**

[![CI](https://github.com/xyuai/mimo-voice/actions/workflows/ci.yml/badge.svg)](https://github.com/xyuai/mimo-voice/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/xyuai/mimo-voice?style=flat-square&color=f472b6)](https://github.com/xyuai/mimo-voice/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8?style=flat-square)](./LICENSE)
[![Rust](https://img.shields.io/badge/Rust-Single%20Binary-a78bfa?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)

English | [简体中文](./README_zh.md)

</div>

---

## Why `mimo-voice`?

Xiaomi's **MiMo-V2.5** speech stack brings expressive **TTS** (built-in voices, style control, singing), **Voice Design**, **Voice Cloning**, and **MiMo-V2.5-ASR** (Chinese/English code-switching, Cantonese/Wu/Hokkien/Sichuanese dialects, song lyrics, noisy environments) — all over OpenAI-compatible Chat Completions endpoints.

`mimo-voice` wraps the full MiMo-V2.5 audio ecosystem into a **single zero-dependency Rust binary** (using `rustls`, no OpenSSL required) with:

- **Full MiMo-V2.5 Speech Synthesis (`say`, `design`, `clone`)** — built-in voices, natural-language voice design (`mimo-v2.5-tts-voicedesign`), 10 MB `.mp3`/`.wav` voice cloning (`mimo-v2.5-tts-voiceclone`), `wav`/`mp3`/`pcm16` output, and **SSE streaming (`--stream`)**.
- **MiMo-V2.5 Speech Recognition (`asr`)** — transcribe `.mp3`, `.wav`, `.flac`, `.ogg`, `.m4a`, `.webm` via `mimo-v2.5-asr` with optional terminology prompts.
- **Batch SRT & Multi-Speaker Dialogue Dubbing (`dub`)** — turn `.srt` subtitle files or `[Voice | instruction] Line` scripts into numbered audio clips + `manifest.json`, with concurrency (`-j`) and `--resume`.
- **Native stdio MCP Server (`mimo-voice mcp`)** — plug Xiaomi MiMo TTS, Voice Design, Voice Cloning, and ASR directly into **Codex CLI**, **Claude Code**, **MiMo-Code**, **Cursor**, or any MCP-compatible AI agent.
- **Smart Token Plan & Region Routing** — automatically routes `tp-*` Token Plan keys to `token-plan-cn.xiaomimimo.com/v1` (with `--region cn|sgp|ams|payg` overrides) and supports future `--model` overrides out of the box.

---

## Installation

### Prebuilt Binaries (Windows / macOS / Linux)

Download the latest archive from [GitHub Releases](https://github.com/xyuai/mimo-voice/releases) and place `mimo-voice` on your `PATH`.

### Build from Source

```bash
cargo install --git https://github.com/xyuai/mimo-voice
```

---

## Quick Start

Set your Xiaomi MiMo API key (Token Plan `tp-...` or pay-as-you-go key):

```bash
# Linux / macOS
export MIMO_API_KEY="tp-your-key-here"

# Windows PowerShell
$env:MIMO_API_KEY = "tp-your-key-here"
```

Or persist defaults in `~/.mimo-voice/config.toml` (see [`config.example.toml`](./config.example.toml)).

### 1. Built-in Voice TTS (`say`)

```bash
mimo-voice say "欢迎使用 mimo-voice，一秒生成自然语音！" -v 冰糖 -i "轻快愉悦" -o hello.wav

# Stream audio chunks over SSE and save as mp3
mimo-voice say "Hello from Xiaomi MiMo!" -v Chloe -f mp3 --stream -o hello.mp3

# Pipe from stdin
echo "Task finished! All tests passed." | mimo-voice say -v Milo -o done.wav
```

### 2. Custom Voice Design (`design`)

```bash
mimo-voice design "夜空下的樱花飘落得真慢啊。" \
  --voice-prompt "温柔清澈的二次元少女声线，略带一丝笑意" \
  -o sakura.wav
```

### 3. Voice Cloning (`clone`)

```bash
mimo-voice clone "这是用参考音频克隆出来的声音。" \
  --sample ./reference.wav \
  -i "自然、亲切地讲述" \
  -o cloned.wav
```

### 4. Speech Recognition (`asr`)

```bash
# Transcribe audio (auto-detects ZH/EN code-switch, dialects, and lyrics)
mimo-voice asr ./meeting.mp3

# Save transcript to file with domain terminology hint
mimo-voice asr ./demo.wav --prompt "Keep Rust, MCP, and MiMo terms accurate." -o transcript.txt
```

### 5. Batch Subtitle / Script Dubbing (`dub`)

Write a multi-speaker script (`dialogue.txt`) or use any `.srt` subtitle file:

```text
# dialogue.txt
[冰糖 | 轻快] 大家好，欢迎来到今天的开源工具分享！
[白桦 | 沉稳] 今天我们要演示的是用 Rust 写的 mimo-voice。
[Milo] Zero dependencies, single binary, and native MCP support.
```

Run concurrent, resumable batch dubbing:

```bash
mimo-voice dub ./dialogue.txt -o ./clips -f wav -j 3 --resume
```

Generates `0001.wav`, `0002.wav`, `0003.wav`, and `manifest.json`.

### 6. List Built-in Voices & Regions

```bash
mimo-voice voices
```

---

## MCP Server Integration (`mimo-voice mcp`)

`mimo-voice mcp` speaks standard JSON-RPC 2.0 MCP over `stdio` and exposes 4 tools:

| Tool | Model | Purpose |
| :--- | :--- | :--- |
| `mimo_tts` | `mimo-v2.5-tts` | Synthesize speech with built-in voices, styles, or SSE streaming |
| `mimo_voice_design` | `mimo-v2.5-tts-voicedesign` | Generate a custom voice from a natural-language description |
| `mimo_voice_clone` | `mimo-v2.5-tts-voiceclone` | Clone a voice from a local `.mp3`/`.wav` sample |
| `mimo_asr` | `mimo-v2.5-asr` | Transcribe local audio files to text |

### Codex CLI (`~/.codex/config.toml`)

```toml
[mcp_servers.mimo-voice]
command = "mimo-voice"
args = ["mcp"]

[mcp_servers.mimo-voice.env]
MIMO_API_KEY = "tp-your-key-here"
MIMO_REGION = "cn"
```

### Claude Code / Cursor / Windsurf (`mcp.json`)

```json
{
  "mcpServers": {
    "mimo-voice": {
      "command": "mimo-voice",
      "args": ["mcp"],
      "env": {
        "MIMO_API_KEY": "tp-your-key-here",
        "MIMO_REGION": "cn"
      }
    }
  }
}
```

---

## Configuration & Endpoints

| Option | Env Variable | Description |
| :--- | :--- | :--- |
| `--api-key` | `MIMO_API_KEY` / `XIAOMI_MIMO_API_KEY` | Xiaomi MiMo API key (`tp-*` auto-routes to Token Plan CN) |
| `--region` | `MIMO_REGION` / `MIMO_MODE` | `cn`, `sgp`, `ams` (Token Plan), or `payg` (`api.xiaomimimo.com`) |
| `--base-url` | `MIMO_BASE_URL` | Custom OpenAI-compatible base URL |
| — | `MIMO_FORCE_HTTP1=1` | Force HTTP/1.1 if edge proxies drop long-lived HTTP/2 streams |

---

## License

MIT © [xyuai](https://github.com/xyuai)
