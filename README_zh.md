<div align="center">

# 🎙️ mimo-voice

**零依赖 Rust 单二进制 CLI 与原生 stdio MCP Server —— 完整支持小米 MiMo-V2.5 语音合成、声音设计、声音克隆、批量字幕配音与语音识别（ASR）**

[![CI](https://github.com/xyuai/mimo-voice/actions/workflows/ci.yml/badge.svg)](https://github.com/xyuai/mimo-voice/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/xyuai/mimo-voice?style=flat-square&color=f472b6)](https://github.com/xyuai/mimo-voice/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8?style=flat-square)](./LICENSE)

[English](./README.md) | 简体中文

</div>

---

## 核心特性

- **完整覆盖 MiMo-V2.5 语音合成**：
  - `say`：内置多音色合成（`mimo_default`、`冰糖`、`茉莉`、`苏打`、`白桦`、`Mia`、`Chloe`、`Milo`、`Dean`），支持风格指令、情感控制、歌唱标签及 **SSE 流式接收（`--stream`）**；
  - `design`：基于自然语言描述生成全新音色（`mimo-v2.5-tts-voicedesign`）；
  - `clone`：传入本地 `.mp3` / `.wav` 样本实现声音克隆（`mimo-v2.5-tts-voiceclone`，自动校验 10 MB 限制）。
- **MiMo-V2.5 语音识别（`asr`）**：通过 `mimo-v2.5-asr` 转录 `.mp3`/`.wav`/`.flac`/`.ogg`/`.m4a`/`.webm`，支持中英混说、粤语/吴语/闽南语/四川话、歌词与强噪声环境。
- **批量字幕与多角色脚本配音（`dub`）**：直接读取 `.srt` 字幕或 `[冰糖 | 轻快] 台词` 多角色剧本，并发生成编号音频和 `manifest.json`，支持 `--resume` 断点续跑。
- **原生 stdio MCP Server（`mimo-voice mcp`）**：一行配置接入 **Codex CLI**、**Claude Code**、**MiMo-Code**、**Cursor**，让 AI 编程助手直接拥有语音播报、配音和音频转写能力。
- **智能 Token Plan 路由**：`tp-*` 密钥自动指向 `token-plan-cn.xiaomimimo.com/v1`，也支持 `--region cn|sgp|ams|payg` 与 `--model` 自定义未来新版本模型。

---

## 快速开始

```powershell
# 设置 API Key（Token Plan 密钥以 tp- 开头）
$env:MIMO_API_KEY = "tp-your-key-here"

# 1. 内置音色合成
mimo-voice say "你好，欢迎使用 mimo-voice！" -v 冰糖 -i "轻快愉悦" -o hello.wav

# 2. 声音设计
mimo-voice design "今晚的月色真美。" --voice-prompt "温柔清澈的二次元少女声线" -o sakura.wav

# 3. 声音克隆
mimo-voice clone "这是克隆出来的音色测试。" --sample ./ref.wav -o cloned.wav

# 4. 语音转文字（ASR）
mimo-voice asr ./meeting.mp3 -o transcript.txt

# 5. 批量字幕 / 剧本配音
mimo-voice dub ./script.srt -o ./clips -f wav -j 3 --resume

# 6. 查看音色与区域列表
mimo-voice voices
```

---

## 接入 AI 编程助手（MCP Server）

### Codex CLI（`~/.codex/config.toml`）

```toml
[mcp_servers.mimo-voice]
command = "mimo-voice"
args = ["mcp"]

[mcp_servers.mimo-voice.env]
MIMO_API_KEY = "tp-your-key-here"
MIMO_REGION = "cn"
```

### Claude Code / Cursor（`mcp.json`）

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

## 开源协议

MIT © [xyuai](https://github.com/xyuai)
