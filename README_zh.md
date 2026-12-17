<div align="center">

# 🎙️ mimo-voice

**单二进制 Rust CLI 与沙箱化 stdio MCP Server —— 完整支持小米 MiMo-V2.5 语音合成、声音设计、声音克隆、纯 Rust SRT 时间轴混音配音、低延迟流式管道与语音识别（ASR）**

[![CI](https://github.com/xyuai/mimo-voice/actions/workflows/ci.yml/badge.svg)](https://github.com/xyuai/mimo-voice/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/xyuai/mimo-voice?style=flat-square&color=f472b6)](https://github.com/xyuai/mimo-voice/releases)
[![xyuai/mimo-voice MCP server](https://glama.ai/mcp/servers/xyuai/mimo-voice/badges/score.svg)](https://glama.ai/mcp/servers/xyuai/mimo-voice)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8?style=flat-square)](./LICENSE)
[![Rust 1.88+](https://img.shields.io/badge/Rust-1.88%2B%20Single%20Binary-a78bfa?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)

[English](./README.md) | 简体中文

</div>

---

## 为什么选择 `mimo-voice`？

**单个原生二进制 · 无需 Python、Node.js、OpenSSL 或 FFmpeg。**

- **纯 Rust SRT 时间轴批量配音与混音拼轨（`dub --mix`）**：直接读取 `.srt` 字幕或 `[冰糖 | 轻快] 台词` 多角色剧本，按毫秒级时间轴自动补静音合成一条完整 `master.wav` 音轨，自动标记超出字幕窗口的片段，支持 SHA-256 指纹校验的可靠 `--resume` 与零调用成本的 `--dry-run` 预演。
- **真低延迟流式输出管道（`say --stream --stdout`）**：边接收 SSE 音频分片边直接输出到 `stdout`（诊断日志走 `stderr`）。**流式管道推荐使用 `-f pcm16`**，WAV/MP3 容器流式拼接为实验性支持。
- **全套 MiMo-V2.5 语音能力**：内置多音色合成（`say`）、自然语言声音设计（`design`）、参考音频声音克隆（`clone`，原始文件 ≤ 7.5 MiB / Base64 ≤ 10 MiB）与 **MiMo-V2.5-ASR** 语音转写（`asr`，支持中英混说、粤语/吴语/闽南语/四川话、歌词与嘈杂环境）。
- **沙箱化并发 MCP Server（`mimo-voice mcp --workspace ./audio`）**：暴露 6 个工具（`mimo_tts`、`mimo_voice_design`、`mimo_voice_clone`、`mimo_asr`、`mimo_dub`、`mimo_voices`），严格限制文件读写边界防路径穿越与符号链接逃逸，默认生成唯一文件名防覆盖，支持并发 `ping` 与任务取消。
- **一键诊断（`mimo-voice doctor`）**：查看配置文件、脱敏后的 API Key 来源、生效端点优先级与目录写权限。

> **隐私与计费提示**：`asr` / `clone` 的本地音频以及 `dub` 的字幕/脚本台词都会发送至小米 MiMo 云端 API；请求将按你的 Token Plan 或按量计费消耗额度，请确保声音克隆样本已获得合法授权。

---

## 快速开始

```powershell
# 设置 API Key（tp- 开头自动路由 Token Plan CN，其余默认按量 api.xiaomimimo.com）
$env:MIMO_API_KEY = "tp-your-key-here"

# 0. 检查配置与端点路由
mimo-voice doctor

# 1. SRT 字幕批量多角色配音 + 纯 Rust 时间轴拼出完整 WAV 音轨
mimo-voice dub ./demo.srt --dry-run --mix ./master.wav
mimo-voice dub ./demo.srt -o ./clips --resume --mix ./master.wav -j 3

# 2. 内置音色合成 & 真流式输出管道
mimo-voice say "你好，欢迎使用 mimo-voice！" -v 冰糖 -i "轻快愉悦" -o hello.wav
echo "构建完成" | mimo-voice say - --stream --stdout -f pcm16 -v 冰糖 > out.pcm

# 3. 声音设计 & 声音克隆
mimo-voice design "今晚的月色真美。" --voice-prompt "温柔清澈的二次元少女声线" -o sakura.wav
mimo-voice clone "这是克隆出来的音色测试。" --sample ./ref.wav -o cloned.wav

# 4. 语音转文字（ASR）
mimo-voice asr ./meeting.mp3 -o transcript.txt
```

---

## 接入 AI 编程助手（沙箱化 MCP Server）

建议始终通过 `--workspace` 指定独立音频目录，限制 Agent 仅在该目录内读写文件（拦截路径穿越、UNC/ADS 路径与符号链接）。默认以**严格禁覆盖模式**运行（除非服务端显式加 `--allow-overwrite`，否则工具参数传 `overwrite: true` 也会被拒）；`mimo_dub` 限定 `.srt`/`.txt`/`.md`（≤ 256 KiB、≤ 100 条 cue）并在 WAV 混音分配前强制执行时长与内存预算：

### 在 Glama MCP 目录在线查看与调试

<a href="https://glama.ai/mcp/servers/xyuai/mimo-voice">
  <img width="380" height="200" src="https://glama.ai/mcp/servers/xyuai/mimo-voice/badges/card.svg" alt="mimo-voice MCP server" />
</a>

`mimo-voice` 已收录至 [Glama MCP 目录](https://glama.ai/mcp/servers/xyuai/mimo-voice)，本地安装前你可以直接：

- 在 [Glama（`xyuai/mimo-voice`）](https://glama.ai/mcp/servers/xyuai/mimo-voice) 浏览工具定义与质量评分；
- 使用 [Glama MCP Inspector](https://glama.ai/mcp/inspector) 在线测试 MCP 协议。

### Codex CLI（`~/.codex/config.toml`）

```toml
[mcp_servers.mimo-voice]
command = "mimo-voice"
args = ["mcp", "--workspace", "D:/audio-workspace"]

[mcp_servers.mimo-voice.env]
MIMO_API_KEY = "tp-your-key-here"
```

### Claude Code / Cursor（`mcp.json`）

```json
{
  "mcpServers": {
    "mimo-voice": {
      "command": "mimo-voice",
      "args": ["mcp", "--workspace", "D:/audio-workspace"],
      "env": {
        "MIMO_API_KEY": "tp-your-key-here"
      }
    }
  }
}
```

---

## 开源协议

MIT © [xyuai](https://github.com/xyuai)
