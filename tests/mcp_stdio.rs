use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

use serde_json::{Value, json};

#[test]
fn real_stdio_mcp_subprocess_handshake_ping_and_voices() {
    let dir = tempfile::tempdir().unwrap();
    let bin = env!("CARGO_BIN_EXE_mimo-voice");

    let mut child = Command::new(bin)
        .args(["mcp", "--workspace", &dir.path().display().to_string()])
        .env("MIMO_API_KEY", "tp-subprocess-smoke")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn mimo-voice mcp");

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);

    let send = |stdin: &mut std::process::ChildStdin, val: Value| {
        writeln!(stdin, "{val}").unwrap();
        stdin.flush().unwrap();
    };
    let recv = |reader: &mut BufReader<std::process::ChildStdout>| -> Value {
        let mut line = String::new();
        let n = reader.read_line(&mut line).unwrap();
        assert!(n > 0, "unexpected EOF from mimo-voice mcp stdout");
        serde_json::from_str(&line).expect("stdout line must be clean JSON-RPC")
    };

    // 1. initialize
    send(
        &mut stdin,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26" }
        }),
    );
    let init_resp = recv(&mut reader);
    assert_eq!(init_resp["id"], 1);
    assert_eq!(init_resp["result"]["protocolVersion"], "2025-03-26");

    // 2. tools/list BEFORE notifications/initialized must return -32002
    send(
        &mut stdin,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
    );
    let pre_resp = recv(&mut reader);
    assert_eq!(pre_resp["error"]["code"], -32002);

    // 3. notifications/initialized -> Ready (emits no response)
    send(
        &mut stdin,
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
    );

    // 4. ping
    send(
        &mut stdin,
        json!({ "jsonrpc": "2.0", "id": 3, "method": "ping" }),
    );
    let ping_resp = recv(&mut reader);
    assert_eq!(ping_resp["id"], 3);
    assert!(ping_resp["result"].is_object());

    // 5. tools/call mimo_voices
    send(
        &mut stdin,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": { "name": "mimo_voices", "arguments": {} }
        }),
    );
    let voices_resp = recv(&mut reader);
    assert_eq!(voices_resp["id"], 4);
    assert_eq!(voices_resp["result"]["isError"], false);
    let body: Value = serde_json::from_str(
        voices_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(body["allow_overwrite"], false);
    assert_eq!(body["models"]["asr"], "mimo-v2.5-asr");

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success());
}

#[test]
fn real_stdio_mcp_subprocess_works_without_api_key() {
    let dir = tempfile::tempdir().unwrap();
    let empty_home = tempfile::tempdir().unwrap();
    let bin = env!("CARGO_BIN_EXE_mimo-voice");

    let mut child = Command::new(bin)
        .args(["mcp", "--workspace", &dir.path().display().to_string()])
        .env_remove("MIMO_API_KEY")
        .env_remove("XIAOMI_MIMO_API_KEY")
        .env("MIMO_CONFIG", empty_home.path().join("config.toml"))
        .env("HOME", empty_home.path())
        .env("USERPROFILE", empty_home.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn keyless mimo-voice mcp");

    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);

    let send = |stdin: &mut std::process::ChildStdin, val: Value| {
        writeln!(stdin, "{val}").unwrap();
        stdin.flush().unwrap();
    };
    let recv = |reader: &mut BufReader<std::process::ChildStdout>| -> Value {
        let mut line = String::new();
        let n = reader.read_line(&mut line).unwrap();
        assert!(n > 0, "unexpected EOF from keyless mimo-voice mcp stdout");
        serde_json::from_str(&line).expect("stdout line must be clean JSON-RPC")
    };

    send(
        &mut stdin,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "protocolVersion": "2025-03-26" }
        }),
    );
    let init = recv(&mut reader);
    assert_eq!(init["result"]["protocolVersion"], "2025-03-26");

    send(
        &mut stdin,
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
    );

    send(
        &mut stdin,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
    );
    let list = recv(&mut reader);
    assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 6);

    send(
        &mut stdin,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": { "name": "mimo_voices", "arguments": {} }
        }),
    );
    let voices = recv(&mut reader);
    assert_eq!(voices["result"]["isError"], false);
    let body: Value =
        serde_json::from_str(voices["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(body["api_key_configured"], false);

    send(
        &mut stdin,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": { "name": "mimo_tts", "arguments": { "text": "hello" } }
        }),
    );
    let tts = recv(&mut reader);
    assert_eq!(tts["result"]["isError"], true);
    assert!(
        tts["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("MIMO_API_KEY")
    );

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success());
}
