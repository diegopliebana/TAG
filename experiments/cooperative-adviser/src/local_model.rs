//! A bounded, native-only HTTP client for a llama.cpp server on this machine.

use crate::{Advice, Game, Result};
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::time::Duration;

const MAX_RESPONSE_BYTES: u64 = 128 * 1024;
const PROMPT_VERSION: u32 = 1;

/// Connection and generation settings for one game-start advice request.
#[derive(Clone, Debug)]
pub struct LocalModel {
    pub port: u16,
    pub model: String,
    pub timeout: Duration,
    pub max_tokens: u32,
}

impl Default for LocalModel {
    fn default() -> Self {
        Self {
            // Avoid 8080, which serve-browser.ps1 uses.
            port: 8081,
            model: "adviser-qwen3-4b".into(),
            timeout: Duration::from_secs(120),
            // Leaves room for models that think before answering.
            max_tokens: 2048,
        }
    }
}

impl LocalModel {
    /// Ask the server for one common-public message and validate its text.
    pub fn advise(&self, game: Game, public_view: &Value, seed: u64) -> Result<Advice> {
        if self.port == 0 || self.timeout.is_zero() || self.max_tokens == 0 {
            return Err("local model port, timeout and token limit must be positive".into());
        }
        if self.model.trim().is_empty() || self.model.chars().any(char::is_control) {
            return Err(
                "local model name must be nonblank and contain no control characters".into(),
            );
        }
        if public_view.get("version").and_then(Value::as_u64)
            != Some(u64::from(crate::public_view::VIEW_VERSION))
            || public_view.get("game").and_then(Value::as_str) != Some(game.id())
        {
            return Err("local model request needs the matching common-public view".into());
        }
        let body = json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You advise a cooperative tabletop-game team. Use only the supplied common-public game information. Give one short, actionable suggestion available to all players. Do not claim to know hidden cards, hands or deck order. If the view is insufficient, say what is uncertain."},
                {"role": "user", "content": format!("Game: {}\nCommon-public view (JSON, version {}):\n{}\nGive advice for the team in at most three sentences.", game.id(), PROMPT_VERSION, serde_json::to_string(public_view)?)}
            ],
            "stream": false,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            // llama.cpp uses -1 as its automatic seed. Map the reported u64
            // game seed to a nonnegative, explicit sampler seed.
            "seed": seed % (i32::MAX as u64),
        });
        let body = serde_json::to_vec(&body)?;
        let address = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), self.port);
        let mut stream = TcpStream::connect_timeout(&address, self.timeout)?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;
        write!(
            stream,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            body.len()
        )?;
        stream.write_all(&body)?;
        stream.flush()?;
        let mut response = Vec::new();
        stream
            .take(MAX_RESPONSE_BYTES + 1)
            .read_to_end(&mut response)?;
        if response.len() as u64 > MAX_RESPONSE_BYTES {
            return Err("local model HTTP response exceeds 128 KiB".into());
        }
        let reply = parse_http_response(&response)?;
        let value: Value = serde_json::from_slice(reply)?;
        let choice = value
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|items| items.first())
            .ok_or("local model response has no choice")?;
        if choice.get("finish_reason").and_then(Value::as_str) == Some("length") {
            return Err("local model response reached its token limit".into());
        }
        let text = choice
            .pointer("/message/content")
            .and_then(Value::as_str)
            .ok_or("local model response has no text content")?;
        Advice::from_text(
            text.to_owned(),
            format!("llama.cpp:{}:prompt-v{PROMPT_VERSION}", self.model),
        )
    }
}

fn parse_http_response(response: &[u8]) -> Result<&[u8]> {
    let split = response
        .windows(4)
        .position(|part| part == b"\r\n\r\n")
        .ok_or("local model HTTP response has no header terminator")?;
    let headers = std::str::from_utf8(&response[..split])?;
    let status = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|number| number.parse::<u16>().ok())
        .ok_or("local model HTTP response has no status code")?;
    if status != 200 {
        return Err(format!("local model server returned HTTP {status}").into());
    }
    let body = &response[split + 4..];
    if headers.lines().skip(1).any(|line| {
        line.split_once(':').is_some_and(|(key, value)| {
            key.eq_ignore_ascii_case("transfer-encoding")
                && value.to_ascii_lowercase().contains("chunked")
        })
    }) {
        return Err(
            "local model sent chunked HTTP; use a llama.cpp server with Content-Length".into(),
        );
    }
    if let Some(length) = headers.lines().skip(1).find_map(|line| {
        line.split_once(':').and_then(|(key, value)| {
            key.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().ok())
                .flatten()
        })
    }) && body.len() != length
    {
        return Err("local model HTTP response length does not match Content-Length".into());
    }
    Ok(body)
}
