use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener};
use std::process::Command;
use std::thread;
use std::time::Duration;
use tag_cooperative_adviser::Game;
use tag_cooperative_adviser::Trace;
use tag_cooperative_adviser::local_model::LocalModel;
use tag_cooperative_adviser::public_view::VIEW_VERSION;

fn one_reply(body: &str) -> (u16, thread::JoinHandle<Value>) {
    let listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let body = body.to_owned();
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut first = String::new();
        reader.read_line(&mut first).unwrap();
        assert_eq!(first, "POST /v1/chat/completions HTTP/1.1\r\n");
        let mut length = None;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" {
                break;
            }
            if let Some((key, value)) = line.split_once(':')
                && key.eq_ignore_ascii_case("content-length")
            {
                length = Some(value.trim().parse::<usize>().unwrap());
            }
        }
        let mut request = vec![0; length.unwrap()];
        reader.read_exact(&mut request).unwrap();
        write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
        stream.write_all(body.as_bytes()).unwrap();
        stream.shutdown(std::net::Shutdown::Write).unwrap();
        serde_json::from_slice(&request).unwrap()
    });
    (port, handle)
}

#[test]
fn request_contains_only_supplied_public_view_and_checks_reply() {
    let (port, server) = one_reply(
        r#"{"choices":[{"message":{"content":"Preserve a useful move."},"finish_reason":"stop"}]}"#,
    );
    let client = LocalModel {
        port,
        ..Default::default()
    };
    let view = json!({"version": VIEW_VERSION, "game": "thegame", "public": {"turn": 1}});
    let advice = client.advise(Game::TheGame, &view, 41).unwrap();
    assert_eq!(advice.text, "Preserve a useful move.");
    assert_eq!(advice.public_view_version, VIEW_VERSION);
    let request = server.join().unwrap();
    assert_eq!(request["model"], "adviser-qwen3-4b");
    assert_eq!(request["seed"], 41);
    assert_eq!(request["stream"], false);
    let prompt = request["messages"][1]["content"].as_str().unwrap();
    assert!(prompt.contains("\"turn\":1"));
    assert!(!prompt.contains("private_hand"));
}

#[test]
fn rejects_truncated_or_blank_model_output() {
    for (response, expected) in [
        (
            r#"{"choices":[{"message":{"content":"unfinished"},"finish_reason":"length"}]}"#,
            "token limit",
        ),
        (
            r#"{"choices":[{"message":{"content":"  "},"finish_reason":"stop"}]}"#,
            "advice must contain",
        ),
    ] {
        let (port, server) = one_reply(response);
        let view = json!({"version": VIEW_VERSION, "game": "hanabi"});
        let error = LocalModel {
            port,
            ..Default::default()
        }
        .advise(Game::Hanabi, &view, 41)
        .unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
        server.join().unwrap();
    }
}

#[test]
fn cli_records_local_response_and_replays_without_server() {
    let exe = env!("CARGO_BIN_EXE_tag-cooperative-adviser");
    for game in ["thegame", "hanabi", "pandemic"] {
        let (port, server) = one_reply(
            r#"{"choices":[{"message":{"content":"Keep the common resources flexible."},"finish_reason":"stop"}]}"#,
        );
        let trace_path = std::env::temp_dir().join(format!(
            "tag-adviser-local-{game}-{}.json",
            std::process::id()
        ));
        let run = Command::new(exe)
            .args([
                "--game",
                game,
                "--players",
                "2",
                "--seed",
                "41",
                "--adviser",
                "local",
                "--model-port",
                &port.to_string(),
                "--trace",
                trace_path.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{game}: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        let request = server.join().unwrap();
        let prompt = request["messages"][1]["content"].as_str().unwrap();
        assert!(prompt.contains(game));
        assert!(prompt.contains("Common-public view"));
        let trace = Trace::read(&trace_path).unwrap();
        assert_eq!(
            trace.advice.as_ref().unwrap().text,
            "Keep the common resources flexible."
        );
        assert_eq!(
            trace.advice.as_ref().unwrap().public_view["version"],
            VIEW_VERSION
        );
        let replay = Command::new(exe)
            .args(["--replay", trace_path.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            replay.status.success(),
            "{game}: {}",
            String::from_utf8_lossy(&replay.stderr)
        );
        std::fs::remove_file(trace_path).unwrap();
    }
}
