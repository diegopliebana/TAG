use super::{BrowserEngine, files::file, send};
use serde_json::{Value, json};

fn create(engine: &mut BrowserEngine, seats: usize) -> Value {
    let reply = send(
        engine,
        "0",
        None,
        json!({"type":"create","game":"hanabi",
        "parameters":{"seed":"42","first_player":0},
        "controllers":(0..seats).map(|_| json!({"kind":"human"})).collect::<Vec<_>>()}),
    );
    assert!(reply["error"].is_null(), "{reply}");
    reply["view"].clone()
}

#[test]
fn hidden_hands_clue_and_exact_files() {
    let mut engine = BrowserEngine::new();
    let first = create(&mut engine, 2);
    let hands = &first["board"]["hanabi"]["hands"];
    assert_eq!(hands[0], json!([null, null, null, null, null]));
    assert!(hands[1][0]["color"].is_string());
    assert_eq!(first["outcome_score"]["values"], json!([0.0]));
    let clue = first["actions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a.get("Clue").is_some())
        .unwrap()
        .clone();
    let moved = send(
        &mut engine,
        "1",
        first["position_version"].as_str(),
        json!({"type":"human_move","actor":0,"action":clue}),
    );
    assert!(moved["error"].is_null(), "{moved}");
    let view = &moved["view"];
    assert_eq!(view["observer"], 1);
    assert_eq!(
        view["board"]["hanabi"]["hands"][1],
        json!(
            hands[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|_| Value::Null)
                .collect::<Vec<_>>()
        )
    );
    assert_eq!(view["board"]["hanabi"]["clues"], 7);
    assert_eq!(
        view["board"]["hanabi"]["clue_history"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let history = send(
        &mut engine,
        "1",
        None,
        json!({"type":"history","branch":0,"cursor":0}),
    );
    assert!(history["error"].is_null(), "{history}");
    assert!(history["view"]["read_only"].as_bool().unwrap());
    assert_eq!(history["view"]["board"]["hanabi"]["clues"], 8);
    let fork = send(
        &mut engine,
        "1",
        view["position_version"].as_str(),
        json!({"type":"fork","branch":0,"cursor":1,"replacements":[null,null]}),
    );
    assert!(fork["error"].is_null(), "{fork}");
    assert_eq!(
        fork["view"]["board"]["hanabi"]["clue_history"],
        view["board"]["hanabi"]["clue_history"]
    );
    let public = send(
        &mut engine,
        "1",
        view["position_version"].as_str(),
        json!({"type":"presentation","observer":null,"public_only":true,"reveal_hidden_information":false}),
    );
    assert!(public["error"].is_null(), "{public}");
    assert!(public["view"]["actions"].as_array().unwrap().is_empty());
    assert!(
        public["view"]["board"]["hanabi"]["hands"]
            .as_array()
            .unwrap()
            .iter()
            .all(|hand| hand.as_array().unwrap().iter().all(Value::is_null))
    );
    let revealed = send(
        &mut engine,
        "1",
        view["position_version"].as_str(),
        json!({"type":"presentation","observer":null,"public_only":true,"reveal_hidden_information":true}),
    );
    assert!(revealed["error"].is_null(), "{revealed}");
    assert!(revealed["view"]["board"]["hanabi"]["privileged_hands"][0][0]["color"].is_string());
    assert!(revealed["view"]["board"]["hanabi"]["privileged_deck"].is_array());
    for scope in ["state", "branch", "session"] {
        let saved = file(
            &mut engine,
            "1",
            json!({"type":"export","scope":scope,"cursor":view["cursor"],"delay_ms":0}),
            "",
        );
        assert!(saved["error"].is_null(), "{saved}");
        let mut restored = BrowserEngine::new();
        let imported = file(
            &mut restored,
            "0",
            json!({"type":"import","controllers":if scope == "state" {
            json!([{"kind":"human"},{"kind":"human"}]) } else { Value::Null }}),
            saved["text"].as_str().unwrap(),
        );
        assert!(imported["error"].is_null(), "{imported}");
        assert_eq!(
            imported["live_view"]["board"]["hanabi"]["clue_history"],
            view["board"]["hanabi"]["clue_history"]
        );
    }
}

#[test]
fn clue_aware_ai_plays_on_all_seat_counts() {
    for seats in 2..=5 {
        let mut engine = BrowserEngine::new();
        let created = send(
            &mut engine,
            "0",
            None,
            json!({"type":"create","game":"hanabi",
            "parameters":{"seed":"42","first_player":0},
            "controllers":(0..seats).map(|seat| json!({"kind":"hanabi_clue_aware","seed":(seat+10).to_string()})).collect::<Vec<_>>()}),
        );
        assert!(created["error"].is_null(), "{created}");
        let mut view = created["view"].clone();
        for _ in 0..3 {
            let prepared = send(
                &mut engine,
                "1",
                view["position_version"].as_str(),
                json!({"type":"prepare_ai"}),
            );
            assert!(prepared["error"].is_null(), "{prepared}");
            let committed = send(
                &mut engine,
                "1",
                view["position_version"].as_str(),
                json!({"type":"commit_ai","proposal":prepared["proposal"]["id"]}),
            );
            assert!(committed["error"].is_null(), "{committed}");
            view = committed["view"].clone();
        }
        assert_eq!(view["board"]["hanabi"]["turns_completed"], 3);
    }
}
