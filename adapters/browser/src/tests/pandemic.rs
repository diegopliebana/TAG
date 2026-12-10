use super::{BrowserEngine, files::file, send};
use serde_json::{Value, json};
use tag_rust::core::{ForwardModel, PlayerId};
use tag_rust::games::pandemic::{Card, Event, HandVisibility, PandemicForwardModel, Parameters};

#[test]
fn exported_neural_model_moves_and_rejects_mismatched_visibility() {
    let Ok(path) = std::env::var("TAG_PANDEMIC_MODEL") else {
        return;
    };
    let text = std::fs::read_to_string(path).unwrap();
    let mut engine = BrowserEngine::new();
    let loaded = file(&mut engine, "0", json!({"type":"load_model"}), &text);
    assert!(loaded["error"].is_null(), "{loaded}");
    let model_id = &loaded["text"];
    let neural = json!({"kind":"neural_mcts","seed":"17","model_id":model_id,
        "bindings":{"value":"network_value","policy":"network_policy",
            "value_observers":"deciding_player"},
        "configuration":{"schema_version":1,"tree_policy":"puct",
            "rollout_length":0,"budgets":{"iterations":2},
            "value_completion":"require_full_vector",
            "state_evaluator":{"name":"network_value"},
            "puct_preferences":{"source":"probabilities",
                "evaluator":{"name":"network_policy"}}}});
    let document: Value = serde_json::from_str(&text).unwrap();
    let hands = if document["contract"]["identity"]["configuration"][0][1] == "open" {
        "Open"
    } else {
        "Closed"
    };
    let other = if hands == "Open" { "Closed" } else { "Open" };
    let wrong = send(
        &mut engine,
        "0",
        None,
        json!({"type":"create","game":"pandemic","parameters":{"seed":"42","hands":other},
            "controllers":[neural.clone(),neural.clone()]}),
    );
    assert_eq!(wrong["error"]["code"], "invalid_setup");
    let view = create(&mut engine, hands, json!([neural.clone(), neural]));
    let version = view["position_version"].as_str().unwrap();
    let mut prepared = send(
        &mut engine,
        "1",
        Some(version),
        json!({"type":"prepare_ai"}),
    );
    for _ in 0..100 {
        if prepared["proposal"]["pending"] != true {
            break;
        }
        prepared = send(
            &mut engine,
            "1",
            Some(version),
            json!({"type":"poll_ai","proposal":prepared["proposal"]["id"]}),
        );
    }
    assert!(prepared["error"].is_null(), "{prepared}");
    assert_ne!(prepared["proposal"]["pending"], true, "{prepared}");
    let committed = send(
        &mut engine,
        "1",
        Some(version),
        json!({"type":"commit_ai","proposal":prepared["proposal"]["id"]}),
    );
    assert!(committed["error"].is_null(), "{committed}");
    assert_ne!(
        committed["view"]["position_version"],
        view["position_version"]
    );
    let view = &committed["view"];
    let saved = file(
        &mut engine,
        "1",
        json!({"type":"export","scope":"session","cursor":view["cursor"],"delay_ms":0}),
        "",
    );
    assert!(saved["error"].is_null(), "{saved}");
    let mut restored = BrowserEngine::new();
    let imported = file(
        &mut restored,
        "0",
        json!({"type":"import","controllers":null}),
        saved["text"].as_str().unwrap(),
    );
    assert!(imported["error"].is_null(), "{imported}");
    assert_eq!(imported["view"]["board"], view["board"]);
    assert_eq!(imported["view"]["controllers"], view["controllers"]);
}

fn create(engine: &mut BrowserEngine, hands: &str, controllers: Value) -> Value {
    let reply = send(
        engine,
        "0",
        None,
        json!({"type":"create","game":"pandemic",
        "parameters":{"seed":"42","hands":hands},"controllers":controllers}),
    );
    assert!(reply["error"].is_null(), "{reply}");
    reply["view"].clone()
}

#[test]
fn closed_hands_and_forecast_free_spectator_view() {
    let mut engine = BrowserEngine::new();
    let view = create(
        &mut engine,
        "Closed",
        json!([{"kind":"human"},{"kind":"human"}]),
    );
    assert_eq!(
        view["board"]["pandemic"]["cities"]
            .as_array()
            .unwrap()
            .len(),
        48
    );
    assert_eq!(view["board"]["pandemic"]["infection_rate_index"], 0);
    assert_eq!(view["board"]["pandemic"]["infection_rate"], 2);
    assert_eq!(
        view["board"]["pandemic"]["infection_rate_track"],
        json!([2, 2, 2, 3, 3, 4, 4])
    );
    assert_eq!(
        view["board"]["pandemic"]["visible_hands"][view["observer"].as_u64().unwrap() as usize]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    assert_eq!(
        view["board"]["pandemic"]["visible_hands"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|hand| !hand.is_null())
            .count(),
        1
    );
    let public = send(
        &mut engine,
        "1",
        None,
        json!({"type":"presentation","observer":null,
        "public_only":true,"reveal_hidden_information":false}),
    );
    assert!(public["error"].is_null(), "{public}");
    assert_eq!(public["view"]["actions"], json!([]));
    assert!(
        public["view"]["board"]["pandemic"]["visible_hands"]
            .as_array()
            .unwrap()
            .iter()
            .all(Value::is_null)
    );
    for ordinary in [&view, &public["view"]] {
        for field in [
            "privileged_hands",
            "privileged_player_deck",
            "privileged_infection_deck",
        ] {
            assert!(ordinary["board"]["pandemic"].get(field).is_none());
        }
    }
    let reveal = send(
        &mut engine,
        "1",
        None,
        json!({"type":"presentation","observer":null,
        "public_only":true,"reveal_hidden_information":true}),
    );
    assert_eq!(
        reveal["view"]["board"]["pandemic"]["privileged_hands"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let native = PandemicForwardModel
        .init_state(
            &Parameters {
                seed: 42,
                hands: HandVisibility::Closed,
                fixed_roles: None,
            },
            2,
        )
        .unwrap();
    assert_eq!(
        reveal["view"]["board"]["pandemic"]["privileged_player_deck"],
        json!(native.privileged_player_deck())
    );
    assert_eq!(
        reveal["view"]["board"]["pandemic"]["privileged_infection_deck"],
        json!(native.privileged_infection_deck())
    );
    assert_eq!(
        reveal["view"]["board"]["pandemic"]["privileged_player_deck"]
            .as_array()
            .unwrap()
            .len(),
        view["board"]["pandemic"]["player_deck_count"]
            .as_u64()
            .unwrap() as usize
    );
    assert_eq!(
        reveal["view"]["board"]["pandemic"]["privileged_infection_deck"]
            .as_array()
            .unwrap()
            .len(),
        view["board"]["pandemic"]["infection_deck_count"]
            .as_u64()
            .unwrap() as usize
    );
    let hidden_again = send(
        &mut engine,
        "1",
        None,
        json!({"type":"presentation","observer":null,
        "public_only":true,"reveal_hidden_information":false}),
    );
    assert!(
        hidden_again["view"]["board"]["pandemic"]
            .get("privileged_player_deck")
            .is_none()
    );
    assert!(
        hidden_again["view"]["board"]["pandemic"]
            .get("privileged_infection_deck")
            .is_none()
    );
}

#[test]
fn forecast_preview_only_reaches_its_owner() {
    let (seed, owner) = (0..1000)
        .find_map(|seed| {
            let state = PandemicForwardModel
                .init_state(
                    &Parameters {
                        seed,
                        ..Parameters::default()
                    },
                    2,
                )
                .ok()?;
            let owner = state.public.active_player.index();
            state
                .privileged_hand(PlayerId::new(owner))
                .unwrap()
                .contains(&Card::Event(Event::Forecast))
                .then_some((seed, owner))
        })
        .unwrap();
    let mut engine = BrowserEngine::new();
    let created = send(
        &mut engine,
        "0",
        None,
        json!({"type":"create","game":"pandemic",
        "parameters":{"seed":seed.to_string(),"hands":"Closed"},
        "controllers":[{"kind":"human"},{"kind":"human"}]}),
    );
    assert!(created["error"].is_null(), "{created}");
    let mut view = created["view"].clone();
    for offset in 0..2 {
        let seat = (owner + offset) % 2;
        assert_eq!(view["actions"], json!(["Pass"]));
        let passed = send(
            &mut engine,
            "1",
            view["position_version"].as_str(),
            json!({"type":"human_move","actor":seat,"action":"Pass"}),
        );
        assert!(passed["error"].is_null(), "{passed}");
        view = passed["view"].clone();
    }
    let action = view["actions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|action| action["PlayEvent"]["event"] == "Forecast")
        .unwrap()
        .clone();
    let played = send(
        &mut engine,
        "1",
        view["position_version"].as_str(),
        json!({"type":"human_move","actor":owner,"action":action}),
    );
    assert!(played["error"].is_null(), "{played}");
    let forecast = &played["view"];
    assert_eq!(forecast["next_player"], owner);
    assert!(
        !forecast["board"]["pandemic"]["phase"]["Forecast"]["remaining"]
            .as_array()
            .unwrap()
            .is_empty()
    );
    let other = send(
        &mut engine,
        "1",
        None,
        json!({"type":"presentation","observer":1-owner,
        "public_only":false,"reveal_hidden_information":false}),
    );
    assert!(other["error"].is_null(), "{other}");
    assert_eq!(
        other["view"]["board"]["pandemic"]["phase"]["Forecast"]["remaining"],
        json!([])
    );
    assert_eq!(other["view"]["actions"], json!([]));
    let public = send(
        &mut engine,
        "1",
        None,
        json!({"type":"presentation","observer":null,
        "public_only":true,"reveal_hidden_information":false}),
    );
    assert_eq!(
        public["view"]["board"]["pandemic"]["phase"]["Forecast"]["remaining"],
        json!([])
    );
}

#[test]
fn state_and_recording_restore_exact_random_continuation() {
    let mut original = BrowserEngine::new();
    let mut view = create(
        &mut original,
        "Closed",
        json!([{"kind":"random","seed":"7"},{"kind":"random","seed":"9"}]),
    );
    for _ in 0..10 {
        let proposed = send(
            &mut original,
            "1",
            view["position_version"].as_str(),
            json!({"type":"prepare_ai"}),
        );
        assert!(proposed["error"].is_null(), "{proposed}");
        let next = send(
            &mut original,
            "1",
            view["position_version"].as_str(),
            json!({"type":"commit_ai","proposal":proposed["proposal"]["id"]}),
        );
        assert!(next["error"].is_null(), "{next}");
        view = next["view"].clone();
    }
    for scope in ["state", "branch", "session"] {
        let saved = file(
            &mut original,
            "1",
            json!({"type":"export","scope":scope,
            "cursor":view["cursor"],"delay_ms":0}),
            "",
        );
        assert!(saved["error"].is_null(), "{saved}");
        let mut restored = BrowserEngine::new();
        let controllers = if scope == "state" {
            json!([{"kind":"random","seed":"7"},{"kind":"random","seed":"9"}])
        } else {
            Value::Null
        };
        let loaded = file(
            &mut restored,
            "0",
            json!({"type":"import","controllers":controllers}),
            saved["text"].as_str().unwrap(),
        );
        assert!(loaded["error"].is_null(), "{loaded}");
        assert_eq!(loaded["live_view"]["board"], view["board"]);
        assert_eq!(loaded["live_view"]["actions"], view["actions"]);
        if scope != "state" {
            let a = send(
                &mut original,
                "1",
                view["position_version"].as_str(),
                json!({"type":"prepare_ai"}),
            );
            let b = send(
                &mut restored,
                "1",
                loaded["live_view"]["position_version"].as_str(),
                json!({"type":"prepare_ai"}),
            );
            assert_eq!(a["proposal"]["action"], b["proposal"]["action"]);
            let _ = send(
                &mut original,
                "1",
                view["position_version"].as_str(),
                json!({"type":"discard_ai","proposal":a["proposal"]["id"]}),
            );
        }
    }
}

#[test]
fn saves_cover_player_draw_epidemic_and_infection_phases() {
    let mut engine = BrowserEngine::new();
    let mut view = create(
        &mut engine,
        "Open",
        json!([{"kind":"random","seed":"17"},{"kind":"random","seed":"19"}]),
    );
    let mut saw_epidemic = false;
    let mut saw_infection = false;
    for step in 0..250 {
        if view["next_player"].is_null() {
            break;
        }
        let proposed = send(
            &mut engine,
            "1",
            view["position_version"].as_str(),
            json!({"type":"prepare_ai"}),
        );
        assert!(proposed["error"].is_null(), "{proposed}");
        let next = send(
            &mut engine,
            "1",
            view["position_version"].as_str(),
            json!({"type":"commit_ai","proposal":proposed["proposal"]["id"]}),
        );
        assert!(next["error"].is_null(), "{next}");
        view = next["view"].clone();
        let p = &view["board"]["pandemic"];
        saw_epidemic |= p["infection_rate_index"].as_u64().unwrap() > 0;
        saw_infection |= p["turn_number"].as_u64().unwrap() > 0;
        if step % 10 == 0 || saw_epidemic && saw_infection {
            let saved = file(
                &mut engine,
                "1",
                json!({"type":"export","scope":"state","cursor":view["cursor"],"delay_ms":0}),
                "",
            );
            assert!(saved["error"].is_null(), "{saved}");
            let mut restored = BrowserEngine::new();
            let loaded = file(
                &mut restored,
                "0",
                json!({"type":"import","controllers":[{"kind":"human"},{"kind":"human"}]}),
                saved["text"].as_str().unwrap(),
            );
            assert!(loaded["error"].is_null(), "step {step}: {loaded}");
            for field in [
                "cities",
                "player_deck_count",
                "infection_deck_count",
                "infection_rate_index",
                "turn_number",
                "outbreaks",
                "phase",
            ] {
                assert_eq!(
                    loaded["live_view"]["board"]["pandemic"][field],
                    view["board"]["pandemic"][field],
                    "step {step}: {field}"
                );
            }
        }
        if saw_epidemic && saw_infection {
            break;
        }
    }
    assert!(saw_epidemic && saw_infection);
}

#[test]
fn random_two_and_four_seat_games_finish_with_shared_result() {
    for seats in [2, 4] {
        let mut engine = BrowserEngine::new();
        let controllers = (0..seats)
            .map(|seat| json!({"kind":"random","seed":(seat+7).to_string()}))
            .collect::<Vec<_>>();
        let mut view = create(&mut engine, "Open", json!(controllers));
        let mut steps = 0;
        while !view["next_player"].is_null() {
            let proposed = send(
                &mut engine,
                "1",
                view["position_version"].as_str(),
                json!({"type":"prepare_ai"}),
            );
            assert!(proposed["error"].is_null(), "{proposed}");
            let next = send(
                &mut engine,
                "1",
                view["position_version"].as_str(),
                json!({"type":"commit_ai","proposal":proposed["proposal"]["id"]}),
            );
            assert!(next["error"].is_null(), "{next}");
            view = next["view"].clone();
            steps += 1;
            assert!(steps < 5000, "Pandemic browser game did not finish");
        }
        assert!(matches!(
            view["board"]["outcome"]["kind"].as_str(),
            Some("team_loss" | "shared_win")
        ));
        assert!(
            view["results"]
                .as_array()
                .unwrap()
                .windows(2)
                .all(|pair| pair[0] == pair[1])
        );
        let saved = file(
            &mut engine,
            "1",
            json!({"type":"export","scope":"state","cursor":view["cursor"],"delay_ms":0}),
            "",
        );
        assert!(saved["error"].is_null(), "{saved}");
        let mut restored = BrowserEngine::new();
        let controllers = (0..seats)
            .map(|_| json!({"kind":"human"}))
            .collect::<Vec<_>>();
        let loaded = file(
            &mut restored,
            "0",
            json!({"type":"import","controllers":controllers}),
            saved["text"].as_str().unwrap(),
        );
        assert!(loaded["error"].is_null(), "{loaded}");
        assert_eq!(
            loaded["live_view"]["board"]["outcome"],
            view["board"]["outcome"]
        );
    }
}
