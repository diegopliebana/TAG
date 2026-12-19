use serde::Serialize;
use serde_json::Value;
use std::error::Error;
use std::path::Path;
use std::process::Command;
use tag_cooperative_adviser::{
    Advice, AdviceRecipient, Game, MatchSettings, Result, RunOptions, Trace, agent_seed,
    hanabi_public, pandemic_public, run_match, thegame_public,
};
use tag_rust::agents::{Agent, RandomAgent};
use tag_rust::core::ForwardModel;
use tag_rust::core::PlayerId;
use tag_rust::core::checkpoint::Checkpoint;
use tag_rust::core::random::SimulationRng;
use tag_rust::core::simulation::SimulationModel;
use tag_rust::games::{hanabi, pandemic, thegame};
use tag_rust::replay::PersistableGame;
use tag_rust::runner::run_game;

fn compare_runs<F, V, C>(
    model: &F,
    initial: F::State,
    game: Game,
    closed_hands: bool,
    public_view: V,
    chance: C,
) -> Result<()>
where
    F: PersistableGame,
    F::State: Clone + PartialEq + std::fmt::Debug,
    F::Action: Serialize,
    F::Error: Error + 'static,
    V: Fn(&F::State) -> Result<Value> + Copy,
    C: Fn(&F::State) -> String + Copy,
{
    let settings = MatchSettings {
        game,
        players: model.player_count(&initial),
        seed: 42,
        closed_hands,
    };
    let seeds = (0..settings.players)
        .map(|seat| agent_seed(42, seat))
        .collect::<Vec<_>>();
    let make_agents = || {
        seeds
            .iter()
            .copied()
            .map(RandomAgent::new)
            .collect::<Vec<_>>()
    };
    let mut baseline_state = initial.clone();
    let mut baseline_agents = make_agents();
    run_game(model, &mut baseline_state, &mut baseline_agents)?;

    let mut off_state = initial.clone();
    let mut off_agents = make_agents();
    let off = run_match(
        model,
        &mut off_state,
        &mut off_agents,
        RunOptions {
            settings: settings.clone(),
            agent_seeds: seeds.clone(),
            advice: None,
        },
        |_| panic!("the off path constructed an adviser view"),
        chance,
    )?;
    assert_eq!(baseline_state, off_state);
    assert!(off.advice.is_none());
    for (baseline, off) in baseline_agents.iter().zip(&off_agents) {
        assert_eq!(
            <RandomAgent as Agent<F>>::rng(baseline).snapshot(),
            <RandomAgent as Agent<F>>::rng(off).snapshot()
        );
    }

    let advice = Advice {
        text: "Consider public information.\n".into(),
        source: "fixture".into(),
        content_digest: tag_cooperative_adviser::digest(b"Consider public information.\n"),
        public_view_version: 1,
    };
    let mut on_state = initial;
    let mut on_agents = make_agents();
    let on = run_match(
        model,
        &mut on_state,
        &mut on_agents,
        RunOptions {
            settings,
            agent_seeds: seeds,
            advice: Some(&advice),
        },
        public_view,
        chance,
    )?;
    assert_eq!(off_state, on_state);
    assert_eq!(off.moves, on.moves);
    assert_eq!(off.results, on.results);
    assert_eq!(off.score, on.score);
    assert_eq!(off.chance_rng_after, on.chance_rng_after);
    assert_eq!(off.agent_rng_after, on.agent_rng_after);
    let event = on.advice.as_ref().expect("enabled advice event");
    assert_eq!(event.after_game_actions, 0);
    assert_eq!(
        event.recipients,
        (0..on.settings.players).collect::<Vec<_>>()
    );
    assert_eq!(event.text, advice.text);
    Ok(())
}

#[test]
fn static_delivery_preserves_all_three_games() -> Result<()> {
    let thegame_model = thegame::TheGameForwardModel;
    let thegame_state = thegame_model.init_state(
        &thegame::Parameters {
            seed: 42,
            ..Default::default()
        },
        2,
    )?;
    compare_runs(
        &thegame_model,
        thegame_state,
        Game::TheGame,
        false,
        thegame_public,
        |s| format!("{:?}", s.chance_snapshot()),
    )?;
    let hanabi_model = hanabi::HanabiForwardModel;
    let hanabi_state = hanabi_model.init_state(
        &hanabi::Parameters {
            seed: 42,
            ..Default::default()
        },
        2,
    )?;
    compare_runs(
        &hanabi_model,
        hanabi_state,
        Game::Hanabi,
        false,
        hanabi_public,
        |s| format!("{:?}", s.chance_snapshot()),
    )?;
    let pandemic_model = pandemic::PandemicForwardModel;
    let pandemic_state = pandemic_model.init_state(
        &pandemic::Parameters {
            seed: 42,
            hands: pandemic::HandVisibility::Closed,
            ..Default::default()
        },
        2,
    )?;
    compare_runs(
        &pandemic_model,
        pandemic_state,
        Game::Pandemic,
        true,
        pandemic_public,
        |s| format!("{:?}", s.chance_snapshot()),
    )?;
    let four_seat_state = pandemic_model.init_state(
        &pandemic::Parameters {
            seed: 42,
            hands: pandemic::HandVisibility::Closed,
            ..Default::default()
        },
        4,
    )?;
    compare_runs(
        &pandemic_model,
        four_seat_state,
        Game::Pandemic,
        true,
        pandemic_public,
        |s| format!("{:?}", s.chance_snapshot()),
    )?;
    Ok(())
}

#[test]
fn common_public_view_omits_sampled_hidden_hands() -> Result<()> {
    let thegame_model = thegame::TheGameForwardModel;
    let state = thegame_model.init_state(&thegame::Parameters::default(), 2)?;
    let original = thegame_public(&state)?;
    let view = thegame_model.observe(&state, PlayerId::new(0))?;
    let fork = thegame_model.simulation_fork(&view, &mut SimulationRng::new(8))?;
    assert_eq!(original, thegame_public(&fork)?);
    assert_ne!(
        state.privileged_hand(PlayerId::new(1))?,
        fork.privileged_hand(PlayerId::new(1))?
    );

    let hanabi_model = hanabi::HanabiForwardModel;
    let state = hanabi_model.init_state(&hanabi::Parameters::default(), 2)?;
    let original = hanabi_public(&state)?;
    let view = hanabi_model.observe(&state, PlayerId::new(0))?;
    let fork = hanabi_model.simulation_fork(&view, &mut SimulationRng::new(8))?;
    assert_eq!(original, hanabi_public(&fork)?);
    assert_ne!(
        state.privileged_hand(PlayerId::new(0))?,
        fork.privileged_hand(PlayerId::new(0))?
    );
    let public = hanabi_public(&state)?;
    assert!(public.get("hands").is_none());

    let pandemic_model = pandemic::PandemicForwardModel;
    let state = pandemic_model.init_state(
        &pandemic::Parameters {
            hands: pandemic::HandVisibility::Closed,
            ..Default::default()
        },
        2,
    )?;
    let original = pandemic_public(&state)?;
    let view = pandemic_model.observe(&state, PlayerId::new(0))?;
    let fork = pandemic_model.simulation_fork(&view, &mut SimulationRng::new(8))?;
    assert_eq!(original, pandemic_public(&fork)?);
    assert_ne!(
        state.privileged_hand(PlayerId::new(1)),
        fork.privileged_hand(PlayerId::new(1))
    );
    assert!(original.get("hands").is_none());
    Ok(())
}

#[test]
fn advice_file_and_recorded_event_survive_source_change() -> Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("advice")
        .join("hanabi.txt");
    let advice = Advice::from_file(&path)?;
    assert!(!advice.text.is_empty());
    let model = hanabi::HanabiForwardModel;
    let mut state = model.init_state(&hanabi::Parameters::default(), 2)?;
    let seeds = vec![agent_seed(0, 0), agent_seed(0, 1)];
    let mut agents = seeds
        .iter()
        .copied()
        .map(RandomAgent::new)
        .collect::<Vec<_>>();
    let trace = run_match(
        &model,
        &mut state,
        &mut agents,
        RunOptions {
            settings: MatchSettings {
                game: Game::Hanabi,
                players: 2,
                seed: 0,
                closed_hands: false,
            },
            agent_seeds: seeds,
            advice: Some(&advice),
        },
        tag_cooperative_adviser::public_view::hanabi,
        |s| format!("{:?}", s.chance_snapshot()),
    )?;
    let file = std::env::temp_dir().join(format!("tag-advice-{}.json", std::process::id()));
    trace.write(&file)?;
    let loaded = Trace::read(&file)?;
    std::fs::remove_file(file)?;
    let recorded = Advice::from_recorded(loaded.advice.as_ref().unwrap());
    assert_eq!(recorded.text, advice.text);
    assert_eq!(trace, loaded);
    Ok(())
}

#[test]
fn recipient_forwards_the_underlying_choice() -> Result<()> {
    let model = hanabi::HanabiForwardModel;
    let state = model.init_state(&hanabi::Parameters::default(), 2)?;
    let actor = PlayerId::new(0);
    let observation = model.observe(&state, actor)?;
    let actions = model.available_actions(&state, actor)?;
    let mut baseline = RandomAgent::new(19);
    let mut advised = RandomAgent::new(19);
    let expected = baseline.choose(&model, actor, &observation, &actions)?;
    let mut recipient = AdviceRecipient::new(&mut advised, "Public advice");
    assert_eq!(recipient.received_text(), "Public advice");
    assert_eq!(
        recipient.choose(&model, actor, &observation, &actions)?,
        expected
    );
    assert_eq!(
        <RandomAgent as Agent<hanabi::HanabiForwardModel>>::rng(&baseline).snapshot(),
        <RandomAgent as Agent<hanabi::HanabiForwardModel>>::rng(&advised).snapshot()
    );
    Ok(())
}

#[test]
fn cli_replays_recorded_advice_after_file_changes() -> Result<()> {
    let exe = env!("CARGO_BIN_EXE_tag-cooperative-adviser");
    let directory = std::env::temp_dir().join(format!("tag-advice-cli-{}", std::process::id()));
    std::fs::create_dir_all(&directory)?;
    let source = directory.join("source.txt");
    let trace_path = directory.join("trace.json");
    std::fs::write(&source, "Consider the public piles.\n")?;
    let created = Command::new(exe)
        .args([
            "--game",
            "thegame",
            "--players",
            "2",
            "--seed",
            "41",
            "--adviser",
            "static",
            "--advice-file",
        ])
        .arg(&source)
        .arg("--trace")
        .arg(&trace_path)
        .output()?;
    assert!(
        created.status.success(),
        "{}",
        String::from_utf8_lossy(&created.stderr)
    );
    let saved = Trace::read(&trace_path)?;
    assert_eq!(
        saved.advice.as_ref().unwrap().text,
        "Consider the public piles.\n"
    );
    std::fs::write(&source, "Changed advice.\n")?;
    let replayed = Command::new(exe)
        .arg("--replay")
        .arg(&trace_path)
        .output()?;
    assert!(
        replayed.status.success(),
        "{}",
        String::from_utf8_lossy(&replayed.stderr)
    );
    assert!(String::from_utf8(replayed.stdout)?.contains("Replay verified"));
    std::fs::remove_file(source)?;
    std::fs::remove_file(trace_path)?;
    std::fs::remove_dir(directory)?;
    Ok(())
}

#[test]
fn cli_off_mode_does_not_read_an_advice_file() -> Result<()> {
    let exe = env!("CARGO_BIN_EXE_tag-cooperative-adviser");
    let absent = std::env::temp_dir().join(format!("absent-tag-advice-{}.txt", std::process::id()));
    let off = Command::new(exe)
        .args([
            "--game",
            "thegame",
            "--players",
            "2",
            "--seed",
            "41",
            "--advice-file",
        ])
        .arg(&absent)
        .output()?;
    assert!(
        off.status.success(),
        "{}",
        String::from_utf8_lossy(&off.stderr)
    );
    let enabled = Command::new(exe)
        .args([
            "--game",
            "thegame",
            "--players",
            "2",
            "--seed",
            "41",
            "--adviser",
            "static",
            "--advice-file",
        ])
        .arg(&absent)
        .arg("--trace")
        .arg(std::env::temp_dir().join("unused-tag-advice-trace.json"))
        .output()?;
    assert!(!enabled.status.success());
    Ok(())
}
