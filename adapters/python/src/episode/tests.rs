use super::*;
use tag_rust::core::Decision;

#[test]
fn learner_teacher_matches_original_osla_action_and_rng() {
    fn verify<F, E>(
        mut actual: EpisodeGame<F, Opponent<E>>,
        mut expected: EpisodeGame<F, Opponent<E>>,
        mut teacher: Opponent<E>,
    ) where
        F: LearningGame + PublicInformationModel + Clone,
        F::State: Clone,
        F::Action: Clone + PartialEq,
        F::Parameters: Clone,
        F::Error: std::fmt::Display,
        E: Evaluator<F::State>,
        E::Error: std::fmt::Display,
    {
        actual.opponent_turn().unwrap();
        expected.opponent_turn().unwrap();
        while !actual.ended {
            let model = expected.game.session.model();
            let actor = PlayerId::new(expected.learner);
            let view = model
                .observe(expected.game.session.state(), actor)
                .unwrap_or_else(|e| panic!("{e}"));
            let actions = model.offered_actions(&view);
            let index = teacher.choose(model, actor, &view, &actions).unwrap();
            let id = model.action_id(&view, &actions[index]).unwrap();
            actual.validate_teacher().unwrap();
            let observed = actual.step_teacher().unwrap();
            let reference = expected.step(id).unwrap();
            assert_eq!(observed.action, Some(id));
            assert_eq!(observed.teacher_rng.unwrap(), teacher.rng::<F>());
            assert_eq!(observed.observation, reference.observation);
            assert_eq!(observed.rng, reference.rng);
            assert_eq!(observed.reward, reference.reward);
        }
    }
    for name in ["tictactoe", "connect4"] {
        for seat in [0, 1] {
            let plain = config(name, seat, "random");
            let mut taught = plain.clone();
            taught.teacher = true;
            taught.include_intermediate = true;
            match (
                taught.create_seeded(17, Some(29)).unwrap(),
                plain.create(17).unwrap(),
            ) {
                (Runtime::TicTacToe(a), Runtime::TicTacToe(b)) => {
                    let t = native(
                        &taught.teacher_config(),
                        &a.game.description,
                        ttt::TicTacToeEvaluator,
                        29,
                    )
                    .unwrap();
                    verify(a, b, t);
                }
                (Runtime::Connect4(a), Runtime::Connect4(b)) => {
                    let t = native(
                        &taught.teacher_config(),
                        &a.game.description,
                        c4::Connect4Evaluator,
                        29,
                    )
                    .unwrap();
                    verify(a, b, t);
                }
                _ => unreachable!(),
            }
        }
    }
}

fn config(name: &str, learner: usize, opponent: &str) -> Config {
    Config {
        name: name.into(),
        parameters: BTreeMap::new(),
        parameter_document: None,
        learner,
        players: 2,
        opponent: opponent.into(),
        settings: BTreeMap::new(),
        payloads: vec!["cells".into(), "board".into()],
        horizon: None,
        limits: LearningLimits::default(),
        include_intermediate: false,
        teacher: false,
    }
}

#[test]
fn stochastic_multiplayer_episodes_advance_to_learner_and_replay_seeds() {
    for (name, payloads) in [
        (
            "cantstop",
            vec!["permanent", "temporary", "owners", "dice", "context"],
        ),
        (
            "loveletter",
            vec!["hands", "context", "public_history", "private_history"],
        ),
        (
            "sushigo",
            vec!["hand", "known_hands", "played", "players", "last_reveal"],
        ),
        (
            "thegame",
            vec![
                "hand",
                "piles",
                "players",
                "context",
                "placements",
                "messages",
            ],
        ),
        (
            "pandemic",
            vec![
                "cities",
                "players",
                "hands",
                "infection_cards",
                "infection_order",
                "context",
            ],
        ),
    ] {
        let mut configuration = config(name, 2, "random");
        configuration.players = 3;
        configuration.payloads = payloads.into_iter().map(str::to_owned).collect();
        let mut first = configuration.create_seeded_with_game(17, 31, None).unwrap();
        let mut replay = configuration.create_seeded_with_game(17, 31, None).unwrap();
        let mut observed = first.opening().unwrap();
        let mut repeated = replay.opening().unwrap();
        assert_eq!(observed.observation, repeated.observation);
        assert_eq!(observed.rng, repeated.rng);
        let mut previous_moves = 0;
        for _ in 0..2000 {
            assert_eq!(observed.observation.next_player, Some(PlayerId::new(2)));
            let id = observed.observation.offered_action_ids[0];
            first.validate(id).unwrap();
            replay.validate(id).unwrap();
            observed = first.step(id).unwrap();
            repeated = replay.step(id).unwrap();
            assert_eq!(observed.observation, repeated.observation);
            assert_eq!(observed.rng, repeated.rng);
            assert!(observed.moves > previous_moves);
            previous_moves = observed.moves;
            if observed.terminated {
                assert_eq!(observed.observation.next_player, None);
                assert!(matches!(observed.reward, -1.0 | 0.0 | 1.0));
                break;
            }
        }
        assert!(observed.terminated, "{name} did not finish");
    }
}

#[test]
fn the_game_episodes_cover_solo_and_every_cooperative_seat_count() {
    for players in 1..=5 {
        let mut setup = config("thegame", players - 1, "random");
        setup.players = players;
        setup.payloads = vec!["hand".into(), "piles".into(), "context".into()];
        let mut runtime = setup.create_seeded_with_game(29, 41, None).unwrap();
        let mut output = runtime.opening().unwrap();
        for _ in 0..1000 {
            if output.terminated {
                break;
            }
            assert_eq!(
                output.observation.next_player,
                Some(PlayerId::new(players - 1))
            );
            let id = output.observation.offered_action_ids[0];
            runtime.validate(id).unwrap();
            output = runtime.step(id).unwrap();
        }
        assert!(output.terminated, "{players} seats did not finish");
        assert!(matches!(output.reward, -1. | 1.));
        assert!(
            output
                .observation
                .results
                .iter()
                .all(|value| *value == output.observation.results[0])
        );
    }
}

#[test]
fn the_game_teacher_selects_from_permitted_actions() {
    let mut setup = config("thegame", 0, "random");
    setup.payloads = vec!["hand".into(), "piles".into(), "context".into()];
    setup.teacher = true;
    let mut runtime = setup.create_seeded_with_game(29, 41, Some(51)).unwrap();
    let initial = runtime.opening().unwrap();
    runtime.validate_teacher().unwrap();
    let next = runtime.step_teacher().unwrap();
    assert!(
        initial
            .observation
            .offered_action_ids
            .contains(&next.action.unwrap())
    );
    assert!(next.teacher_rng.is_some());
    setup.parameter_document = Some(r#"{"communication":7}"#.into());
    assert!(setup.create_seeded_with_game(29, 41, Some(51)).is_err());
}

#[test]
fn sushi_go_episodes_cover_every_player_count_and_native_teacher() {
    for players in 2..=5 {
        let mut config = config("sushigo", players - 1, "random");
        config.players = players;
        config.payloads = vec!["hand".into(), "players".into(), "last_reveal".into()];
        config.teacher = true;
        let mut runtime = config.create_seeded_with_game(17, 31, Some(41)).unwrap();
        let mut output = runtime.opening().unwrap();
        let mut decisions = 0;
        loop {
            assert_eq!(output.observation.observer.index(), players - 1);
            assert_eq!(
                output.observation.next_player,
                Some(PlayerId::new(players - 1))
            );
            runtime.validate_teacher().unwrap();
            output = runtime.step_teacher().unwrap();
            decisions += 1;
            if output.terminated {
                break;
            }
        }
        assert_eq!(decisions, 3 * (11 - players));
        assert_eq!(output.moves, (decisions * players) as u64);
        assert_eq!(output.observation.progress[3], 3);
        assert!(matches!(output.reward, -1.0 | 1.0));
    }
}
fn compare<F, E>(config: Config, model: F, parameters: F::Parameters, evaluator: E)
where
    F: LearningGame + PublicInformationModel + Clone,
    F::State: Clone,
    F::Action: Clone + PartialEq,
    F::Parameters: Clone,
    F::Error: std::fmt::Display,
    E: Evaluator<F::State> + Clone,
    E::Error: std::fmt::Display,
{
    let seed = 731;
    let mut runtime = config.create(seed).unwrap();
    let spec = runtime.spec();
    let mut expected_agent = native(&config, &spec, evaluator, seed).unwrap();
    let mut expected = model
        .init_state(&parameters, 2)
        .unwrap_or_else(|e| panic!("{e}"));
    let mut steps = 0;
    let mut moves = 0;
    let names = ["cells", "board"];
    fn opponent<F, E>(
        model: &F,
        state: &mut F::State,
        agent: &mut Opponent<E>,
        learner: usize,
        moves: &mut u64,
    ) where
        F: LearningGame + PublicInformationModel,
        F::State: Clone,
        F::Action: Clone,
        F::Error: std::fmt::Display,
        E: Evaluator<F::State>,
        E::Error: std::fmt::Display,
    {
        if let Decision::Player(actor) = model.next_player(state)
            && actor.index() != learner
        {
            let view = model
                .observe(state, actor)
                .unwrap_or_else(|e| panic!("{e}"));
            let actions = model.offered_actions(&view);
            let i = agent.choose(model, actor, &view, &actions).unwrap();
            model
                .next(state, actor, &actions[i])
                .unwrap_or_else(|e| panic!("{e}"));
            *moves += 1;
        }
    }
    opponent(
        &model,
        &mut expected,
        &mut expected_agent,
        config.learner,
        &mut moves,
    );
    let mut result = runtime.opening().unwrap();
    loop {
        let view = model
            .observe(&expected, PlayerId::new(config.learner))
            .unwrap_or_else(|e| panic!("{e}"));
        let encoded = model.encode(&view, &names, config.limits).unwrap();
        assert_eq!(result.observation, encoded);
        assert_eq!(result.rng, expected_agent.rng::<F>());
        assert_eq!((result.steps, result.moves), (steps, moves));
        let done = model.next_player(&expected) == Decision::Finished;
        assert_eq!(result.terminated, done);
        if done {
            break;
        }
        let id = encoded.offered_action_ids[0];
        runtime.validate(id).unwrap();
        let action = model.action_from_id(&view, id).unwrap();
        model
            .next(&mut expected, PlayerId::new(config.learner), &action)
            .unwrap_or_else(|e| panic!("{e}"));
        steps += 1;
        moves += 1;
        opponent(
            &model,
            &mut expected,
            &mut expected_agent,
            config.learner,
            &mut moves,
        );
        result = runtime.step(id).unwrap();
    }
    let expected_reward = match result.observation.results[config.learner] {
        ResultTag::Win => 1.,
        ResultTag::Loss => -1.,
        _ => 0.,
    };
    assert_eq!(result.reward, expected_reward);
}
#[test]
fn every_native_policy_matches_rule_transitions_and_rng_for_both_seats() {
    for learner in 0..2 {
        for policy in ["first_available", "random", "osla", "osla_python"] {
            compare(
                config("tictactoe", learner, policy),
                ttt::TicTacToeForwardModel,
                ttt::TicTacToeParameters::default(),
                ttt::TicTacToeEvaluator,
            );
            compare(
                config("connect4", learner, policy),
                c4::Connect4ForwardModel,
                c4::Connect4Parameters::default(),
                c4::Connect4Evaluator,
            );
        }
    }
}
#[test]
fn rejects_unsupported_setup_and_predictable_limits() {
    for policy in ["external", "unknown"] {
        assert!(config("tictactoe", 0, policy).create(0).is_err());
    }
    let mut c = config("tictactoe", 1, "random");
    c.parameters.insert("grid_size".into(), 1);
    assert!(c.create(0).is_err());
    c = config("tictactoe", 0, "random");
    c.settings.insert("seed".into(), 1);
    assert!(c.create(0).is_err());
    c = config("tictactoe", 0, "osla_python");
    c.settings.insert("max_candidates".into(), 8);
    assert!(c.create(0).is_err());
    c = config("tictactoe", 0, "random");
    c.payloads = vec!["image".into()];
    assert!(c.create(0).is_err());
    c = config("tictactoe", 0, "random");
    c.payloads = vec!["cells".into(), "cells".into()];
    assert!(c.create(0).is_err());
}
#[test]
fn validation_does_not_advance_and_terminal_precedes_horizon() {
    let mut c = config("tictactoe", 0, "first_available");
    c.horizon = Some(1);
    let mut r = c.create(9).unwrap();
    let before = r.opening().unwrap();
    assert!(r.validate(99).is_err());
    let after = dispatch!(&r, g, g.output(0)).unwrap();
    assert_eq!(before.observation, after.observation);
    assert_eq!(before.rng, after.rng);
    let out = r.step(4).unwrap();
    assert!(out.truncated);
    assert!(!out.terminated);
    assert!(out.observation.action_mask.iter().any(|v| *v));
    assert!(r.validate(1).is_err());
    c.parameters.insert("grid_size".into(), 1);
    let mut r = c.create(9).unwrap();
    r.opening().unwrap();
    let out = r.step(0).unwrap();
    assert!(out.terminated);
    assert!(!out.truncated);
    assert_eq!(out.reward, 1.);
}
#[test]
fn later_encoding_failure_retains_moves_without_a_rollback_snapshot() {
    let c = config("tictactoe", 0, "first_available");
    let mut r = c.create(2).unwrap();
    r.opening().unwrap();
    let Runtime::TicTacToe(g) = &mut r else {
        unreachable!()
    };
    g.payloads = vec!["injected-output-failure".into()];
    assert!(r.step(4).is_err());
    let Runtime::TicTacToe(g) = &r else {
        unreachable!()
    };
    assert_eq!(g.moves, 2);
    let view = g.game.observe(0, &["cells"]).unwrap();
    assert_eq!(view.progress[0], 2);
}

#[test]
fn failing_opponent_retains_the_learner_move_for_failed_episode_handling() {
    struct FailingEvaluator;
    impl Evaluator<ttt::TicTacToeState> for FailingEvaluator {
        type Error = &'static str;
        fn evaluate(&mut self, _: &ttt::TicTacToeState, _: PlayerId) -> Result<f64, Self::Error> {
            Err("injected evaluator failure")
        }
    }
    let c = config("tictactoe", 0, "osla");
    let Engine::TicTacToe(game) =
        Engine::create("tictactoe", BTreeMap::new(), 2, c.limits).unwrap()
    else {
        unreachable!()
    };
    let opponent = Opponent::Builtin(Box::new(BuiltinAgent::Osla(
        tag_rust::agents::OslaAgent::new(FailingEvaluator, 3),
    )));
    let mut episode = EpisodeGame::new(game, opponent, None, &c).unwrap();
    episode.validate(4).unwrap();
    assert!(
        episode
            .step(4)
            .err()
            .unwrap()
            .contains("injected evaluator failure")
    );
    assert_eq!(episode.moves, 1);
    assert_eq!(
        episode.game.observe(0, &["cells"]).unwrap().tensors[0].values[4],
        1.0
    );
}
