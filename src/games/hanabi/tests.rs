use super::*;
use crate::agents::{Agent, RandomAgent};
use crate::core::random::SimulationRng;
use crate::core::simulation::SimulationModel;

fn player(n: usize) -> PlayerId {
    PlayerId::new(n)
}
fn card(color: Color, rank: u8) -> Card {
    Card { color, rank }
}
fn deck_with_prefix(prefix: &[Card]) -> Vec<Card> {
    let mut deck = standard_deck();
    for wanted in prefix {
        cards::take_one(&mut deck, wanted).expect("valid card copy");
    }
    let mut result = prefix.to_vec();
    result.extend(deck);
    result
}
fn fixture(players: usize, prefix: &[Card]) -> State {
    HanabiForwardModel
        .init_with_deck(
            &Parameters {
                seed: 17,
                first_player: player(0),
            },
            players,
            &deck_with_prefix(prefix),
        )
        .unwrap()
}

#[test]
fn deal_and_observations_obey_player_count_and_secrecy() {
    let model = HanabiForwardModel;
    for players in 2..=5 {
        let state = model
            .init_state(
                &Parameters {
                    seed: 12,
                    first_player: player(1),
                },
                players,
            )
            .unwrap();
        let hand_size = if players <= 3 { 5 } else { 4 };
        assert_eq!(state.public.hand_counts, vec![hand_size; players]);
        assert_eq!(state.public.draw_count, 50 - players * hand_size);
        assert_eq!(model.next_player(&state), Decision::Player(player(1)));
        for seat in 0..players {
            let view = model.observe(&state, player(seat)).unwrap();
            assert!(view.hands[seat].iter().all(Option::is_none));
            for other in 0..players {
                if seat != other {
                    assert!(view.hands[other].iter().all(Option::is_some));
                }
            }
            assert_eq!(view.own_knowledge, vec![Knowledge::default(); hand_size]);
        }
        assert_eq!(
            model.game_result(&state).unwrap().score.unwrap().values,
            vec![0.]
        );
    }
}

#[test]
fn clues_mark_all_matches_and_exclude_nonmatches_without_exposing_faces() {
    let prefix = [
        card(Color::Red, 1),
        card(Color::Blue, 2),
        card(Color::Green, 3),
        card(Color::White, 4),
        card(Color::Yellow, 5),
        card(Color::Red, 2),
        card(Color::Blue, 1),
        card(Color::Red, 3),
        card(Color::White, 1),
        card(Color::Green, 5),
    ];
    let mut state = fixture(2, &prefix);
    let model = HanabiForwardModel;
    let action = Action::Clue {
        target: player(1),
        clue: Clue::Color(Color::Red),
    };
    assert!(
        model
            .available_actions(&state, player(0))
            .unwrap()
            .contains(&action)
    );
    assert!(
        !model
            .available_actions(&state, player(0))
            .unwrap()
            .contains(&Action::Clue {
                target: player(1),
                clue: Clue::Rank(4)
            })
    );
    model.next(&mut state, player(0), &action).unwrap();
    assert_eq!(state.public.clues, 7);
    assert_eq!(state.public.clue_history[0].slots, [0, 2]);
    let view = model.observe(&state, player(1)).unwrap();
    assert!(view.hands[1].iter().all(Option::is_none));
    assert_eq!(view.own_knowledge[0].colors, 0b00001);
    assert_eq!(view.own_knowledge[2].colors, 0b00001);
    assert_eq!(view.own_knowledge[1].colors & 0b00001, 0);
    assert_eq!(view.own_knowledge[3].colors & 0b00001, 0);
}

#[test]
fn failed_play_discard_and_five_bonus_follow_rules() {
    let prefix = [
        card(Color::Red, 5),
        card(Color::Blue, 1),
        card(Color::Green, 1),
        card(Color::White, 1),
        card(Color::Yellow, 1),
    ];
    let mut state = fixture(2, &prefix);
    let model = HanabiForwardModel;
    assert!(
        !model
            .available_actions(&state, player(0))
            .unwrap()
            .iter()
            .any(|a| matches!(a, Action::Discard { .. }))
    );
    model
        .next(&mut state, player(0), &Action::Play { slot: 0 })
        .unwrap();
    assert_eq!(state.public.strikes, 1);
    assert_eq!(state.public.discards, [card(Color::Red, 5)]);
    assert_eq!(state.public.clues, 8);
    assert_eq!(state.public.hand_counts[0], 5);
    model
        .next(
            &mut state,
            player(1),
            &Action::Clue {
                target: player(0),
                clue: Clue::Rank(1),
            },
        )
        .unwrap();
    model
        .next(&mut state, player(0), &Action::Discard { slot: 0 })
        .unwrap();
    assert_eq!(state.public.clues, 8);
    assert_eq!(state.public.discards.len(), 2);
}

#[test]
fn final_card_grants_exactly_one_turn_to_every_seat_including_drawer() {
    let mut state = fixture(3, &[]);
    let model = HanabiForwardModel;
    // Controlled late position: all cards not in hands/discard have been dealt;
    // the last card remains in the deck before Player 0's play.
    while state.deck.len() > 1 {
        state.public.discards.push(state.deck.pop_front().unwrap());
    }
    state.sync_counts();
    model
        .next(&mut state, player(0), &Action::Play { slot: 0 })
        .unwrap();
    assert_eq!(state.public.final_turns_remaining, Some(2));
    assert_eq!(state.public.active_player, player(1));
    assert_eq!(state.public.draw_count, 0);
    model
        .next(&mut state, player(1), &Action::Play { slot: 0 })
        .unwrap();
    assert_eq!(state.public.final_turns_remaining, Some(1));
    assert_eq!(state.public.active_player, player(2));
    model
        .next(&mut state, player(2), &Action::Play { slot: 0 })
        .unwrap();
    assert_eq!(state.public.outcome, TeamOutcome::Scored);
    assert_eq!(model.next_player(&state), Decision::Finished);
    assert_eq!(
        model.player_result(&state, player(0)).unwrap(),
        PlayerResult::Draw
    );
}

#[test]
fn illegal_moves_are_atomic_and_observation_queries_do_not_advance_chance() {
    let model = HanabiForwardModel;
    let mut state = fixture(2, &[]);
    let original = state.clone();
    let view = model.observe(&state, player(0)).unwrap();
    let _ = model.offered_actions(&view);
    let _ = model.available_actions(&state, player(0)).unwrap();
    assert_eq!(state, original);
    assert_eq!(
        model.next(
            &mut state,
            player(0),
            &Action::Clue {
                target: player(0),
                clue: Clue::Rank(1)
            }
        ),
        Err(Error::IllegalAction)
    );
    assert_eq!(state, original);
    assert_eq!(
        model.next(&mut state, player(1), &Action::Play { slot: 0 }),
        Err(Error::WrongPlayer)
    );
    assert_eq!(state, original);
}

#[test]
fn third_failed_play_ends_immediately_with_shared_loss_and_score() {
    let mut state = fixture(2, &[]);
    let model = HanabiForwardModel;
    for turn in 0..3 {
        let actor = player(turn % 2);
        let slot = state.hands[actor.index()]
            .iter()
            .position(|card| card.rank != 1)
            .unwrap();
        model
            .next(&mut state, actor, &Action::Play { slot })
            .unwrap();
    }
    assert_eq!(state.public.strikes, 3);
    assert_eq!(state.public.outcome, TeamOutcome::Failed);
    assert_eq!(model.next_player(&state), Decision::Finished);
    assert_eq!(
        model.player_result(&state, player(0)).unwrap(),
        PlayerResult::Loss
    );
    assert_eq!(
        model.player_result(&state, player(1)).unwrap(),
        PlayerResult::Loss
    );
    assert_eq!(
        model.game_result(&state).unwrap().score.unwrap().values,
        vec![0.]
    );
}

#[test]
fn completing_a_firework_restores_one_clue_and_ends_at_25() {
    let mut state = fixture(2, &[]);
    let model = HanabiForwardModel;
    state.public.fireworks = [4, 4, 4, 4, 4];
    state.public.clues = 5;
    state.hands[0][0] = card(Color::Red, 5);
    model
        .next(&mut state, player(0), &Action::Play { slot: 0 })
        .unwrap();
    assert_eq!(state.public.fireworks[Color::Red.index()], 5);
    assert_eq!(state.public.clues, 6);
    assert_eq!(state.public.outcome, TeamOutcome::Ongoing);
    state.hands[1][0] = card(Color::Blue, 5);
    model
        .next(&mut state, player(1), &Action::Play { slot: 0 })
        .unwrap();
    assert_eq!(state.public.clues, 7);
    for color in [Color::Green, Color::White] {
        let seat = state.public.active_player;
        state.hands[seat.index()][0] = card(color, 5);
        model
            .next(&mut state, seat, &Action::Play { slot: 0 })
            .unwrap();
    }
    let seat = state.public.active_player;
    state.hands[seat.index()][0] = card(Color::Yellow, 5);
    model
        .next(&mut state, seat, &Action::Play { slot: 0 })
        .unwrap();
    assert_eq!(state.public.score(), 25);
    assert_eq!(state.public.outcome, TeamOutcome::Perfect);
    assert_eq!(model.next_player(&state), Decision::Finished);
    assert_eq!(
        model.player_result(&state, player(0)).unwrap(),
        PlayerResult::Win
    );
}

fn assert_inventory(state: &State) {
    let mut actual = state.deck.iter().copied().collect::<Vec<_>>();
    actual.extend(state.hands.iter().flatten().copied());
    actual.extend(state.public.discards.iter().copied());
    for color in Color::ALL {
        for rank in 1..=state.public.fireworks[color.index()] {
            actual.push(card(color, rank));
        }
    }
    assert!(cards::same_multiset(&standard_deck(), &actual));
}

#[test]
fn complete_seeded_games_conserve_cards_and_end_for_each_seat_count() {
    let model = HanabiForwardModel;
    for players in 2..=5 {
        let mut state = model
            .init_state(
                &Parameters {
                    seed: 319,
                    first_player: player(players - 1),
                },
                players,
            )
            .unwrap();
        for turn in 0..200 {
            assert_inventory(&state);
            if model.next_player(&state) == Decision::Finished {
                break;
            }
            let actor = state.public.active_player;
            let offered = model.available_actions(&state, actor).unwrap();
            assert!(!offered.is_empty());
            // Deterministic legal play: spend clues, then discard when possible,
            // otherwise attempt a play. This exercises all move classes.
            let choice = if turn % 3 == 0 {
                offered.iter().find(|a| matches!(a, Action::Clue { .. }))
            } else {
                offered.iter().find(|a| matches!(a, Action::Discard { .. }))
            };
            model
                .next(
                    &mut state,
                    actor,
                    choice.unwrap_or(&offered[offered.len() - 1]),
                )
                .unwrap();
        }
        assert_eq!(model.next_player(&state), Decision::Finished);
        assert_inventory(&state);
        assert_eq!(model.game_result(&state).unwrap().players.len(), players);
    }
}

#[test]
fn own_hidden_card_change_cannot_affect_observation_or_legal_actions() {
    let model = HanabiForwardModel;
    let state = fixture(2, &[]);
    let mut altered = state.clone();
    std::mem::swap(&mut altered.hands[0][0], &mut altered.deck[0]);
    assert_ne!(state.hands[0][0], altered.hands[0][0]);
    assert_eq!(
        model.observe(&state, player(0)),
        model.observe(&altered, player(0))
    );
    assert_eq!(
        model.available_actions(&state, player(0)),
        model.available_actions(&altered, player(0))
    );
}

#[test]
fn sampled_worlds_preserve_observation_knowledge_and_root_actions() {
    let model = HanabiForwardModel;
    let mut state = fixture(3, &[]);
    let target = player(1);
    let color = state.hands[1][0].color;
    model
        .next(
            &mut state,
            player(0),
            &Action::Clue {
                target,
                clue: Clue::Color(color),
            },
        )
        .unwrap();
    let view = model.observe(&state, target).unwrap();
    let root_actions = model.offered_actions(&view);
    let mut random = SimulationRng::new(73);
    let original = random.snapshot();
    let mut alternatives = Vec::new();
    for _ in 0..24 {
        let world = model.simulation_fork(&view, &mut random).unwrap();
        assert_eq!(model.observe(&world, target).unwrap(), view);
        assert_eq!(
            model.available_actions(&world, target).unwrap(),
            root_actions
        );
        assert_inventory(&world);
        for (face, knowledge) in world.hands[target.index()].iter().zip(&view.own_knowledge) {
            assert_ne!(knowledge.colors & (1 << face.color.index()), 0);
            assert_ne!(knowledge.ranks & (1 << (face.rank - 1)), 0);
        }
        alternatives.push(world.hands[target.index()].clone());
    }
    assert_ne!(random.snapshot(), original);
    assert!(alternatives.iter().any(|hand| hand != &alternatives[0]));
}

#[test]
fn impossible_beliefs_fail_without_advancing_simulation_rng() {
    let model = HanabiForwardModel;
    let state = fixture(2, &[]);
    let mut view = model.observe(&state, player(0)).unwrap();
    // All five slots cannot be the single Red 5.
    for knowledge in &mut view.own_knowledge {
        knowledge.colors = 1;
        knowledge.ranks = 1 << 4;
    }
    view.hand_knowledge[0] = view.own_knowledge.clone();
    let mut random = SimulationRng::new(9);
    let before = random.snapshot();
    assert_eq!(
        model.simulation_fork(&view, &mut random),
        Err(Error::InvalidObservation)
    );
    assert_eq!(random.snapshot(), before);
}

#[test]
fn clue_aware_uses_only_observation_and_prefers_certain_play() {
    let model = HanabiForwardModel;
    let mut state = fixture(2, &[]);
    state.knowledge[0][0] = Knowledge {
        colors: 1 << state.hands[0][0].color.index(),
        ranks: 1 << (state.hands[0][0].rank - 1),
    };
    state.public.fireworks[state.hands[0][0].color.index()] = state.hands[0][0].rank - 1;
    let view = model.observe(&state, player(0)).unwrap();
    let actions = model.offered_actions(&view);
    let mut agent = ClueAwareAgent::new(11);
    let choice = agent.choose(&model, player(0), &view, &actions).unwrap();
    assert_eq!(actions[choice], Action::Play { slot: 0 });
    let mut altered = state.clone();
    let own = altered.hands[0][1];
    let swap = altered.deck.iter().position(|&card| card != own).unwrap();
    std::mem::swap(&mut altered.hands[0][1], &mut altered.deck[swap]);
    assert_eq!(
        model.observe(&state, player(0)),
        model.observe(&altered, player(0))
    );
    let mut equivalent = ClueAwareAgent::new(11);
    assert_eq!(
        choice,
        equivalent
            .choose(
                &model,
                player(0),
                &model.observe(&altered, player(0)).unwrap(),
                &actions
            )
            .unwrap()
    );
}

#[test]
fn mixed_seeded_agents_finish_and_share_score_across_all_seat_counts() {
    let model = HanabiForwardModel;
    for players in 2..=5 {
        let mut state = model
            .init_state(
                &Parameters {
                    seed: 117,
                    first_player: player(players - 1),
                },
                players,
            )
            .unwrap();
        let mut random = RandomAgent::new(31);
        let mut clue_aware = ClueAwareAgent::new(32);
        for _ in 0..200 {
            let Decision::Player(actor) = model.next_player(&state) else {
                break;
            };
            let view = model.observe(&state, actor).unwrap();
            let actions = model.available_actions(&state, actor).unwrap();
            let selected = if actor.index() % 2 == 0 {
                random.choose(&model, actor, &view, &actions).unwrap()
            } else {
                clue_aware.choose(&model, actor, &view, &actions).unwrap()
            };
            model.next(&mut state, actor, &actions[selected]).unwrap();
        }
        assert_eq!(model.next_player(&state), Decision::Finished);
        assert_inventory(&state);
        for seat in 1..players {
            assert_eq!(
                model.player_result(&state, player(seat)),
                model.player_result(&state, player(0))
            );
            assert_eq!(
                model.player_score(&state, player(seat)),
                model.player_score(&state, player(0))
            );
        }
    }
}

#[test]
fn sampled_mcts_is_reproducible_and_uses_per_actor_legal_views() {
    use crate::search::mcts::{Budgets, MctsAgent, NativeEvaluators, Settings};
    let model = HanabiForwardModel;
    let state = fixture(3, &[]);
    let actor = player(0);
    let view = model.observe(&state, actor).unwrap();
    let actions = model.offered_actions(&view);
    let registry = HanabiForwardModel::native_evaluators();
    let settings = Settings {
        seed: Some(81),
        budgets: Budgets {
            iterations: Some(12),
            time_ms: None,
            forward_model_calls: None,
        },
        rollout_length: Some(2),
        ..Default::default()
    };
    let mut first = MctsAgent::new(settings.clone(), &registry).unwrap();
    let mut repeat = MctsAgent::new(settings, &registry).unwrap();
    let one = first.search(&model, actor, &view, &actions).unwrap();
    let two = repeat.search(&model, actor, &view, &actions).unwrap();
    assert_eq!(one.selected_index, two.selected_index);
    assert_eq!(one.root_actions, two.root_actions);
    assert!(one.counters.completed_iterations > 0);
    let mut rng = SimulationRng::new(8);
    let mut world = model.simulation_fork(&view, &mut rng).unwrap();
    for _ in 0..15 {
        let Decision::Player(seat) = model.next_player(&world) else {
            break;
        };
        let permitted = model.observe(&world, seat).unwrap();
        let legal = model.available_actions(&world, seat).unwrap();
        assert_eq!(legal, model.offered_actions(&permitted));
        model.next(&mut world, seat, &legal[0]).unwrap();
    }
}

#[test]
fn single_observer_information_set_search_replays_from_checkpoint() {
    use crate::search::mcts::{
        Budgets, InformationSetObservers, MctsAgent, NativeEvaluators, SearchMode, Settings,
    };
    let model = HanabiForwardModel;
    let state = fixture(3, &[]);
    let actor = player(0);
    let view = model.observe(&state, actor).unwrap();
    let actions = model.offered_actions(&view);
    let registry = HanabiForwardModel::native_evaluators();
    let settings = Settings {
        schema_version: 2,
        seed: Some(81),
        search_mode: SearchMode::InformationSet,
        information_set_observers: InformationSetObservers::Single,
        budgets: Budgets {
            iterations: Some(16),
            time_ms: None,
            forward_model_calls: None,
        },
        rollout_length: Some(2),
        ..Default::default()
    };
    let mut first = MctsAgent::new(settings, &registry).unwrap();
    let checkpoint = first.snapshot().unwrap();
    assert_eq!(checkpoint.algorithm_version, 3);
    let mut restored = MctsAgent::from_snapshot(&checkpoint, &registry).unwrap();
    let a = first.search(&model, actor, &view, &actions).unwrap();
    let b = restored.search(&model, actor, &view, &actions).unwrap();
    assert_eq!(a.selected_index, b.selected_index);
    assert_eq!(a.root_actions, b.root_actions);
    assert_eq!(a.counters, b.counters);
    assert!(a.counters.completed_iterations > 0);
    assert!(actions.contains(&actions[a.selected_index]));
}

#[test]
fn multiple_observer_information_set_search_replays_from_checkpoint() {
    use crate::search::mcts::{
        Budgets, InformationSetObservers, MctsAgent, NativeEvaluators, SearchMode, Settings,
    };
    let model = HanabiForwardModel;
    let state = fixture(3, &[]);
    let actor = player(0);
    let view = model.observe(&state, actor).unwrap();
    let actions = model.offered_actions(&view);
    let registry = HanabiForwardModel::native_evaluators();
    let settings = Settings {
        schema_version: 2,
        seed: Some(81),
        search_mode: SearchMode::InformationSet,
        information_set_observers: InformationSetObservers::Multiple,
        budgets: Budgets {
            iterations: Some(24),
            time_ms: None,
            forward_model_calls: None,
        },
        tree_depth: Some(3),
        rollout_length: Some(2),
        ..Default::default()
    };
    let mut first = MctsAgent::new(settings, &registry).unwrap();
    let checkpoint = first.snapshot().unwrap();
    assert_eq!(checkpoint.algorithm_version, 4);
    let mut restored = MctsAgent::from_snapshot(&checkpoint, &registry).unwrap();
    let a = first.search(&model, actor, &view, &actions).unwrap();
    let b = restored.search(&model, actor, &view, &actions).unwrap();
    assert_eq!(a.root_actions, b.root_actions);
    assert_eq!(a.counters, b.counters);
    assert_eq!(first.snapshot().unwrap(), restored.snapshot().unwrap());
    assert!(a.edges > a.root_actions.iter().filter(|item| item.visits > 0).count());
}
