//! Observation-derived hidden-card worlds for fair native search.
use super::*;
use crate::core::cards;

impl SimulationModel for PandemicForwardModel {
    fn search_move_key(
        &self,
        _state: &State,
        observer: PlayerId,
        actor: PlayerId,
        action: &Action,
    ) -> Action {
        if actor != observer && matches!(action, Action::ForecastChoose { .. }) {
            Action::ForecastChoose { index: 0 }
        } else {
            action.clone()
        }
    }

    fn same_search_observation(&self, first: &Observation, second: &Observation) -> bool {
        first == second
    }

    fn simulation_fork(
        &self,
        observation: &Observation,
        random: &mut SimulationRng,
    ) -> Result<State, Error> {
        let p = &observation.public;
        let n = p.roles.len();
        if !(2..=4).contains(&n)
            || observation.observer.index() >= n
            || p.locations.len() != n
            || p.hand_counts.len() != n
            || observation.visible_hands.len() != n
            || observation.contingency.len() != n
            || observation.known_infection_top.len() > 6
            || p.active_player.index() >= n
            || p.locations.iter().any(|&city| city as usize >= CITY_COUNT)
            || p.infection_rate_index > EPIDEMIC_COUNT as u8
            || p.actions_used > 4
            || p.outbreaks > 8
            || p.cubes
                .iter()
                .any(|city| city.iter().any(|&count| count > 3))
            || p.cube_supply.iter().enumerate().any(|(color, &supply)| {
                usize::from(supply)
                    + p.cubes
                        .iter()
                        .map(|city| usize::from(city[color]))
                        .sum::<usize>()
                    != 24
            })
            || p.stations.iter().filter(|&&placed| placed).count() > 6
            || observation.visible_hands[observation.observer.index()].is_none()
            || (p.hands_visibility == HandVisibility::Open
                && observation.visible_hands.iter().any(Option::is_none))
            || observation
                .visible_hands
                .iter()
                .enumerate()
                .any(|(seat, hand)| {
                    hand.as_ref()
                        .is_some_and(|cards| cards.len() != p.hand_counts[seat])
                })
        {
            return Err(Error::InvalidObservation);
        }

        let phase = match &observation.phase {
            ObservedPhase::Main => Phase::Main,
            ObservedPhase::Window { seat } if seat.index() < n => Phase::Window {
                next_seat: seat.index(),
                resume: Box::new(Phase::Main),
            },
            ObservedPhase::Consent { target, request } if target.index() < n => Phase::Consent {
                target: *target,
                request: request.clone(),
                resume: Box::new(Phase::Main),
            },
            ObservedPhase::Forecast {
                owner,
                remaining,
                arranged,
            } if *owner == observation.observer
                && !remaining.is_empty()
                && remaining.len() + arranged.len() <= 6 =>
            {
                Phase::Forecast {
                    owner: *owner,
                    remaining: remaining.clone(),
                    arranged: arranged.clone(),
                    resume: Box::new(Phase::Main),
                }
            }
            ObservedPhase::Discard {
                owner,
                resume_infection,
            } if owner.index() < n => Phase::Discard {
                owner: *owner,
                resume: Box::new(match resume_infection {
                    Some(remaining) if *remaining <= 4 => Phase::Infect {
                        remaining: *remaining,
                    },
                    None => Phase::Main,
                    _ => return Err(Error::InvalidObservation),
                }),
            },
            ObservedPhase::Finished if p.outcome != TeamOutcome::Ongoing => Phase::Finished,
            _ => return Err(Error::InvalidObservation),
        };
        if (p.outcome == TeamOutcome::Ongoing) == matches!(phase, Phase::Finished)
            || observation
                .quiet_night_turn
                .is_some_and(|turn| turn < p.turn_number || turn > p.turn_number.saturating_add(1))
        {
            return Err(Error::InvalidObservation);
        }

        let mut player_pool = (0..CITY_COUNT as u8).map(Card::City).collect::<Vec<_>>();
        player_pool.extend(Event::ALL.map(Card::Event));
        player_pool.extend([Card::Epidemic; EPIDEMIC_COUNT]);
        let known_cards = observation
            .visible_hands
            .iter()
            .flatten()
            .flat_map(|hand| hand.iter().copied())
            .chain(p.player_discard.iter().copied())
            .chain(
                observation
                    .contingency
                    .iter()
                    .flatten()
                    .copied()
                    .map(Card::Event),
            )
            .chain(observation.removed_events.iter().copied().map(Card::Event))
            .chain(std::iter::repeat_n(
                Card::Epidemic,
                p.infection_rate_index as usize,
            ));
        if cards::remove_all(&mut player_pool, known_cards).is_err() {
            return Err(Error::InvalidObservation);
        }
        // A pending consent request can publicly identify a card in another
        // player's hidden hand. Reserve that card before assigning unknowns.
        let required = match &observation.phase {
            ObservedPhase::Consent { request, .. } => match request.as_ref() {
                Action::Share {
                    from,
                    card: Some(city),
                    ..
                } => Some((*from, Card::City(*city))),
                Action::Move {
                    card: Some(city), ..
                } => Some((p.active_player, Card::City(*city))),
                Action::PlayEvent {
                    event,
                    source: EventSource::Hand,
                    ..
                } => Some((p.active_player, Card::Event(*event))),
                _ => None,
            },
            _ => None,
        };
        let mut reserved = vec![Vec::new(); n];
        if let Some((seat, card)) = required {
            if seat.index() >= n {
                return Err(Error::InvalidObservation);
            }
            match &observation.visible_hands[seat.index()] {
                Some(hand) if !hand.contains(&card) => return Err(Error::InvalidObservation),
                Some(_) => {}
                None => {
                    if cards::take_one(&mut player_pool, &card).is_none() {
                        return Err(Error::InvalidObservation);
                    }
                    reserved[seat.index()].push(card);
                }
            }
        }
        let hidden_hand_count = observation
            .visible_hands
            .iter()
            .enumerate()
            .filter(|(_, hand)| hand.is_none())
            .map(|(seat, _)| p.hand_counts[seat])
            .sum::<usize>();
        if player_pool.len() + reserved.iter().map(Vec::len).sum::<usize>()
            != hidden_hand_count + p.player_deck_count
            || reserved
                .iter()
                .enumerate()
                .any(|(seat, cards)| cards.len() > p.hand_counts[seat])
        {
            return Err(Error::InvalidObservation);
        }

        let mut infection_pool = (0..CITY_COUNT as u8).collect::<Vec<_>>();
        let known_top = &observation.known_infection_top;
        let preview = match &phase {
            Phase::Forecast {
                remaining,
                arranged,
                ..
            } => remaining
                .iter()
                .chain(arranged.iter())
                .copied()
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        };
        if cards::remove_all(
            &mut infection_pool,
            p.infection_discard
                .iter()
                .chain(&p.removed_infections)
                .copied()
                .chain(preview)
                .chain(known_top.iter().copied()),
        )
        .is_err()
            || infection_pool.len() + known_top.len() != p.infection_deck_count
        {
            return Err(Error::InvalidObservation);
        }

        // All validation precedes this draw, so malformed observations leave the
        // caller's simulation seed source untouched.
        let mut future = random.fork_chance();
        cards::shuffle(&mut player_pool, &mut future);
        cards::shuffle(&mut infection_pool, &mut future);
        let mut infection_deck = VecDeque::from(known_top.clone());
        infection_deck.extend(infection_pool);
        let mut hands = Vec::with_capacity(n);
        let mut hidden = VecDeque::from(player_pool);
        for (seat, visible) in observation.visible_hands.iter().enumerate() {
            hands.push(match visible {
                Some(cards) => cards.clone(),
                None => {
                    let mut hand = reserved[seat].clone();
                    hand.extend(
                        (hand.len()..p.hand_counts[seat])
                            .map(|_| hidden.pop_front().expect("validated hidden-card count")),
                    );
                    hand
                }
            });
        }
        Ok(State {
            public: p.clone(),
            hands,
            player_deck: hidden,
            infection_deck,
            contingency: observation.contingency.clone(),
            removed_events: observation.removed_events.clone(),
            forecast_known: (0..n)
                .map(|seat| {
                    if seat == observation.observer.index() {
                        known_top.clone()
                    } else {
                        Vec::new()
                    }
                })
                .collect(),
            phase,
            quiet_night_turn: observation.quiet_night_turn,
            operations_flight_used: observation.operations_flight_used,
            random: future,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::checkpoint::Checkpoint;

    #[test]
    fn forecast_move_key_hides_private_choice_from_other_seats() {
        let model = PandemicForwardModel;
        let state = model
            .init_state(
                &Parameters {
                    seed: 19,
                    hands: HandVisibility::Closed,
                    fixed_roles: None,
                },
                2,
            )
            .unwrap();
        let owner = PlayerId::new(0);
        let other = PlayerId::new(1);
        let first = Action::ForecastChoose { index: 0 };
        let second = Action::ForecastChoose { index: 1 };
        assert_eq!(model.search_move_key(&state, other, owner, &first), first);
        assert_eq!(model.search_move_key(&state, other, owner, &second), first);
        assert_eq!(model.search_move_key(&state, owner, owner, &second), second);
    }

    #[test]
    fn sampled_world_preserves_permitted_view_and_search_seed_is_independent() {
        let model = PandemicForwardModel;
        for visibility in [HandVisibility::Open, HandVisibility::Closed] {
            let state = model
                .init_state(
                    &Parameters {
                        seed: 41,
                        hands: visibility,
                        fixed_roles: None,
                    },
                    3,
                )
                .unwrap();
            let Decision::Player(actor) = model.next_player(&state) else {
                panic!("initial conversation has an actor")
            };
            let view = model.observe(&state, actor).unwrap();
            let actual_chance = state.chance_snapshot();
            let mut random = SimulationRng::new(73);
            let sampled = model.simulation_fork(&view, &mut random).unwrap();
            assert_eq!(model.observe(&sampled, actor).unwrap(), view);
            assert_eq!(model.next_player(&sampled), model.next_player(&state));
            assert_eq!(state.chance_snapshot(), actual_chance);
            assert_ne!(sampled.chance_snapshot(), actual_chance);
            let expected = model.offered_actions(&view);
            assert_eq!(model.available_actions(&sampled, actor).unwrap(), expected);

            let mut invalid = view.clone();
            invalid.public.player_deck_count += 1;
            let before = random.snapshot();
            assert_eq!(
                model.simulation_fork(&invalid, &mut random),
                Err(Error::InvalidObservation)
            );
            assert_eq!(random.snapshot(), before);
        }
    }

    #[test]
    fn native_mcts_replays_a_cooperative_decision() {
        use crate::search::mcts::{Budgets, MctsAgent, NativeEvaluators, Settings};
        let model = PandemicForwardModel;
        let state = model
            .init_state(
                &Parameters {
                    seed: 19,
                    hands: HandVisibility::Closed,
                    fixed_roles: None,
                },
                2,
            )
            .unwrap();
        let Decision::Player(actor) = model.next_player(&state) else {
            panic!("initial conversation has an actor")
        };
        let observation = model.observe(&state, actor).unwrap();
        let actions = model.available_actions(&state, actor).unwrap();
        let settings = Settings {
            seed: Some(77),
            budgets: Budgets {
                iterations: Some(8),
                time_ms: None,
                forward_model_calls: None,
            },
            rollout_length: Some(0),
            ..Default::default()
        };
        let registry = PandemicForwardModel::native_evaluators();
        let mut first = MctsAgent::new(settings.clone(), &registry).unwrap();
        let mut repeat = MctsAgent::new(settings, &registry).unwrap();
        let a = first.search(&model, actor, &observation, &actions).unwrap();
        let b = repeat
            .search(&model, actor, &observation, &actions)
            .unwrap();
        assert_eq!(a.selected_index, b.selected_index);
        assert_eq!(a.counters, b.counters);
    }

    #[test]
    fn information_set_search_handles_open_and_closed_hands() {
        use crate::search::mcts::{
            Budgets, InformationSetObservers, MctsAgent, NativeEvaluators, SearchMode, Settings,
        };
        let model = PandemicForwardModel;
        let registry = PandemicForwardModel::native_evaluators();
        for hands in [HandVisibility::Open, HandVisibility::Closed] {
            let mut state = model
                .init_state(
                    &Parameters {
                        seed: 19,
                        hands,
                        fixed_roles: None,
                    },
                    2,
                )
                .unwrap();
            for _ in 0..2 {
                let Decision::Player(actor) = model.next_player(&state) else {
                    panic!("expected a conversation decision")
                };
                let actions = model.available_actions(&state, actor).unwrap();
                model.next(&mut state, actor, &actions[0]).unwrap();
            }
            let Decision::Player(actor) = model.next_player(&state) else {
                panic!("expected a main decision")
            };
            let view = model.observe(&state, actor).unwrap();
            let actions = model.offered_actions(&view);
            assert!(actions.len() > 1);
            for observers in [
                InformationSetObservers::Single,
                InformationSetObservers::Multiple,
            ] {
                let settings = Settings {
                    schema_version: 2,
                    seed: Some(77),
                    search_mode: SearchMode::InformationSet,
                    information_set_observers: observers,
                    budgets: Budgets {
                        iterations: Some(8),
                        time_ms: None,
                        forward_model_calls: None,
                    },
                    rollout_length: Some(2),
                    ..Default::default()
                };
                let mut first = MctsAgent::new(settings.clone(), &registry).unwrap();
                let mut repeat = MctsAgent::new(settings, &registry).unwrap();
                let a = first.search(&model, actor, &view, &actions).unwrap();
                let b = repeat.search(&model, actor, &view, &actions).unwrap();
                assert_eq!(a.selected_index, b.selected_index);
                assert_eq!(a.root_actions, b.root_actions);
                assert!(a.counters.completed_iterations > 0);
            }
        }
    }

    #[test]
    fn hidden_real_order_does_not_influence_sampled_world() {
        let model = PandemicForwardModel;
        let state = model
            .init_state(
                &Parameters {
                    seed: 97,
                    hands: HandVisibility::Closed,
                    fixed_roles: None,
                },
                3,
            )
            .unwrap();
        let Decision::Player(actor) = model.next_player(&state) else {
            panic!("expected actor")
        };
        let mut altered = state.clone();
        altered.player_deck.rotate_left(2);
        altered.infection_deck.rotate_left(3);
        let other = (actor.index() + 1) % 3;
        altered.hands[other].swap(0, 1);
        let view = model.observe(&state, actor).unwrap();
        assert_eq!(model.observe(&altered, actor).unwrap(), view);
        let mut a = SimulationRng::new(23);
        let mut b = SimulationRng::new(23);
        assert_eq!(
            model.simulation_fork(&view, &mut a).unwrap(),
            model
                .simulation_fork(&model.observe(&altered, actor).unwrap(), &mut b)
                .unwrap()
        );
    }

    #[test]
    fn forecast_owner_keeps_arranged_cards_in_sampled_phase() {
        let model = PandemicForwardModel;
        let mut state = model
            .init_state(
                &Parameters {
                    seed: 19,
                    ..Parameters::default()
                },
                2,
            )
            .unwrap();
        let owner = state.public.active_player;
        let remaining = (0..5)
            .map(|_| state.infection_deck.pop_front().unwrap())
            .collect();
        let arranged = vec![state.infection_deck.pop_front().unwrap()];
        state.public.infection_deck_count = state.infection_deck.len();
        state.phase = Phase::Forecast {
            owner,
            remaining,
            arranged,
            resume: Box::new(Phase::Main),
        };
        let view = model.observe(&state, owner).unwrap();
        let mut random = SimulationRng::new(31);
        let sampled = model.simulation_fork(&view, &mut random).unwrap();
        assert_eq!(model.observe(&sampled, owner).unwrap(), view);
        assert_eq!(
            model.available_actions(&sampled, owner).unwrap(),
            model.offered_actions(&view)
        );
        while matches!(state.phase, Phase::Forecast { .. }) {
            model
                .next(&mut state, owner, &Action::ForecastChoose { index: 0 })
                .unwrap();
        }
        let later = model.observe(&state, owner).unwrap();
        assert_eq!(later.known_infection_top.len(), 6);
        assert!(
            state
                .infection_deck
                .iter()
                .take(6)
                .copied()
                .eq(later.known_infection_top.iter().copied())
        );
        let remembered = model.simulation_fork(&later, &mut random).unwrap();
        assert_eq!(model.observe(&remembered, owner).unwrap(), later);
    }

    #[test]
    fn sampled_decisions_cover_complete_random_games() {
        use crate::agents::{Agent, RandomAgent};
        let model = PandemicForwardModel;
        for n in 2..=4 {
            let mut state = model
                .init_state(
                    &Parameters {
                        seed: 70 + n as u64,
                        hands: HandVisibility::Closed,
                        fixed_roles: None,
                    },
                    n,
                )
                .unwrap();
            let mut agent = RandomAgent::new(700 + n as u64);
            let mut belief = SimulationRng::new(900 + n as u64);
            for step in 0..5000 {
                let Decision::Player(actor) = model.next_player(&state) else {
                    break;
                };
                let view = model.observe(&state, actor).unwrap();
                let sampled = model.simulation_fork(&view, &mut belief).unwrap();
                assert_eq!(model.observe(&sampled, actor).unwrap(), view, "step {step}");
                let offered = model.available_actions(&state, actor).unwrap();
                assert_eq!(
                    model.available_actions(&sampled, actor).unwrap(),
                    offered,
                    "step {step}"
                );
                let index = agent.choose(&model, actor, &view, &offered).unwrap();
                model.next(&mut state, actor, &offered[index]).unwrap();
            }
            assert_ne!(state.public.outcome, TeamOutcome::Ongoing);
        }
    }

    #[test]
    fn consent_reveal_constrains_a_hidden_proposer_hand() {
        let model = PandemicForwardModel;
        let mut state = model
            .init_state(
                &Parameters {
                    seed: 41,
                    hands: HandVisibility::Closed,
                    fixed_roles: None,
                },
                2,
            )
            .unwrap();
        let from = state.public.active_player;
        let to = PlayerId::new(1 - from.index());
        let city = state.hands[from.index()]
            .iter()
            .find_map(|card| match card {
                Card::City(city) => Some(*city),
                _ => None,
            })
            .unwrap();
        state.phase = Phase::Consent {
            target: to,
            request: Box::new(Action::Share {
                from,
                to,
                card: Some(city),
            }),
            resume: Box::new(Phase::Main),
        };
        let view = model.observe(&state, to).unwrap();
        let mut random = SimulationRng::new(99);
        let sampled = model.simulation_fork(&view, &mut random).unwrap();
        assert!(sampled.hands[from.index()].contains(&Card::City(city)));
        assert_eq!(model.observe(&sampled, to).unwrap(), view);
    }
}
