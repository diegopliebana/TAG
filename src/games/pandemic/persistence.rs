//! Privileged, versioned Pandemic positions with exact chance continuation.
use super::*;
use crate::core::evaluation::Evaluator;
use crate::replay::{PersistableGame, PersistenceError, ReplayGame, RngData};
use serde::{Deserialize, Serialize};

pub(super) mod array_48 {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<T: Serialize, S: Serializer>(
        items: &[T; 48],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        items.as_slice().serialize(serializer)
    }
    pub fn deserialize<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<[T; 48], D::Error> {
        let items = Vec::<T>::deserialize(deserializer)?;
        items
            .try_into()
            .map_err(|_: Vec<T>| serde::de::Error::custom("expected 48 cities"))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SavedState {
    public: PublicState,
    hands: Vec<Vec<Card>>,
    player_deck: Vec<Card>,
    infection_deck: Vec<u8>,
    contingency: Vec<Option<Event>>,
    removed_events: Vec<Event>,
    forecast_known: Vec<Vec<u8>>,
    phase: Phase,
    quiet_night_turn: Option<u32>,
    operations_flight_used: bool,
    chance: RngData,
}

fn invalid(message: impl std::fmt::Display) -> PersistenceError {
    PersistenceError::Invalid(message.to_string())
}

fn phase_cards(
    phase: &Phase,
    players: &mut Vec<Card>,
    infections: &mut Vec<u8>,
    depth: usize,
    seats: usize,
) -> Result<(), PersistenceError> {
    if depth > 16 {
        return Err(invalid("Pandemic phase nesting exceeds the event limit"));
    }
    match phase {
        Phase::Main | Phase::Finished => {}
        Phase::Window { next_seat, resume } => {
            if *next_seat >= seats {
                return Err(invalid("invalid event-window seat"));
            }
            phase_cards(resume, players, infections, depth + 1, seats)?;
        }
        Phase::Consent {
            target,
            request,
            resume,
        } => {
            let valid_request = match request.as_ref() {
                Action::Share { from, to, card } => {
                    from.index() < seats
                        && to.index() < seats
                        && card.is_none_or(|city| usize::from(city) < CITY_COUNT)
                }
                Action::Move {
                    pawn, city, card, ..
                } => {
                    pawn.index() < seats
                        && usize::from(*city) < CITY_COUNT
                        && card.is_none_or(|city| usize::from(city) < CITY_COUNT)
                }
                Action::PlayEvent {
                    target: EventTarget::Airlift { pawn, city },
                    ..
                } => pawn.index() < seats && usize::from(*city) < CITY_COUNT,
                _ => false,
            };
            if target.index() >= seats || !valid_request {
                return Err(invalid("invalid consent request"));
            }
            phase_cards(resume, players, infections, depth + 1, seats)?;
        }
        Phase::Forecast {
            owner,
            remaining,
            arranged,
            resume,
        } => {
            if owner.index() >= seats
                || remaining.is_empty()
                || remaining.len() + arranged.len() > 6
            {
                return Err(invalid("invalid Forecast preview"));
            }
            infections.extend(remaining);
            infections.extend(arranged);
            phase_cards(resume, players, infections, depth + 1, seats)?;
        }
        Phase::Discard { owner, resume } => {
            if owner.index() >= seats {
                return Err(invalid("invalid discard seat"));
            }
            phase_cards(resume, players, infections, depth + 1, seats)?;
        }
        Phase::Draw { pending } | Phase::Intensify { pending } => {
            if pending.len() > 2 {
                return Err(invalid("invalid pending player draw"));
            }
            players.extend(pending);
        }
        Phase::Infect { remaining } => {
            if *remaining > 4 {
                return Err(invalid("invalid pending infection count"));
            }
        }
    }
    Ok(())
}

impl PersistableGame for PandemicForwardModel {
    type SavedState = SavedState;
    const GAME_ID: &'static str = "pandemic";
    const RULES_VERSION: u32 = 7;

    fn storage_units(_: &Parameters) -> Option<usize> {
        Some(CITY_COUNT * DISEASE_COUNT)
    }
    fn validation_work(_: &Parameters, _: &SavedState) -> Option<usize> {
        Some(4096)
    }

    fn state_data(&self, state: &State) -> SavedState {
        SavedState {
            public: state.public.clone(),
            hands: state.hands.clone(),
            player_deck: state.player_deck.iter().copied().collect(),
            infection_deck: state.infection_deck.iter().copied().collect(),
            contingency: state.contingency.clone(),
            removed_events: state.removed_events.clone(),
            forecast_known: state.forecast_known.clone(),
            phase: state.phase.clone(),
            quiet_night_turn: state.quiet_night_turn,
            operations_flight_used: state.operations_flight_used,
            chance: RngData::from_snapshot(state.random.snapshot().generator),
        }
    }

    fn restore_state(
        &self,
        parameters: &Parameters,
        data: &SavedState,
    ) -> Result<State, PersistenceError> {
        let n = data.hands.len();
        let p = &data.public;
        if !(2..=4).contains(&n)
            || p.hands_visibility != parameters.hands
            || p.roles.len() != n
            || p.locations.len() != n
            || p.hand_counts.len() != n
            || data.contingency.len() != n
            || data.forecast_known.len() != n
            || p.active_player.index() >= n
            || p.locations
                .iter()
                .any(|&city| usize::from(city) >= CITY_COUNT)
            || p.actions_used > 4
            || p.outbreaks > 8
            || p.infection_rate_index > 6
            || p.player_deck_count != data.player_deck.len()
            || p.infection_deck_count != data.infection_deck.len()
            || p.hand_counts != data.hands.iter().map(Vec::len).collect::<Vec<_>>()
            || p.stations.iter().filter(|&&placed| placed).count() > 6
            || p.roles
                .iter()
                .any(|role| p.roles.iter().filter(|r| *r == role).count() != 1)
            || (parameters.fixed_roles.is_some()
                && parameters.fixed_roles.as_ref() != Some(&p.roles))
        {
            return Err(invalid("invalid Pandemic dimensions or setup"));
        }
        let mut player_cards = data.player_deck.clone();
        player_cards.extend(data.hands.iter().flatten().copied());
        player_cards.extend(p.player_discard.iter().copied());
        player_cards.extend(data.contingency.iter().flatten().copied().map(Card::Event));
        player_cards.extend(data.removed_events.iter().copied().map(Card::Event));
        let mut pending_infections = Vec::new();
        phase_cards(
            &data.phase,
            &mut player_cards,
            &mut pending_infections,
            0,
            n,
        )?;
        player_cards.extend(std::iter::repeat_n(
            Card::Epidemic,
            usize::from(p.infection_rate_index),
        ));
        let mut expected = (0..CITY_COUNT as u8).map(Card::City).collect::<Vec<_>>();
        expected.extend(Event::ALL.map(Card::Event));
        expected.extend([Card::Epidemic; EPIDEMIC_COUNT]);
        player_cards.sort_unstable();
        expected.sort_unstable();
        if player_cards != expected {
            return Err(invalid("Pandemic player-card inventory differs"));
        }
        let mut infections = data.infection_deck.clone();
        infections.extend(p.infection_discard.iter().copied());
        infections.extend(p.removed_infections.iter().copied());
        infections.extend(pending_infections);
        if infections
            .iter()
            .any(|&city| usize::from(city) >= CITY_COUNT)
        {
            return Err(invalid("invalid infection city"));
        }
        infections.sort_unstable();
        if infections != (0..CITY_COUNT as u8).collect::<Vec<_>>() {
            return Err(invalid("Pandemic infection-card inventory differs"));
        }
        if data.forecast_known.iter().any(|known| {
            known.len() > 6
                || !data.infection_deck.starts_with(known)
                || known.iter().any(|&city| city as usize >= CITY_COUNT)
        }) {
            return Err(invalid("Pandemic retained Forecast order differs"));
        }
        for disease in Disease::ALL {
            let color = disease.index();
            if p.cubes.iter().any(|city| city[color] > 3)
                || usize::from(p.cube_supply[color])
                    + p.cubes
                        .iter()
                        .map(|city| usize::from(city[color]))
                        .sum::<usize>()
                    != 24
                || (p.eradicated[color]
                    && (!p.cured[color] || p.cubes.iter().any(|city| city[color] != 0)))
            {
                return Err(invalid("Pandemic cube or cure status differs"));
            }
        }
        if (p.outcome == TeamOutcome::Ongoing) != !matches!(data.phase, Phase::Finished)
            || (p.outcome == TeamOutcome::Won) != p.cured.iter().all(|&c| c)
            || matches!(p.outcome, TeamOutcome::Lost(LossReason::Outbreaks)) != (p.outbreaks >= 8)
            || data
                .quiet_night_turn
                .is_some_and(|turn| turn < p.turn_number || turn > p.turn_number + 1)
        {
            return Err(invalid("Pandemic phase or result differs"));
        }
        let chance = data.chance.snapshot()?;
        if chance.initial_seed != parameters.seed {
            return Err(invalid("Pandemic chance seed disagrees with setup"));
        }
        let random =
            ChanceRng::from_snapshot(&ChanceRngSnapshot { generator: chance }).map_err(invalid)?;
        let state = State {
            public: p.clone(),
            hands: data.hands.clone(),
            player_deck: data.player_deck.iter().copied().collect(),
            infection_deck: data.infection_deck.iter().copied().collect(),
            contingency: data.contingency.clone(),
            removed_events: data.removed_events.clone(),
            forecast_known: data.forecast_known.clone(),
            phase: data.phase.clone(),
            quiet_night_turn: data.quiet_night_turn,
            operations_flight_used: data.operations_flight_used,
            random,
        };
        let phase_seat = match &state.phase {
            Phase::Window { next_seat, .. } => Some(*next_seat),
            Phase::Consent { target, .. }
            | Phase::Discard { owner: target, .. }
            | Phase::Forecast { owner: target, .. } => Some(target.index()),
            _ => None,
        };
        if phase_seat.is_some_and(|seat| seat >= n)
            || (p.outcome == TeamOutcome::Ongoing
                && matches!(self.next_player(&state), Decision::Finished))
        {
            return Err(invalid("invalid Pandemic decision phase"));
        }
        Ok(state)
    }
}

#[derive(Default)]
pub struct ReplayEvaluator;
impl Evaluator<State> for ReplayEvaluator {
    type Error = Error;
    fn evaluate(&mut self, state: &State, player: PlayerId) -> Result<f64, Error> {
        PandemicForwardModel.player_score(state, player)
    }
}
impl Checkpoint for ReplayEvaluator {
    type Snapshot = ();
    type RestoreError = std::convert::Infallible;
    fn snapshot(&self) {}
    fn from_snapshot(_: &()) -> Result<Self, Self::RestoreError> {
        Ok(Self)
    }
}
impl ReplayGame for PandemicForwardModel {
    type SavedEvaluator = ReplayEvaluator;
    fn verification_work(_: &Parameters, _: bool) -> Option<usize> {
        Some(4096)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forecast_preview_roundtrips_and_stays_out_of_the_deck() {
        let model = PandemicForwardModel;
        let parameters = Parameters {
            seed: 42,
            ..Parameters::default()
        };
        let mut state = model.init_state(&parameters, 2).unwrap();
        let preview = (0..3)
            .map(|_| state.infection_deck.pop_front().unwrap())
            .collect::<Vec<_>>();
        state.public.infection_deck_count = state.infection_deck.len();
        state.phase = Phase::Forecast {
            owner: PlayerId::new(0),
            remaining: preview[1..].to_vec(),
            arranged: preview[..1].to_vec(),
            resume: Box::new(Phase::Main),
        };
        let saved = model.state_data(&state);
        let restored = model.restore_state(&parameters, &saved).unwrap();
        assert_eq!(state, restored);
        let mut changed = saved.clone();
        changed.infection_deck[0] = changed.infection_deck[1];
        assert!(model.restore_state(&parameters, &changed).is_err());
    }

    #[test]
    fn state_rejects_wrong_seed_and_duplicate_hidden_card() {
        let model = PandemicForwardModel;
        let parameters = Parameters {
            seed: 42,
            ..Parameters::default()
        };
        let state = model.init_state(&parameters, 2).unwrap();
        let mut saved = model.state_data(&state);
        saved.hands[0][0] = saved.hands[0][1];
        assert!(model.restore_state(&parameters, &saved).is_err());
        let saved = model.state_data(&state);
        assert!(
            model
                .restore_state(
                    &Parameters {
                        seed: 43,
                        ..parameters
                    },
                    &saved
                )
                .is_err()
        );
    }

    #[test]
    fn state_rejects_invalid_players_and_cities_in_pending_consent() {
        let model = PandemicForwardModel;
        let parameters = Parameters {
            seed: 42,
            ..Parameters::default()
        };
        let state = model.init_state(&parameters, 2).unwrap();
        let requests = [
            Action::Share {
                from: PlayerId::new(99),
                to: PlayerId::new(1),
                card: None,
            },
            Action::Move {
                pawn: PlayerId::new(99),
                kind: MoveKind::Drive,
                city: 1,
                card: None,
            },
            Action::PlayEvent {
                event: Event::Airlift,
                target: EventTarget::Airlift {
                    pawn: PlayerId::new(99),
                    city: 1,
                },
                source: EventSource::Hand,
            },
            Action::Share {
                from: PlayerId::new(0),
                to: PlayerId::new(1),
                card: Some(CITY_COUNT as u8),
            },
        ];
        for request in requests {
            let mut saved = model.state_data(&state);
            saved.phase = Phase::Consent {
                target: PlayerId::new(1),
                request: Box::new(request),
                resume: Box::new(Phase::Main),
            };
            assert!(model.restore_state(&parameters, &saved).is_err());
        }
    }

    #[test]
    fn retained_forecast_order_roundtrips_and_rejects_wrong_prefix() {
        let model = PandemicForwardModel;
        let parameters = Parameters {
            seed: 42,
            ..Parameters::default()
        };
        let mut state = model.init_state(&parameters, 2).unwrap();
        state.forecast_known[0] = state.infection_deck.iter().take(3).copied().collect();
        let saved = model.state_data(&state);
        assert_eq!(model.restore_state(&parameters, &saved).unwrap(), state);
        let mut changed = saved.clone();
        changed.forecast_known[0].swap(0, 1);
        assert!(model.restore_state(&parameters, &changed).is_err());
    }
}
