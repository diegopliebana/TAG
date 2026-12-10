//! Fixed action IDs and permitted numeric observations for Pandemic research.
use super::*;
use crate::learning::{
    ActionMapping, ActionSpec, DType, EncodedObservation, EncodingConfiguration, EncodingIdentity,
    Float32Tensor, LearningError, LearningGame, LearningLimits, LearningSpec, PayloadSpec,
    ResultTag, TensorSpec, metadata_spec,
};

const MOVE_KINDS: usize = 6;
const CARD_SLOT: usize = CITY_COUNT + 1;
const CURE_OPTIONS: usize = 1287; // 12 choose 4, then 12 choose 5.

fn invalid(message: impl Into<String>) -> LearningError {
    LearningError::Invalid(message.into())
}

struct Offsets {
    build: usize,
    treat: usize,
    share: usize,
    cure: usize,
    take: usize,
    event: usize,
    forecast: usize,
    accept_share: usize,
    accept_move: usize,
    decline: usize,
    discard: usize,
    end: usize,
    pass: usize,
    size: usize,
}
fn offsets(n: usize) -> Offsets {
    let build = n * MOVE_KINDS * CITY_COUNT * CARD_SLOT;
    let treat = build + CITY_COUNT * CARD_SLOT;
    let share = treat + DISEASE_COUNT;
    let cure = share + n * n * CARD_SLOT;
    let take = cure + DISEASE_COUNT * CURE_OPTIONS;
    let event = take + Event::ALL.len();
    let forecast = event + 2 * (n * CITY_COUNT + CITY_COUNT * CARD_SLOT + 1 + 1 + CITY_COUNT);
    let accept_share = forecast + 6;
    let accept_move = accept_share + CITY_COUNT;
    let decline = accept_move + 1;
    let discard = decline + 1;
    let end = discard + CITY_COUNT + Event::ALL.len();
    let pass = end + 1;
    Offsets {
        build,
        treat,
        share,
        cure,
        take,
        event,
        forecast,
        accept_share,
        accept_move,
        decline,
        discard,
        end,
        pass,
        size: pass + 1,
    }
}
fn card_slot(card: Option<u8>) -> Result<usize, LearningError> {
    match card {
        None => Ok(0),
        Some(city) if (city as usize) < CITY_COUNT => Ok(city as usize + 1),
        _ => Err(invalid("city card outside Pandemic catalog")),
    }
}
fn city(city: u8) -> Result<usize, LearningError> {
    ((city as usize) < CITY_COUNT)
        .then_some(city as usize)
        .ok_or_else(|| invalid("city outside Pandemic catalog"))
}
fn card_from_slot(slot: usize) -> Option<u8> {
    (slot > 0).then(|| (slot - 1) as u8)
}
fn move_kind(kind: MoveKind) -> usize {
    match kind {
        MoveKind::Drive => 0,
        MoveKind::DirectFlight => 1,
        MoveKind::CharterFlight => 2,
        MoveKind::ShuttleFlight => 3,
        MoveKind::OperationsFlight => 4,
        MoveKind::DispatcherGather => 5,
    }
}
fn event_target(event: Event, target: EventTarget, n: usize) -> Result<usize, LearningError> {
    let airlift = n * CITY_COUNT;
    let grant = CITY_COUNT * CARD_SLOT;
    match (event, target) {
        (Event::Airlift, EventTarget::Airlift { pawn, city: dest }) if pawn.index() < n => {
            Ok(pawn.index() * CITY_COUNT + city(dest)?)
        }
        (
            Event::GovernmentGrant,
            EventTarget::GovernmentGrant {
                city: dest,
                replace,
            },
        ) => Ok(airlift + city(dest)? * CARD_SLOT + card_slot(replace)?),
        (Event::OneQuietNight, EventTarget::QuietNight) => Ok(airlift + grant),
        (Event::Forecast, EventTarget::Forecast) => Ok(airlift + grant + 1),
        (Event::ResilientPopulation, EventTarget::ResilientPopulation { city: dest }) => {
            Ok(airlift + grant + 2 + city(dest)?)
        }
        _ => Err(invalid("event and target differ")),
    }
}
fn cure_rank(disease: Disease, cards: &[u8]) -> Result<usize, LearningError> {
    if cards.len() != 4 && cards.len() != 5 {
        return Err(invalid("cure requires four or five city cards"));
    }
    let catalog = (0..CITY_COUNT as u8)
        .filter(|&c| CITIES[c as usize].disease == disease)
        .collect::<Vec<_>>();
    let mut positions = cards
        .iter()
        .map(|&card| {
            catalog
                .iter()
                .position(|&c| c == card)
                .ok_or_else(|| invalid("cure card has wrong disease"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    positions.sort_unstable();
    if positions.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(invalid("duplicate cure card"));
    }
    let count = positions.len();
    let mut rank = if count == 5 { 495 } else { 0 };
    let mut previous = 0;
    for (i, &position) in positions.iter().enumerate() {
        for candidate in previous..position {
            rank += binomial(catalog.len() - candidate - 1, count - i - 1);
        }
        previous = position + 1;
    }
    Ok(rank)
}
fn binomial(n: usize, k: usize) -> usize {
    if k > n {
        return 0;
    }
    (0..k).fold(1, |value, i| value * (n - i) / (i + 1))
}
fn cure_unrank(disease: Disease, mut rank: usize) -> Vec<u8> {
    let catalog = (0..CITY_COUNT as u8)
        .filter(|&city| CITIES[city as usize].disease == disease)
        .collect::<Vec<_>>();
    let count = if rank < 495 {
        4
    } else {
        rank -= 495;
        5
    };
    let mut cards = Vec::with_capacity(count);
    let mut start = 0;
    for i in 0..count {
        for candidate in start..catalog.len() {
            let block = binomial(catalog.len() - candidate - 1, count - i - 1);
            if rank < block {
                cards.push(catalog[candidate]);
                start = candidate + 1;
                break;
            }
            rank -= block;
        }
    }
    cards
}
fn identity(n: usize, visibility: HandVisibility) -> EncodingIdentity {
    EncodingIdentity {
        game: "pandemic",
        rules_version: 7,
        encoding_version: 1,
        player_count: n,
        configuration: EncodingConfiguration::Named(
            [(
                "hands".into(),
                match visibility {
                    HandVisibility::Open => "open".into(),
                    HandVisibility::Closed => "closed".into(),
                },
            )]
            .into(),
        ),
    }
}
fn tensor(
    name: &'static str,
    shape: Vec<usize>,
    axes: Vec<&'static str>,
    components: Vec<&'static str>,
    bounds: (i64, i64),
) -> PayloadSpec {
    PayloadSpec::Features(TensorSpec {
        name,
        dtype: DType::Float32,
        shape,
        axes,
        components,
        bounds: Some(bounds),
    })
}
fn layouts(n: usize) -> Vec<PayloadSpec> {
    vec![
        tensor(
            "cities",
            vec![CITY_COUNT, 6],
            vec!["city", "component"],
            vec![
                "blue_cubes",
                "yellow_cubes",
                "black_cubes",
                "red_cubes",
                "station",
                "printed_disease_0_to_3",
            ],
            (0, 3),
        ),
        tensor(
            "players",
            vec![n, 5],
            vec!["absolute_seat", "component"],
            vec![
                "location_plus_one",
                "role_0_to_6",
                "hand_count",
                "is_observer",
                "is_active",
            ],
            (0, 48),
        ),
        tensor(
            "hands",
            vec![n, 53],
            vec!["absolute_seat", "card_0_to_52"],
            vec!["city_0_to_47_then_five_events; hidden=-1"],
            (-1, 1),
        ),
        tensor(
            "infection_cards",
            vec![CITY_COUNT],
            vec!["city"],
            vec!["unseen=0_discard=1_removed=2_forecast_remaining=3_forecast_arranged=4"],
            (0, 4),
        ),
        tensor(
            "infection_order",
            vec![18],
            vec!["six_known_top_then_six_forecast_remaining_then_six_arranged"],
            vec!["city_plus_one; zero_is_empty"],
            (0, 48),
        ),
        tensor(
            "context",
            vec![19],
            vec!["component"],
            vec![
                "actions_used",
                "turn_number",
                "outbreaks",
                "infection_rate_index",
                "player_deck_count",
                "infection_deck_count",
                "blue_supply",
                "yellow_supply",
                "black_supply",
                "red_supply",
                "blue_cured",
                "yellow_cured",
                "black_cured",
                "red_cured",
                "blue_eradicated",
                "yellow_eradicated",
                "black_eradicated",
                "red_eradicated",
                "quiet_night_queued",
            ],
            (0, 1000000),
        ),
        tensor(
            "terminal_values",
            vec![n],
            vec!["absolute_seat"],
            vec!["ongoing=0_win=1_loss=-1"],
            (-1, 1),
        ),
    ]
}
impl LearningGame for PandemicForwardModel {
    fn learning_spec(
        &self,
        parameters: &Parameters,
        limits: LearningLimits,
    ) -> Result<LearningSpec, LearningError> {
        self.learning_spec_for_players(parameters, 2, limits)
    }
    fn learning_spec_for_players(
        &self,
        parameters: &Parameters,
        n: usize,
        limits: LearningLimits,
    ) -> Result<LearningSpec, LearningError> {
        if !(2..=4).contains(&n)
            || parameters
                .fixed_roles
                .as_ref()
                .is_some_and(|roles| roles.len() != n)
        {
            return Err(invalid("Pandemic requires two to four players"));
        }
        let size = offsets(n).size;
        if limits.max_cells < CITY_COUNT || limits.max_bytes < size + 8 * size {
            return Err(LearningError::ResourceLimit);
        }
        Ok(LearningSpec {
            identity: identity(n, parameters.hands),
            payloads: layouts(n),
            metadata: metadata_spec(n),
            actions: ActionSpec {
                size,
                mapping: ActionMapping::Indexed,
            },
            heuristic: None,
        })
    }
    fn encode(
        &self,
        o: &Observation,
        names: &[&str],
        limits: LearningLimits,
    ) -> Result<EncodedObservation, LearningError> {
        let p = &o.public;
        let n = p.roles.len();
        if !(2..=4).contains(&n)
            || o.observer.index() >= n
            || p.locations.len() != n
            || p.hand_counts.len() != n
            || o.visible_hands.len() != n
            || o.contingency.len() != n
            || p.active_player.index() >= n
            || p.locations
                .iter()
                .any(|&location| location as usize >= CITY_COUNT)
            || o.visible_hands[o.observer.index()].is_none()
        {
            return Err(invalid("inconsistent Pandemic observation"));
        }
        let spec = self.learning_spec_for_players(
            &Parameters {
                hands: p.hands_visibility,
                ..Parameters::default()
            },
            n,
            limits,
        )?;
        let offered = self.offered_actions(o);
        let offered_action_ids = offered
            .iter()
            .map(|action| self.action_id(o, action))
            .collect::<Result<Vec<_>, _>>()?;
        let mut action_mask = vec![false; spec.actions.size];
        for &id in &offered_action_ids {
            action_mask[id] = true;
        }
        let mut tensors = Vec::new();
        let mut bytes = spec.actions.size + offered_action_ids.len() * 8;
        for (i, &name) in names.iter().enumerate() {
            if names[..i].contains(&name) {
                return Err(invalid(format!("duplicate payload: {name}")));
            }
            let descriptor = spec
                .payloads
                .iter()
                .find(|payload| payload.name() == name)
                .ok_or_else(|| LearningError::UnsupportedPayload(name.into()))?
                .tensor()
                .expect("feature tensor");
            let values: Vec<f32> = match name {
                "cities" => (0..CITY_COUNT)
                    .flat_map(|city| {
                        let cubes = p.cubes[city];
                        [
                            cubes[0] as f32,
                            cubes[1] as f32,
                            cubes[2] as f32,
                            cubes[3] as f32,
                            f32::from(p.stations[city]),
                            CITIES[city].disease.index() as f32,
                        ]
                    })
                    .collect(),
                "players" => (0..n)
                    .flat_map(|seat| {
                        [
                            (p.locations[seat] + 1) as f32,
                            p.roles[seat] as usize as f32,
                            p.hand_counts[seat] as f32,
                            f32::from(seat == o.observer.index()),
                            f32::from(seat == p.active_player.index()),
                        ]
                    })
                    .collect(),
                "hands" => o
                    .visible_hands
                    .iter()
                    .flat_map(|hand| {
                        let mut row = vec![-1.; 53];
                        if let Some(cards) = hand {
                            row.fill(0.);
                            for &card in cards {
                                match card {
                                    Card::City(city) if (city as usize) < CITY_COUNT => {
                                        row[city as usize] = 1.
                                    }
                                    Card::Event(event) => row[CITY_COUNT + event as usize] = 1.,
                                    _ => {}
                                }
                            }
                        }
                        row
                    })
                    .collect(),
                "infection_cards" => {
                    let mut row = vec![0.; CITY_COUNT];
                    for &city in &p.infection_discard {
                        if (city as usize) < CITY_COUNT {
                            row[city as usize] = 1.;
                        }
                    }
                    for &city in &p.removed_infections {
                        if (city as usize) < CITY_COUNT {
                            row[city as usize] = 2.;
                        }
                    }
                    if let ObservedPhase::Forecast {
                        remaining,
                        arranged,
                        ..
                    } = &o.phase
                    {
                        for &city in remaining {
                            if (city as usize) < CITY_COUNT {
                                row[city as usize] = 3.;
                            }
                        }
                        for &city in arranged {
                            if (city as usize) < CITY_COUNT {
                                row[city as usize] = 4.;
                            }
                        }
                    }
                    row
                }
                "infection_order" => {
                    let mut row = vec![0.; 18];
                    for (i, &city) in o.known_infection_top.iter().take(6).enumerate() {
                        row[i] = f32::from(city) + 1.;
                    }
                    if let ObservedPhase::Forecast {
                        remaining,
                        arranged,
                        ..
                    } = &o.phase
                    {
                        for (i, &city) in remaining.iter().take(6).enumerate() {
                            row[6 + i] = f32::from(city) + 1.;
                        }
                        for (i, &city) in arranged.iter().take(6).enumerate() {
                            row[12 + i] = f32::from(city) + 1.;
                        }
                    }
                    row
                }
                "context" => vec![
                    p.actions_used as f32,
                    p.turn_number as f32,
                    p.outbreaks as f32,
                    p.infection_rate_index as f32,
                    p.player_deck_count as f32,
                    p.infection_deck_count as f32,
                    p.cube_supply[0] as f32,
                    p.cube_supply[1] as f32,
                    p.cube_supply[2] as f32,
                    p.cube_supply[3] as f32,
                    f32::from(p.cured[0]),
                    f32::from(p.cured[1]),
                    f32::from(p.cured[2]),
                    f32::from(p.cured[3]),
                    f32::from(p.eradicated[0]),
                    f32::from(p.eradicated[1]),
                    f32::from(p.eradicated[2]),
                    f32::from(p.eradicated[3]),
                    f32::from(o.quiet_night_turn.is_some()),
                ],
                "terminal_values" => vec![
                    match p.outcome {
                        TeamOutcome::Ongoing => 0.,
                        TeamOutcome::Won => 1.,
                        TeamOutcome::Lost(_) => -1.,
                    };
                    n
                ],
                _ => unreachable!("validated payload"),
            };
            bytes = bytes
                .checked_add(values.len() * 4)
                .ok_or(LearningError::Overflow)?;
            if bytes > limits.max_bytes {
                return Err(LearningError::ResourceLimit);
            }
            tensors.push(Float32Tensor {
                name: descriptor.name,
                shape: descriptor.shape.clone(),
                values,
            });
        }
        let next_player = match &o.phase {
            ObservedPhase::Main => Some(p.active_player),
            ObservedPhase::Window { seat } => Some(*seat),
            ObservedPhase::Consent { target, .. } => Some(*target),
            ObservedPhase::Forecast { owner, .. } | ObservedPhase::Discard { owner, .. } => {
                Some(*owner)
            }
            ObservedPhase::Finished => None,
        };
        let results = vec![
            match p.outcome {
                TeamOutcome::Ongoing => ResultTag::Ongoing,
                TeamOutcome::Won => ResultTag::Win,
                TeamOutcome::Lost(_) => ResultTag::Loss,
            };
            n
        ];
        Ok(EncodedObservation {
            identity: identity(n, p.hands_visibility),
            observer: o.observer,
            next_player,
            tensors,
            progress: [
                i64::from(p.turn_number) * 32 + i64::from(p.actions_used),
                i64::from(p.turn_number),
                i64::from(p.turn_number),
                0,
            ],
            results,
            action_mask,
            offered_action_ids,
        })
    }
    fn action_id(&self, o: &Observation, action: &Action) -> Result<usize, LearningError> {
        let n = o.public.roles.len();
        if !(2..=4).contains(&n) {
            return Err(invalid("invalid player count"));
        }
        let x = offsets(n);
        Ok(match action {
            Action::Move {
                pawn,
                kind,
                city: dest,
                card,
            } if pawn.index() < n => {
                ((pawn.index() * MOVE_KINDS + move_kind(*kind)) * CITY_COUNT + city(*dest)?)
                    * CARD_SLOT
                    + card_slot(*card)?
            }
            Action::BuildStation {
                city: dest,
                replace,
            } => x.build + city(*dest)? * CARD_SLOT + card_slot(*replace)?,
            Action::Treat { disease } => x.treat + disease.index(),
            Action::Share { from, to, card } if from.index() < n && to.index() < n => {
                x.share + ((from.index() * n + to.index()) * CARD_SLOT) + card_slot(*card)?
            }
            Action::Cure { disease, cards } => {
                x.cure + disease.index() * CURE_OPTIONS + cure_rank(*disease, cards)?
            }
            Action::TakeEvent { event } => x.take + *event as usize,
            Action::PlayEvent {
                event,
                target,
                source,
            } => {
                x.event
                    + (match source {
                        EventSource::Hand => 0,
                        EventSource::Contingency => 1,
                    }) * ((x.forecast - x.event) / 2)
                    + event_target(*event, *target, n)?
            }
            Action::ForecastChoose { index } if *index < 6 => x.forecast + *index as usize,
            Action::AcceptShare { card } => x.accept_share + city(*card)?,
            Action::AcceptMove => x.accept_move,
            Action::Decline => x.decline,
            Action::Discard {
                card: Card::City(city_card),
            } => x.discard + city(*city_card)?,
            Action::Discard {
                card: Card::Event(event),
            } => x.discard + CITY_COUNT + *event as usize,
            Action::EndActions => x.end,
            Action::Pass => x.pass,
            _ => return Err(invalid("action outside Pandemic policy domain")),
        })
    }
    fn action_from_id(&self, o: &Observation, id: usize) -> Result<Action, LearningError> {
        let n = o.public.roles.len();
        if !(2..=4).contains(&n) || id >= offsets(n).size {
            return Err(invalid("action ID outside Pandemic policy domain"));
        }
        let x = offsets(n);
        if (x.cure..x.take).contains(&id)
            && let Some(action) = self
                .offered_actions(o)
                .into_iter()
                .find(|action| self.action_id(o, action).ok() == Some(id))
        {
            return Ok(action);
        }
        Ok(if id < x.build {
            let card = card_from_slot(id % CARD_SLOT);
            let value = id / CARD_SLOT;
            let dest = (value % CITY_COUNT) as u8;
            let value = value / CITY_COUNT;
            let kind = [
                MoveKind::Drive,
                MoveKind::DirectFlight,
                MoveKind::CharterFlight,
                MoveKind::ShuttleFlight,
                MoveKind::OperationsFlight,
                MoveKind::DispatcherGather,
            ][value % MOVE_KINDS];
            Action::Move {
                pawn: PlayerId::new(value / MOVE_KINDS),
                kind,
                city: dest,
                card,
            }
        } else if id < x.treat {
            let value = id - x.build;
            Action::BuildStation {
                city: (value / CARD_SLOT) as u8,
                replace: card_from_slot(value % CARD_SLOT),
            }
        } else if id < x.share {
            Action::Treat {
                disease: Disease::ALL[id - x.treat],
            }
        } else if id < x.cure {
            let value = (id - x.share) / CARD_SLOT;
            Action::Share {
                from: PlayerId::new(value / n),
                to: PlayerId::new(value % n),
                card: card_from_slot((id - x.share) % CARD_SLOT),
            }
        } else if id < x.take {
            let value = id - x.cure;
            let disease = Disease::ALL[value / CURE_OPTIONS];
            Action::Cure {
                disease,
                cards: cure_unrank(disease, value % CURE_OPTIONS),
            }
        } else if id < x.event {
            Action::TakeEvent {
                event: Event::ALL[id - x.take],
            }
        } else if id < x.forecast {
            let per_source = (x.forecast - x.event) / 2;
            let value = id - x.event;
            let source = if value < per_source {
                EventSource::Hand
            } else {
                EventSource::Contingency
            };
            let target = value % per_source;
            let airlift = n * CITY_COUNT;
            let grant = CITY_COUNT * CARD_SLOT;
            let (event, target) = if target < airlift {
                (
                    Event::Airlift,
                    EventTarget::Airlift {
                        pawn: PlayerId::new(target / CITY_COUNT),
                        city: (target % CITY_COUNT) as u8,
                    },
                )
            } else if target < airlift + grant {
                let part = target - airlift;
                (
                    Event::GovernmentGrant,
                    EventTarget::GovernmentGrant {
                        city: (part / CARD_SLOT) as u8,
                        replace: card_from_slot(part % CARD_SLOT),
                    },
                )
            } else if target == airlift + grant {
                (Event::OneQuietNight, EventTarget::QuietNight)
            } else if target == airlift + grant + 1 {
                (Event::Forecast, EventTarget::Forecast)
            } else {
                (
                    Event::ResilientPopulation,
                    EventTarget::ResilientPopulation {
                        city: (target - airlift - grant - 2) as u8,
                    },
                )
            };
            Action::PlayEvent {
                event,
                target,
                source,
            }
        } else if id < x.accept_share {
            Action::ForecastChoose {
                index: (id - x.forecast) as u8,
            }
        } else if id < x.accept_move {
            Action::AcceptShare {
                card: (id - x.accept_share) as u8,
            }
        } else if id == x.accept_move {
            Action::AcceptMove
        } else if id == x.decline {
            Action::Decline
        } else if id < x.end {
            let value = id - x.discard;
            Action::Discard {
                card: if value < CITY_COUNT {
                    Card::City(value as u8)
                } else {
                    Card::Event(Event::ALL[value - CITY_COUNT])
                },
            }
        } else if id == x.end {
            Action::EndActions
        } else {
            Action::Pass
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn offered_actions_have_unique_stable_ids_and_permitted_masks() {
        let model = PandemicForwardModel;
        for n in 2..=4 {
            for hands in [HandVisibility::Open, HandVisibility::Closed] {
                let mut state = model
                    .init_state(
                        &Parameters {
                            seed: 53,
                            hands,
                            fixed_roles: None,
                        },
                        n,
                    )
                    .unwrap();
                for _ in 0..n {
                    let Decision::Player(actor) = model.next_player(&state) else {
                        panic!("expected conversation")
                    };
                    model.next(&mut state, actor, &Action::Pass).unwrap();
                }
                let Decision::Player(actor) = model.next_player(&state) else {
                    panic!("expected main actor")
                };
                let observation = model.observe(&state, actor).unwrap();
                let spec = model
                    .learning_spec_for_players(
                        &Parameters {
                            seed: 53,
                            hands,
                            fixed_roles: None,
                        },
                        n,
                        LearningLimits::default(),
                    )
                    .unwrap();
                let encoded = model
                    .encode(
                        &observation,
                        &["cities", "players", "hands", "context"],
                        LearningLimits::default(),
                    )
                    .unwrap();
                assert_eq!(encoded.identity, spec.identity);
                assert_eq!(encoded.action_mask.len(), spec.actions.size);
                let offered = model.offered_actions(&observation);
                assert_eq!(encoded.offered_action_ids.len(), offered.len());
                let mut seen = HashSet::new();
                for (action, &id) in offered.iter().zip(&encoded.offered_action_ids) {
                    assert!(seen.insert(id), "two distinct actions share policy ID {id}");
                    assert!(encoded.action_mask[id]);
                    assert_eq!(model.action_from_id(&observation, id).unwrap(), *action);
                }
                assert_eq!(
                    encoded.action_mask.iter().filter(|&&legal| legal).count(),
                    offered.len()
                );
                let hidden_rows = encoded.tensors.iter().find(|t| t.name == "hands").unwrap();
                if hands == HandVisibility::Closed {
                    assert!(
                        hidden_rows
                            .values
                            .as_chunks::<53>()
                            .0
                            .iter()
                            .enumerate()
                            .any(|(seat, row)| seat != actor.index()
                                && row.iter().all(|&value| value == -1.))
                    );
                }
            }
        }
    }

    #[test]
    fn every_cure_set_has_one_id_independent_of_card_order() {
        let model = PandemicForwardModel;
        let state = model.init_state(&Parameters::default(), 2).unwrap();
        let Decision::Player(actor) = model.next_player(&state) else {
            panic!("expected actor")
        };
        let observation = model.observe(&state, actor).unwrap();
        for disease in Disease::ALL {
            let catalog = (0..CITY_COUNT as u8)
                .filter(|&city| CITIES[city as usize].disease == disease)
                .collect::<Vec<_>>();
            assert_eq!(catalog.len(), 12);
            let mut ids = HashSet::new();
            for a in 0..catalog.len() {
                for b in a + 1..catalog.len() {
                    for c in b + 1..catalog.len() {
                        for d in c + 1..catalog.len() {
                            let mut cards = vec![catalog[a], catalog[b], catalog[c], catalog[d]];
                            let id = model
                                .action_id(
                                    &observation,
                                    &Action::Cure {
                                        disease,
                                        cards: cards.clone(),
                                    },
                                )
                                .unwrap();
                            cards.reverse();
                            assert_eq!(
                                id,
                                model
                                    .action_id(&observation, &Action::Cure { disease, cards })
                                    .unwrap()
                            );
                            assert!(ids.insert(id));
                            for e in d + 1..catalog.len() {
                                let cards = vec![
                                    catalog[a], catalog[b], catalog[c], catalog[d], catalog[e],
                                ];
                                let id = model
                                    .action_id(&observation, &Action::Cure { disease, cards })
                                    .unwrap();
                                assert!(ids.insert(id));
                            }
                        }
                    }
                }
            }
            assert_eq!(ids.len(), CURE_OPTIONS);
        }
    }

    #[test]
    fn entire_fixed_policy_domain_round_trips() {
        let model = PandemicForwardModel;
        for n in 2..=4 {
            let state = model.init_state(&Parameters::default(), n).unwrap();
            let Decision::Player(actor) = model.next_player(&state) else {
                panic!("expected actor")
            };
            let observation = model.observe(&state, actor).unwrap();
            for id in 0..offsets(n).size {
                let action = model.action_from_id(&observation, id).unwrap();
                assert_eq!(
                    model.action_id(&observation, &action).unwrap(),
                    id,
                    "{n} seats, ID {id}"
                );
            }
        }
    }
}
