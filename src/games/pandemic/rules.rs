use super::*;
use crate::core::cards;
use std::collections::HashSet;

pub(super) fn initialize(parameters: &Parameters, players: usize) -> Result<State, Error> {
    if !(2..=4).contains(&players) {
        return Err(Error::UnsupportedPlayers(players));
    }
    if let Some(roles) = &parameters.fixed_roles
        && (roles.len() != players
            || roles
                .iter()
                .any(|role| roles.iter().filter(|other| *other == role).count() != 1))
    {
        return Err(Error::InvalidRoles);
    }
    let mut random = ChanceRng::new(parameters.seed);
    let mut role_pool = Role::ALL.to_vec();
    cards::shuffle(&mut role_pool, &mut random);
    let roles = parameters
        .fixed_roles
        .clone()
        .unwrap_or_else(|| role_pool[..players].to_vec());
    let mut player_cards = (0..CITY_COUNT as u8).map(Card::City).collect::<Vec<_>>();
    player_cards.extend(Event::ALL.map(Card::Event));
    cards::shuffle(&mut player_cards, &mut random);
    let hand_size = match players {
        2 => 4,
        3 => 3,
        _ => 2,
    };
    let mut hands = vec![Vec::with_capacity(7); players];
    for hand in &mut hands {
        for _ in 0..hand_size {
            hand.push(
                player_cards
                    .pop()
                    .ok_or(Error::Internal("short player deck"))?,
            );
        }
    }
    let first = hands
        .iter()
        .enumerate()
        .flat_map(|(seat, hand)| {
            hand.iter().filter_map(move |card| match card {
                Card::City(city) => Some((CITIES[*city as usize].population, usize::MAX - seat)),
                _ => None,
            })
        })
        .max()
        .map(|(_, reverse_seat)| usize::MAX - reverse_seat)
        .unwrap_or(0);
    // Deal from four approximately equal piles. The top piles get any extra cards.
    let base = player_cards.len() / EPIDEMIC_COUNT;
    let extra = player_cards.len() % EPIDEMIC_COUNT;
    let mut player_deck = VecDeque::new();
    for pile in 0..EPIDEMIC_COUNT {
        let size = base + usize::from(pile < extra);
        let mut segment = player_cards.drain(..size).collect::<Vec<_>>();
        segment.push(Card::Epidemic);
        cards::shuffle(&mut segment, &mut random);
        player_deck.extend(segment);
    }
    let mut infections = (0..CITY_COUNT as u8).collect::<Vec<_>>();
    cards::shuffle(&mut infections, &mut random);
    let infection_deck = VecDeque::from(infections);
    let mut stations = [false; CITY_COUNT];
    stations[city("Atlanta")] = true;
    let public = PublicState {
        hands_visibility: parameters.hands,
        roles,
        locations: vec![city("Atlanta") as u8; players],
        cubes: [[0; 4]; CITY_COUNT],
        cube_supply: [24; 4],
        stations,
        cured: [false; 4],
        eradicated: [false; 4],
        outbreaks: 0,
        infection_rate_index: 0,
        player_deck_count: player_deck.len(),
        infection_deck_count: infection_deck.len(),
        hand_counts: vec![hand_size; players],
        player_discard: Vec::new(),
        infection_discard: Vec::new(),
        last_infections: Vec::new(),
        removed_infections: Vec::new(),
        active_player: PlayerId::new(first),
        actions_used: 0,
        turn_number: 0,
        outcome: TeamOutcome::Ongoing,
    };
    let mut state = State {
        public,
        hands,
        player_deck,
        infection_deck,
        contingency: vec![None; players],
        removed_events: Vec::new(),
        forecast_known: vec![Vec::new(); players],
        phase: Phase::Main,
        quiet_night_turn: None,
        operations_flight_used: false,
        random,
    };
    for cubes in (1..=3).rev() {
        for _ in 0..3 {
            let infected = state
                .infection_deck
                .pop_front()
                .ok_or(Error::Internal("short infection deck"))?;
            let color = CITIES[infected as usize].disease.index();
            state.public.cubes[infected as usize][color] = cubes;
            state.public.cube_supply[color] -= cubes;
            state.public.infection_discard.push(infected);
        }
    }
    state.public.infection_deck_count = state.infection_deck.len();
    open_window(&mut state, Phase::Main);
    Ok(state)
}

fn city(name: &str) -> usize {
    CITIES
        .iter()
        .position(|entry| entry.name == name)
        .expect("catalog city")
}

pub(super) fn decision(state: &State) -> Decision {
    if state.public.outcome != TeamOutcome::Ongoing {
        return Decision::Finished;
    }
    match &state.phase {
        Phase::Main => Decision::Player(state.public.active_player),
        Phase::Window { next_seat, .. } => Decision::Player(PlayerId::new(*next_seat)),
        Phase::Consent { target, .. } => Decision::Player(*target),
        Phase::Forecast { owner, .. } => Decision::Player(*owner),
        Phase::Discard { owner, .. } => Decision::Player(*owner),
        Phase::Draw { .. } | Phase::Intensify { .. } | Phase::Infect { .. } | Phase::Finished => {
            Decision::Finished
        }
    }
}

pub(super) fn observe(state: &State, observer: PlayerId) -> Result<Observation, Error> {
    if observer.index() >= state.hands.len() {
        return Err(Error::InvalidPlayer(observer));
    }
    let visible_hands = state
        .hands
        .iter()
        .enumerate()
        .map(|(seat, hand)| {
            (seat == observer.index() || state.public.hands_visibility == HandVisibility::Open)
                .then(|| hand.clone())
        })
        .collect();
    let phase = match &state.phase {
        Phase::Main => ObservedPhase::Main,
        Phase::Window { next_seat, .. } => ObservedPhase::Window {
            seat: PlayerId::new(*next_seat),
        },
        Phase::Consent {
            target, request, ..
        } => ObservedPhase::Consent {
            target: *target,
            request: request.clone(),
        },
        Phase::Forecast {
            owner,
            remaining,
            arranged,
            ..
        } => ObservedPhase::Forecast {
            owner: *owner,
            remaining: if *owner == observer {
                remaining.clone()
            } else {
                Vec::new()
            },
            arranged: if *owner == observer {
                arranged.clone()
            } else {
                Vec::new()
            },
        },
        Phase::Discard { owner, resume } => ObservedPhase::Discard {
            owner: *owner,
            resume_infection: match resume.as_ref() {
                Phase::Infect { remaining } => Some(*remaining),
                _ => None,
            },
        },
        Phase::Draw { .. } | Phase::Intensify { .. } | Phase::Infect { .. } | Phase::Finished => {
            ObservedPhase::Finished
        }
    };
    Ok(Observation {
        observer,
        public: state.public.clone(),
        visible_hands,
        contingency: state.contingency.clone(),
        removed_events: state.removed_events.clone(),
        known_infection_top: state.forecast_known[observer.index()].clone(),
        operations_flight_used: state.operations_flight_used,
        quiet_night_turn: state.quiet_night_turn,
        phase,
    })
}

pub(super) fn actions(obs: &Observation) -> Vec<Action> {
    if obs.public.outcome != TeamOutcome::Ongoing {
        return Vec::new();
    }
    match &obs.phase {
        ObservedPhase::Main if obs.observer == obs.public.active_player => main_actions(obs),
        ObservedPhase::Window { seat } if *seat == obs.observer => vec![Action::Pass],
        ObservedPhase::Consent { target, request } if *target == obs.observer => {
            consent_actions(obs, request)
        }
        ObservedPhase::Forecast {
            owner, remaining, ..
        } if *owner == obs.observer => (0..remaining.len())
            .map(|index| Action::ForecastChoose { index: index as u8 })
            .collect(),
        ObservedPhase::Discard { owner, .. } if *owner == obs.observer => {
            let mut result = Vec::new();
            if let Some(hand) = &obs.visible_hands[owner.index()] {
                result.extend(hand.iter().map(|card| Action::Discard { card: *card }));
            }
            result
        }
        _ => Vec::new(),
    }
}

fn main_actions(obs: &Observation) -> Vec<Action> {
    let mut result = Vec::new();
    let actor = obs.observer;
    let p = &obs.public;
    let here = p.locations[actor.index()];
    let hand = obs.visible_hands[actor.index()].as_ref().expect("own hand");
    let role = p.roles[actor.index()];
    if p.actions_used >= 4 {
        return vec![Action::EndActions];
    }
    result.push(Action::EndActions);
    for &neighbor in CITY_GRAPH.neighbors(here as usize) {
        result.push(Action::Move {
            pawn: actor,
            kind: MoveKind::Drive,
            city: neighbor,
            card: None,
        });
    }
    for card in hand {
        if let Card::City(card_city) = *card {
            if card_city != here {
                result.push(Action::Move {
                    pawn: actor,
                    kind: MoveKind::DirectFlight,
                    city: card_city,
                    card: Some(card_city),
                });
            }
            if card_city == here {
                for dest in 0..CITY_COUNT as u8 {
                    if dest != here {
                        result.push(Action::Move {
                            pawn: actor,
                            kind: MoveKind::CharterFlight,
                            city: dest,
                            card: Some(card_city),
                        });
                    }
                }
            }
        }
    }
    if p.stations[here as usize] {
        for dest in 0..CITY_COUNT as u8 {
            if dest != here && p.stations[dest as usize] {
                result.push(Action::Move {
                    pawn: actor,
                    kind: MoveKind::ShuttleFlight,
                    city: dest,
                    card: None,
                });
            }
        }
    }
    if role == Role::OperationsExpert && p.stations[here as usize] && !obs.operations_flight_used {
        for card in hand {
            if let Card::City(card_city) = *card {
                for dest in 0..CITY_COUNT as u8 {
                    if dest != here {
                        result.push(Action::Move {
                            pawn: actor,
                            kind: MoveKind::OperationsFlight,
                            city: dest,
                            card: Some(card_city),
                        });
                    }
                }
            }
        }
    }
    if role == Role::Dispatcher {
        for pawn in 0..p.locations.len() {
            let pawn = PlayerId::new(pawn);
            for &location in &p.locations {
                if location != p.locations[pawn.index()] {
                    result.push(Action::Move {
                        pawn,
                        kind: MoveKind::DispatcherGather,
                        city: location,
                        card: None,
                    });
                }
            }
            if pawn != actor {
                let origin = p.locations[pawn.index()];
                for &dest in CITY_GRAPH.neighbors(origin as usize) {
                    result.push(Action::Move {
                        pawn,
                        kind: MoveKind::Drive,
                        city: dest,
                        card: None,
                    });
                }
                for card in hand {
                    if let Card::City(card_city) = *card {
                        if card_city != origin {
                            result.push(Action::Move {
                                pawn,
                                kind: MoveKind::DirectFlight,
                                city: card_city,
                                card: Some(card_city),
                            });
                        }
                        if card_city == origin {
                            for dest in 0..CITY_COUNT as u8 {
                                if dest != origin {
                                    result.push(Action::Move {
                                        pawn,
                                        kind: MoveKind::CharterFlight,
                                        city: dest,
                                        card: Some(card_city),
                                    });
                                }
                            }
                        }
                    }
                }
                if p.stations[origin as usize] {
                    for dest in 0..CITY_COUNT as u8 {
                        if dest != origin && p.stations[dest as usize] {
                            result.push(Action::Move {
                                pawn,
                                kind: MoveKind::ShuttleFlight,
                                city: dest,
                                card: None,
                            });
                        }
                    }
                }
            }
        }
    }
    if !p.stations[here as usize]
        && (role == Role::OperationsExpert || hand.contains(&Card::City(here)))
    {
        let replacements = if p.stations.iter().filter(|&&station| station).count() == 6 {
            p.stations
                .iter()
                .enumerate()
                .filter_map(|(index, &station)| station.then_some(Some(index as u8)))
                .collect::<Vec<_>>()
        } else {
            vec![None]
        };
        for replace in replacements {
            result.push(Action::BuildStation {
                city: here,
                replace,
            });
        }
    }
    for disease in Disease::ALL {
        if p.cubes[here as usize][disease.index()] > 0 {
            result.push(Action::Treat { disease });
        }
    }
    for other in 0..p.locations.len() {
        if other == actor.index() || p.locations[other] != here {
            continue;
        }
        let other = PlayerId::new(other);
        for card in hand {
            if let Card::City(card_city) = *card
                && (card_city == here || role == Role::Researcher)
            {
                result.push(Action::Share {
                    from: actor,
                    to: other,
                    card: Some(card_city),
                });
            }
        }
        if p.roles[other.index()] == Role::Researcher {
            if let Some(cards) = &obs.visible_hands[other.index()] {
                for card in cards {
                    if let Card::City(city) = card {
                        result.push(Action::Share {
                            from: other,
                            to: actor,
                            card: Some(*city),
                        });
                    }
                }
            } else {
                result.push(Action::Share {
                    from: other,
                    to: actor,
                    card: None,
                });
            }
        } else if obs.visible_hands[other.index()]
            .as_ref()
            .is_some_and(|cards| cards.contains(&Card::City(here)))
        {
            result.push(Action::Share {
                from: other,
                to: actor,
                card: Some(here),
            });
        } else if obs.visible_hands[other.index()].is_none() {
            result.push(Action::Share {
                from: other,
                to: actor,
                card: None,
            });
        }
    }
    if p.stations[here as usize] {
        for disease in Disease::ALL {
            if p.cured[disease.index()] {
                continue;
            }
            let need = if role == Role::Scientist { 4 } else { 5 };
            let matching = hand
                .iter()
                .filter_map(|card| match card {
                    Card::City(city) if CITIES[*city as usize].disease == disease => Some(*city),
                    _ => None,
                })
                .collect::<Vec<_>>();
            for cards in combinations(&matching, need) {
                result.push(Action::Cure { disease, cards });
            }
        }
    }
    if role == Role::ContingencyPlanner && obs.contingency[actor.index()].is_none() {
        for card in &p.player_discard {
            if let Card::Event(event) = card {
                result.push(Action::TakeEvent { event: *event });
            }
        }
    }
    result.extend(event_actions(obs));
    let mut seen = HashSet::new();
    result.retain(|action| seen.insert(action.clone()));
    result
}

fn combinations(cards: &[u8], need: usize) -> Vec<Vec<u8>> {
    fn visit(
        cards: &[u8],
        need: usize,
        start: usize,
        chosen: &mut Vec<u8>,
        out: &mut Vec<Vec<u8>>,
    ) {
        if chosen.len() == need {
            out.push(chosen.clone());
            return;
        }
        for index in start..cards.len() {
            chosen.push(cards[index]);
            visit(cards, need, index + 1, chosen, out);
            chosen.pop();
        }
    }
    let mut out = Vec::new();
    visit(cards, need, 0, &mut Vec::new(), &mut out);
    out
}

fn event_actions(obs: &Observation) -> Vec<Action> {
    let actor = obs.observer;
    let mut events = obs.visible_hands[actor.index()]
        .as_ref()
        .expect("own hand")
        .iter()
        .filter_map(|card| {
            if let Card::Event(event) = card {
                Some((*event, EventSource::Hand))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();
    if let Some(event) = obs.contingency[actor.index()] {
        events.push((event, EventSource::Contingency));
    }
    let mut actions = Vec::new();
    for (event, source) in events {
        let targets = match event {
            Event::Airlift => (0..obs.public.locations.len())
                .flat_map(|pawn| {
                    (0..CITY_COUNT as u8).filter_map(move |city| {
                        (city != obs.public.locations[pawn]).then_some(EventTarget::Airlift {
                            pawn: PlayerId::new(pawn),
                            city,
                        })
                    })
                })
                .collect(),
            Event::GovernmentGrant => (0..CITY_COUNT as u8)
                .filter(|&city| !obs.public.stations[city as usize])
                .flat_map(|city| {
                    let replaced = if obs
                        .public
                        .stations
                        .iter()
                        .filter(|&&station| station)
                        .count()
                        == 6
                    {
                        obs.public
                            .stations
                            .iter()
                            .enumerate()
                            .filter_map(|(index, &station)| station.then_some(Some(index as u8)))
                            .collect::<Vec<_>>()
                    } else {
                        vec![None]
                    };
                    replaced
                        .into_iter()
                        .map(move |replace| EventTarget::GovernmentGrant { city, replace })
                })
                .collect(),
            Event::OneQuietNight => vec![EventTarget::QuietNight],
            Event::Forecast => vec![EventTarget::Forecast],
            Event::ResilientPopulation => obs
                .public
                .infection_discard
                .iter()
                .copied()
                .map(|city| EventTarget::ResilientPopulation { city })
                .collect(),
        };
        actions.extend(targets.into_iter().map(|target| Action::PlayEvent {
            event,
            target,
            source,
        }));
    }
    let mut seen = HashSet::new();
    actions.retain(|action| seen.insert(action.clone()));
    actions
}

fn consent_actions(obs: &Observation, request: &Action) -> Vec<Action> {
    let mut actions = vec![Action::Decline];
    match request {
        Action::Share { from, card, .. } => {
            let holder = obs.visible_hands[from.index()].as_ref();
            if let Some(hand) = holder {
                let here = obs.public.locations[from.index()];
                for held in hand {
                    if let Card::City(city) = *held
                        && card.is_none_or(|expected| expected == city)
                        && (city == here || obs.public.roles[from.index()] == Role::Researcher)
                    {
                        actions.push(Action::AcceptShare { card: city });
                    }
                }
            } else if let Some(city) = card {
                // The proposer chose to reveal this card to request the transfer.
                actions.push(Action::AcceptShare { card: *city });
            }
        }
        Action::Move { .. }
        | Action::PlayEvent {
            target: EventTarget::Airlift { .. },
            ..
        } => actions.push(Action::AcceptMove),
        _ => {}
    }
    actions
}

fn open_window(state: &mut State, resume: Phase) {
    state.phase = Phase::Window {
        next_seat: state.public.active_player.index(),
        resume: Box::new(resume),
    };
}

fn finish(state: &mut State, result: TeamOutcome) {
    state.public.outcome = result;
    state.phase = Phase::Finished;
}

fn update_counts(state: &mut State) {
    state.public.hand_counts = state.hands.iter().map(Vec::len).collect();
    state.public.player_deck_count = state.player_deck.len();
    state.public.infection_deck_count = state.infection_deck.len();
}

pub(super) fn apply(state: &mut State, actor: PlayerId, action: &Action) -> Result<(), Error> {
    state.public.last_infections.clear();
    let phase = state.phase.clone();
    match phase {
        Phase::Main => match action {
            Action::PlayEvent { .. } => play_event(state, actor, action, Phase::Main)?,
            Action::Share { from, to, .. } => {
                let target = if *from == actor { *to } else { *from };
                state.phase = Phase::Consent {
                    target,
                    request: Box::new(action.clone()),
                    resume: Box::new(Phase::Main),
                };
            }
            Action::Move { pawn, .. } if *pawn != actor => {
                state.phase = Phase::Consent {
                    target: *pawn,
                    request: Box::new(action.clone()),
                    resume: Box::new(Phase::Main),
                };
            }
            _ => apply_main(state, actor, action)?,
        },
        Phase::Window { next_seat, resume } => {
            if *action == Action::Pass {
                let following_seat = (next_seat + 1) % state.hands.len();
                if following_seat != state.public.active_player.index() {
                    state.phase = Phase::Window {
                        next_seat: following_seat,
                        resume,
                    };
                } else {
                    state.phase = *resume;
                    advance_auto(state)?;
                }
            } else {
                return Err(Error::Internal("invalid conversation action"));
            }
        }
        Phase::Consent {
            request, resume, ..
        } => {
            if *action == Action::Decline {
                state.phase = *resume;
            } else {
                state.phase = *resume;
                match *request {
                    Action::Share { from, to, .. } => {
                        let Action::AcceptShare { card } = *action else {
                            return Err(Error::Internal("invalid share approval"));
                        };
                        transfer_card(state, from, to, card)?;
                        complete_main_action(state)?;
                    }
                    Action::Move { .. } => {
                        apply_main(state, state.public.active_player, &request)?;
                    }
                    Action::PlayEvent { .. } => {
                        let Action::AcceptMove = *action else {
                            return Err(Error::Internal("invalid event approval"));
                        };
                        perform_event(state, &request)?;
                    }
                    _ => return Err(Error::Internal("invalid pending request")),
                }
            }
        }
        Phase::Forecast {
            owner,
            mut remaining,
            mut arranged,
            resume,
        } => {
            let Action::ForecastChoose { index } = *action else {
                return Err(Error::Internal("invalid forecast"));
            };
            if owner != actor {
                return Err(Error::Internal("wrong forecast owner"));
            }
            arranged.push(remaining.remove(index as usize));
            if remaining.is_empty() {
                state.forecast_known[owner.index()] = arranged.clone();
                for city in arranged.into_iter().rev() {
                    state.infection_deck.push_front(city);
                }
                update_counts(state);
                state.phase = *resume;
                advance_auto(state)?;
            } else {
                state.phase = Phase::Forecast {
                    owner,
                    remaining,
                    arranged,
                    resume,
                };
            }
        }
        Phase::Discard { owner, resume } => match action {
            Action::Discard { card } => {
                let hand = &mut state.hands[owner.index()];
                let at = hand
                    .iter()
                    .position(|held| held == card)
                    .ok_or(Error::Internal("missing discard card"))?;
                state.public.player_discard.push(hand.remove(at));
                update_counts(state);
                if state.hands[owner.index()].len() <= 7 {
                    state.phase = *resume;
                    advance_auto(state)?;
                } else {
                    state.phase = Phase::Discard { owner, resume };
                }
            }
            _ => return Err(Error::Internal("invalid discard action")),
        },
        Phase::Draw { .. } | Phase::Intensify { .. } | Phase::Infect { .. } | Phase::Finished => {
            return Err(Error::Internal("no pending decision"));
        }
    }
    Ok(())
}

fn apply_main(state: &mut State, actor: PlayerId, action: &Action) -> Result<(), Error> {
    match action {
        Action::Move {
            pawn,
            kind,
            city,
            card,
        } => {
            let origin = state.public.locations[pawn.index()];
            match kind {
                MoveKind::DirectFlight | MoveKind::CharterFlight | MoveKind::OperationsFlight => {
                    let card = card.ok_or(Error::Internal("missing flight card"))?;
                    discard_city_card(state, actor, card)?;
                    if *kind == MoveKind::OperationsFlight {
                        state.operations_flight_used = true;
                    }
                }
                _ => {}
            }
            if origin == *city {
                return Err(Error::Internal("move to same city"));
            }
            state.public.locations[pawn.index()] = *city;
            medic_cleanup(state, *pawn);
        }
        Action::BuildStation { city, replace } => {
            if state.public.roles[actor.index()] != Role::OperationsExpert {
                discard_city_card(state, actor, *city)?;
            }
            if let Some(old) = replace {
                state.public.stations[*old as usize] = false;
            }
            state.public.stations[*city as usize] = true;
        }
        Action::Treat { disease } => {
            let color = disease.index();
            let city = state.public.locations[actor.index()] as usize;
            let count =
                if state.public.cured[color] || state.public.roles[actor.index()] == Role::Medic {
                    state.public.cubes[city][color]
                } else {
                    1
                };
            state.public.cubes[city][color] -= count;
            state.public.cube_supply[color] += count;
            update_eradication(state, *disease);
        }
        Action::Cure { disease, cards } => {
            for &city in cards {
                discard_city_card(state, actor, city)?;
            }
            state.public.cured[disease.index()] = true;
            for seat in 0..state.hands.len() {
                medic_cleanup(state, PlayerId::new(seat));
            }
            update_eradication(state, *disease);
            if state.public.cured.iter().all(|&cured| cured) {
                finish(state, TeamOutcome::Won);
                return Ok(());
            }
        }
        Action::TakeEvent { event } => {
            let at = state
                .public
                .player_discard
                .iter()
                .position(|card| *card == Card::Event(*event))
                .ok_or(Error::Internal("missing discarded event"))?;
            state.public.player_discard.remove(at);
            state.contingency[actor.index()] = Some(*event);
        }
        Action::EndActions => {
            state.public.actions_used = 4;
            state.phase = Phase::Main;
            return advance_auto(state);
        }
        _ => return Err(Error::Internal("invalid main action")),
    }
    complete_main_action(state)
}

fn complete_main_action(state: &mut State) -> Result<(), Error> {
    state.public.actions_used += 1;
    update_counts(state);
    if let Phase::Discard { owner, .. } = state.phase {
        state.phase = Phase::Discard {
            owner,
            resume: Box::new(Phase::Main),
        };
    } else {
        state.phase = Phase::Main;
        advance_auto(state)?;
    }
    Ok(())
}

fn discard_city_card(state: &mut State, owner: PlayerId, city: u8) -> Result<(), Error> {
    let hand = &mut state.hands[owner.index()];
    let at = hand
        .iter()
        .position(|card| *card == Card::City(city))
        .ok_or(Error::Internal("missing city card"))?;
    state.public.player_discard.push(hand.remove(at));
    Ok(())
}

fn transfer_card(state: &mut State, from: PlayerId, to: PlayerId, city: u8) -> Result<(), Error> {
    let hand = &mut state.hands[from.index()];
    let at = hand
        .iter()
        .position(|card| *card == Card::City(city))
        .ok_or(Error::Internal("missing transfer card"))?;
    let card = hand.remove(at);
    state.hands[to.index()].push(card);
    update_counts(state);
    if state.hands[to.index()].len() > 7 {
        state.phase = Phase::Discard {
            owner: to,
            resume: Box::new(Phase::Main),
        };
    }
    Ok(())
}

fn medic_cleanup(state: &mut State, pawn: PlayerId) {
    if state.public.roles[pawn.index()] != Role::Medic {
        return;
    }
    let city = state.public.locations[pawn.index()] as usize;
    for disease in Disease::ALL {
        let color = disease.index();
        if state.public.cured[color] {
            let count = state.public.cubes[city][color];
            state.public.cubes[city][color] = 0;
            state.public.cube_supply[color] += count;
            update_eradication(state, disease);
        }
    }
}

fn update_eradication(state: &mut State, disease: Disease) {
    let color = disease.index();
    if state.public.cured[color] && state.public.cube_supply[color] == 24 {
        state.public.eradicated[color] = true;
    }
}

fn play_event(
    state: &mut State,
    actor: PlayerId,
    action: &Action,
    resume: Phase,
) -> Result<(), Error> {
    if let Action::PlayEvent {
        target: EventTarget::Airlift { pawn, .. },
        ..
    } = action
        && *pawn != actor
    {
        state.phase = Phase::Consent {
            target: *pawn,
            request: Box::new(action.clone()),
            resume: Box::new(resume),
        };
        return Ok(());
    }
    state.phase = resume;
    perform_event(state, action)
}

fn perform_event(state: &mut State, action: &Action) -> Result<(), Error> {
    let Action::PlayEvent {
        event,
        target,
        source,
    } = *action
    else {
        return Err(Error::Internal("invalid event action"));
    };
    let actor = match &state.phase {
        Phase::Main => state.public.active_player,
        _ => return Err(Error::Internal("event outside main phase")),
    };
    match source {
        EventSource::Hand => {
            let hand = &mut state.hands[actor.index()];
            let at = hand
                .iter()
                .position(|card| *card == Card::Event(event))
                .ok_or(Error::Internal("missing event"))?;
            state.public.player_discard.push(hand.remove(at));
        }
        EventSource::Contingency => {
            if state.contingency[actor.index()] != Some(event) {
                return Err(Error::Internal("missing contingency event"));
            }
            state.contingency[actor.index()] = None;
            state.removed_events.push(event);
        }
    }
    match target {
        EventTarget::Airlift { pawn, city } => {
            state.public.locations[pawn.index()] = city;
            medic_cleanup(state, pawn);
        }
        EventTarget::GovernmentGrant { city, replace } => {
            if let Some(old) = replace {
                state.public.stations[old as usize] = false;
            }
            state.public.stations[city as usize] = true;
        }
        EventTarget::QuietNight => {
            state.quiet_night_turn = Some(state.public.turn_number);
        }
        EventTarget::Forecast => {
            let count = state.infection_deck.len().min(6);
            if count > 0 {
                for known in &mut state.forecast_known {
                    known.clear();
                }
                let remaining = (0..count)
                    .filter_map(|_| state.infection_deck.pop_front())
                    .collect();
                let resume = std::mem::replace(&mut state.phase, Phase::Finished);
                state.phase = Phase::Forecast {
                    owner: actor,
                    remaining,
                    arranged: Vec::new(),
                    resume: Box::new(resume),
                };
            }
        }
        EventTarget::ResilientPopulation { city } => {
            let at = state
                .public
                .infection_discard
                .iter()
                .position(|&entry| entry == city)
                .ok_or(Error::Internal("missing infection discard"))?;
            state
                .public
                .removed_infections
                .push(state.public.infection_discard.remove(at));
        }
    }
    update_counts(state);
    advance_auto(state)?;
    Ok(())
}

fn advance_auto(state: &mut State) -> Result<(), Error> {
    loop {
        if state.public.outcome != TeamOutcome::Ongoing {
            return Ok(());
        }
        let phase = state.phase.clone();
        match phase {
            Phase::Discard { owner, resume } if state.hands[owner.index()].len() <= 7 => {
                state.phase = *resume;
            }
            Phase::Main if state.public.actions_used >= 4 => {
                if state.player_deck.len() < 2 {
                    finish(state, TeamOutcome::Lost(LossReason::PlayerDeck));
                    return Ok(());
                }
                let mut pending = VecDeque::new();
                pending.push_back(
                    state
                        .player_deck
                        .pop_front()
                        .ok_or(Error::Internal("short player draw"))?,
                );
                pending.push_back(
                    state
                        .player_deck
                        .pop_front()
                        .ok_or(Error::Internal("short player draw"))?,
                );
                state.phase = Phase::Draw { pending };
                update_counts(state);
            }
            Phase::Draw { mut pending } => {
                if let Some(card) = pending.pop_front() {
                    if card == Card::Epidemic {
                        begin_epidemic(state)?;
                        if state.public.outcome == TeamOutcome::Ongoing {
                            state.phase = Phase::Intensify { pending };
                        }
                        continue;
                    }
                    resolve_player_card(state, card)?;
                    if state.public.outcome == TeamOutcome::Ongoing {
                        state.phase = Phase::Draw { pending };
                    }
                    continue;
                }
                if let Some(owner) = state.hands.iter().position(|hand| hand.len() > 7) {
                    state.phase = Phase::Discard {
                        owner: PlayerId::new(owner),
                        resume: Box::new(Phase::Infect {
                            remaining: INFECTION_RATE[state.public.infection_rate_index as usize],
                        }),
                    };
                    return Ok(());
                }
                state.phase = Phase::Infect {
                    remaining: INFECTION_RATE[state.public.infection_rate_index as usize],
                };
            }
            Phase::Intensify { pending } => {
                for known in &mut state.forecast_known {
                    known.clear();
                }
                cards::shuffle(&mut state.public.infection_discard, &mut state.random);
                for card in state.public.infection_discard.drain(..).rev() {
                    state.infection_deck.push_front(card);
                }
                update_counts(state);
                state.phase = Phase::Draw { pending };
            }
            Phase::Infect { remaining } => {
                if remaining == 0 || state.quiet_night_turn == Some(state.public.turn_number) {
                    if state.quiet_night_turn == Some(state.public.turn_number) {
                        state.quiet_night_turn = None;
                    }
                    state.public.turn_number += 1;
                    state.public.active_player =
                        PlayerId::new((state.public.active_player.index() + 1) % state.hands.len());
                    state.public.actions_used = 0;
                    state.operations_flight_used = false;
                    open_window(state, Phase::Main);
                    return Ok(());
                }
                let city = state
                    .infection_deck
                    .pop_front()
                    .ok_or(Error::Internal("infection deck exhausted"))?;
                for known in &mut state.forecast_known {
                    if known.first() == Some(&city) {
                        known.remove(0);
                    } else {
                        known.clear();
                    }
                }
                record_infection(state, city, 1, false)?;
                state.public.infection_discard.push(city);
                update_counts(state);
                if state.public.outcome == TeamOutcome::Ongoing {
                    state.phase = Phase::Infect {
                        remaining: remaining - 1,
                    };
                }
                continue;
            }
            _ => return Ok(()),
        }
    }
}

fn resolve_player_card(state: &mut State, card: Card) -> Result<(), Error> {
    match card {
        Card::City(_) | Card::Event(_) => {
            state.hands[state.public.active_player.index()].push(card);
            update_counts(state);
        }
        Card::Epidemic => return Err(Error::Internal("epidemic needs staged resolution")),
    }
    Ok(())
}

fn begin_epidemic(state: &mut State) -> Result<(), Error> {
    state.public.infection_rate_index = (state.public.infection_rate_index + 1).min(6);
    let city = state
        .infection_deck
        .pop_back()
        .ok_or(Error::Internal("infection deck exhausted during epidemic"))?;
    record_infection(state, city, 3, true)?;
    state.public.infection_discard.push(city);
    update_counts(state);
    Ok(())
}

fn record_infection(state: &mut State, city: u8, count: u8, epidemic: bool) -> Result<(), Error> {
    let before = state.public.cubes;
    let outbreaks = state.public.outbreaks;
    let source_before = before[city as usize][CITIES[city as usize].disease.index()];
    infect_city(state, city, count)?;
    let mut cubes_added = Vec::new();
    for (index, previous) in before.iter().enumerate() {
        for disease in Disease::ALL {
            let added = state.public.cubes[index][disease.index()]
                .saturating_sub(previous[disease.index()]);
            if added > 0 {
                cubes_added.push(CubePlacement {
                    city: index as u8,
                    disease,
                    count: added,
                });
            }
        }
    }
    state.public.last_infections.push(InfectionReport {
        city,
        epidemic,
        source_before,
        cubes_added,
        outbreaks: state.public.outbreaks - outbreaks,
        outbreak_total: state.public.outbreaks,
    });
    Ok(())
}

fn protected(state: &State, city: u8, disease: Disease) -> bool {
    if state.public.eradicated[disease.index()] {
        return true;
    }
    for (seat, role) in state.public.roles.iter().enumerate() {
        let location = state.public.locations[seat];
        if *role == Role::QuarantineSpecialist
            && (location == city || CITY_GRAPH.has_edge(location as usize, &city))
        {
            return true;
        }
        if *role == Role::Medic && location == city && state.public.cured[disease.index()] {
            return true;
        }
    }
    false
}

fn infect_city(state: &mut State, city: u8, count: u8) -> Result<(), Error> {
    let disease = CITIES[city as usize].disease;
    if protected(state, city, disease) {
        return Ok(());
    }
    let color = disease.index();
    let available = 3 - state.public.cubes[city as usize][color];
    let needed = available.min(count);
    if state.public.cube_supply[color] < needed {
        finish(state, TeamOutcome::Lost(LossReason::Cubes));
        return Ok(());
    }
    state.public.cubes[city as usize][color] += needed;
    state.public.cube_supply[color] -= needed;
    if count <= available {
        return Ok(());
    }
    let mut queue = VecDeque::from([city]);
    let mut erupted = [false; CITY_COUNT];
    erupted[city as usize] = true;
    while let Some(source) = queue.pop_front() {
        state.public.outbreaks += 1;
        if state.public.outbreaks >= 8 {
            finish(state, TeamOutcome::Lost(LossReason::Outbreaks));
            return Ok(());
        }
        for &neighbor in CITY_GRAPH.neighbors(source as usize) {
            if erupted[neighbor as usize] || protected(state, neighbor, disease) {
                continue;
            }
            if state.public.cubes[neighbor as usize][color] == 3 {
                erupted[neighbor as usize] = true;
                queue.push_back(neighbor);
            } else if state.public.cube_supply[color] == 0 {
                finish(state, TeamOutcome::Lost(LossReason::Cubes));
                return Ok(());
            } else {
                state.public.cubes[neighbor as usize][color] += 1;
                state.public.cube_supply[color] -= 1;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn city_graph_matches_catalog_and_has_two_way_links() {
        assert_eq!(CITY_GRAPH.node_count(), CITIES.len());
        for city in 0..CITY_COUNT {
            let neighbors = CITY_GRAPH.neighbors(city);
            for (position, &neighbor) in neighbors.iter().enumerate() {
                assert!((neighbor as usize) < CITY_COUNT);
                assert_ne!(neighbor as usize, city);
                assert!(!neighbors[..position].contains(&neighbor));
                assert!(CITY_GRAPH.has_edge(neighbor as usize, &(city as u8)));
            }
        }
    }

    fn setup(players: usize, hands: HandVisibility) -> State {
        initialize(
            &Parameters {
                seed: 41,
                hands,
                fixed_roles: None,
            },
            players,
        )
        .unwrap()
    }

    fn reach_main(model: &PandemicForwardModel, state: &mut State) {
        while matches!(state.phase, Phase::Window { .. }) {
            let Decision::Player(actor) = model.next_player(state) else {
                panic!("window must have actor")
            };
            model.next(state, actor, &Action::Pass).unwrap();
        }
        assert!(matches!(state.phase, Phase::Main));
    }

    #[test]
    fn conversation_starts_with_turn_owner_and_visits_each_seat_once() {
        let model = PandemicForwardModel;
        for seats in 2..=4 {
            for first in 0..seats {
                let mut state = setup(seats, HandVisibility::Open);
                state.public.active_player = PlayerId::new(first);
                open_window(&mut state, Phase::Main);
                for offset in 0..seats {
                    let expected = PlayerId::new((first + offset) % seats);
                    assert_eq!(model.next_player(&state), Decision::Player(expected));
                    model.next(&mut state, expected, &Action::Pass).unwrap();
                }
                assert!(matches!(state.phase, Phase::Main));
                assert_eq!(
                    model.next_player(&state),
                    Decision::Player(PlayerId::new(first))
                );
            }
        }
    }

    #[test]
    fn four_main_actions_do_not_insert_event_windows() {
        let model = PandemicForwardModel;
        let mut state = setup(2, HandVisibility::Open);
        assert!(
            matches!(state.phase, Phase::Window { ref resume, .. } if matches!(**resume, Phase::Main))
        );
        reach_main(&model, &mut state);
        let actor = state.public.active_player;
        for used in 1..=4 {
            let drive = model
                .available_actions(&state, actor)
                .unwrap()
                .into_iter()
                .find(|action| {
                    matches!(
                        action,
                        Action::Move {
                            kind: MoveKind::Drive,
                            ..
                        }
                    )
                })
                .expect("a neighboring city must be reachable");
            model.next(&mut state, actor, &drive).unwrap();
            if used < 4 {
                assert_eq!(state.public.actions_used, used);
                assert!(matches!(state.phase, Phase::Main));
                assert_eq!(model.next_player(&state), Decision::Player(actor));
            }
        }
        assert!(
            matches!(state.phase, Phase::Window { ref resume, .. } if matches!(**resume, Phase::Main))
        );
        assert_eq!(state.public.turn_number, 1);
        assert_eq!(state.public.actions_used, 0);
        assert_eq!(state.public.last_infections.len(), 2);
        assert_eq!(
            model.next_player(&state),
            Decision::Player(state.public.active_player)
        );
    }

    #[test]
    fn setup_conserves_cards_cubes_and_uses_four_epidemics() {
        for players in 2..=4 {
            let state = setup(players, HandVisibility::Open);
            let cards = state
                .hands
                .iter()
                .flatten()
                .chain(state.player_deck.iter())
                .copied()
                .collect::<Vec<_>>();
            assert_eq!(cards.len(), 57);
            assert_eq!(
                cards.iter().filter(|card| **card == Card::Epidemic).count(),
                4
            );
            assert_eq!(
                cards
                    .iter()
                    .filter(|card| matches!(card, Card::City(_)))
                    .count(),
                48
            );
            assert_eq!(
                cards
                    .iter()
                    .filter(|card| matches!(card, Card::Event(_)))
                    .count(),
                5
            );
            assert_eq!(state.public.infection_discard.len(), 9);
            assert_eq!(state.infection_deck.len(), 39);
            assert_eq!(
                state
                    .public
                    .cube_supply
                    .iter()
                    .map(|&x| x as usize)
                    .sum::<usize>(),
                96 - 18
            );
            assert_eq!(state.public.stations.iter().filter(|&&x| x).count(), 1);
        }
    }

    #[test]
    fn closed_hands_and_decks_do_not_change_offered_actions() {
        let model = PandemicForwardModel;
        let mut left = setup(2, HandVisibility::Closed);
        reach_main(&model, &mut left);
        let actor = left.public.active_player;
        let other = 1 - actor.index();
        let mut right = left.clone();
        right.hands[other] = vec![Card::City(2), Card::City(3), Card::Event(Event::Forecast)];
        right.player_deck.rotate_left(1);
        right.infection_deck.rotate_left(1);
        right.public.hand_counts[other] = right.hands[other].len();
        left.hands[other] = vec![Card::City(4), Card::City(5), Card::Event(Event::Airlift)];
        left.public.hand_counts[other] = left.hands[other].len();
        let before = left.chance_snapshot();
        let a = model.observe(&left, actor).unwrap();
        let b = model.observe(&right, actor).unwrap();
        assert_eq!(a, b);
        assert_eq!(
            model.offered_actions(&a),
            model.available_actions(&left, actor).unwrap()
        );
        assert_eq!(model.offered_actions(&a), model.offered_actions(&b));
        assert_eq!(left.chance_snapshot(), before);
        let open = setup(2, HandVisibility::Open);
        assert!(
            model
                .observe(&open, PlayerId::new(0))
                .unwrap()
                .visible_hands
                .iter()
                .all(Option::is_some)
        );
    }

    #[test]
    fn outbreak_reaches_empty_neighbors_once() {
        let mut state = setup(2, HandVisibility::Open);
        let paris = city("Paris");
        let color = Disease::Blue.index();
        state.public.cubes = [[0; 4]; CITY_COUNT];
        state.public.cube_supply = [24; 4];
        state.public.cubes[paris][color] = 3;
        state.public.cube_supply[color] = 21;
        record_infection(&mut state, paris as u8, 1, false).unwrap();
        assert_eq!(state.public.outbreaks, 1);
        let report = &state.public.last_infections[0];
        assert_eq!(report.city, paris as u8);
        assert_eq!(report.source_before, 3);
        assert_eq!(report.outbreaks, 1);
        assert_eq!(report.outbreak_total, 1);
        assert_eq!(report.cubes_added.len(), CITY_GRAPH.neighbors(paris).len());
        for &neighbor in CITY_GRAPH.neighbors(paris) {
            assert_eq!(state.public.cubes[neighbor as usize][color], 1);
        }
        assert_eq!(
            state.public.cube_supply[color],
            21 - CITY_GRAPH.neighbors(paris).len() as u8
        );
    }

    #[test]
    fn chain_outbreak_does_not_revisit_its_origin() {
        let mut state = setup(2, HandVisibility::Open);
        let paris = city("Paris");
        let algiers = city("Algiers");
        state.public.cubes = [[0; 4]; CITY_COUNT];
        state.public.cube_supply = [24; 4];
        state.public.cubes[paris][Disease::Blue.index()] = 3;
        state.public.cubes[algiers][Disease::Blue.index()] = 3;
        state.public.cube_supply[Disease::Blue.index()] = 18;
        infect_city(&mut state, paris as u8, 1).unwrap();
        assert_eq!(state.public.outbreaks, 2);
        assert_eq!(state.public.cubes[paris][Disease::Blue.index()], 3);
        assert_eq!(state.public.cubes[algiers][Disease::Blue.index()], 3);
    }

    #[test]
    fn exactly_two_player_cards_are_a_successful_draw() {
        let model = PandemicForwardModel;
        let mut state = setup(2, HandVisibility::Open);
        state.player_deck = VecDeque::from([Card::City(1), Card::City(2)]);
        state.public.player_deck_count = 2;
        state.phase = Phase::Main;
        let actor = state.public.active_player;
        model.next(&mut state, actor, &Action::EndActions).unwrap();
        for _ in 0..32 {
            if state.public.turn_number > 0 {
                break;
            }
            let Decision::Player(seat) = model.next_player(&state) else {
                panic!("expected decision")
            };
            model.next(&mut state, seat, &Action::Pass).unwrap();
        }
        assert_eq!(state.public.player_deck_count, 0);
        assert_eq!(state.public.turn_number, 1);
        assert_eq!(state.public.outcome, TeamOutcome::Ongoing);
        reach_main(&model, &mut state);
        let actor = state.public.active_player;
        model.next(&mut state, actor, &Action::EndActions).unwrap();
        for _ in 0..8 {
            if state.public.outcome != TeamOutcome::Ongoing {
                break;
            }
            let Decision::Player(seat) = model.next_player(&state) else {
                panic!("expected window")
            };
            model.next(&mut state, seat, &Action::Pass).unwrap();
        }
        assert_eq!(
            state.public.outcome,
            TeamOutcome::Lost(LossReason::PlayerDeck)
        );
    }

    #[test]
    fn closed_hand_share_requires_recipient_consent_without_exposing_other_hand() {
        let model = PandemicForwardModel;
        let mut state = setup(2, HandVisibility::Closed);
        reach_main(&model, &mut state);
        let actor = state.public.active_player;
        let other = PlayerId::new(1 - actor.index());
        let atlanta = city("Atlanta") as u8;
        state.hands[actor.index()].push(Card::City(atlanta));
        update_counts(&mut state);
        let share = Action::Share {
            from: actor,
            to: other,
            card: Some(atlanta),
        };
        assert!(
            model
                .available_actions(&state, actor)
                .unwrap()
                .contains(&share)
        );
        model.next(&mut state, actor, &share).unwrap();
        assert_eq!(model.next_player(&state), Decision::Player(other));
        assert!(
            model
                .available_actions(&state, other)
                .unwrap()
                .contains(&Action::AcceptShare { card: atlanta })
        );
        model
            .next(&mut state, other, &Action::AcceptShare { card: atlanta })
            .unwrap();
        assert!(state.hands[other.index()].contains(&Card::City(atlanta)));
        assert_eq!(state.public.actions_used, 1);
    }

    #[test]
    fn fixed_seed_complete_games_finish_in_both_visibility_modes() {
        let model = PandemicForwardModel;
        for players in 2..=4 {
            for hands in [HandVisibility::Open, HandVisibility::Closed] {
                let mut state = setup(players, hands);
                for _ in 0..5000 {
                    let Decision::Player(actor) = model.next_player(&state) else {
                        break;
                    };
                    let offered = model.available_actions(&state, actor).unwrap();
                    let action = match state.phase {
                        Phase::Main => Action::EndActions,
                        Phase::Window { .. } => Action::Pass,
                        Phase::Consent { .. } => Action::Decline,
                        Phase::Discard { .. } => offered
                            .into_iter()
                            .find(|action| matches!(action, Action::Discard { .. }))
                            .unwrap(),
                        Phase::Forecast { .. } => Action::ForecastChoose { index: 0 },
                        _ => panic!("no automatic phase should be visible"),
                    };
                    model.next(&mut state, actor, &action).unwrap();
                }
                assert_ne!(state.public.outcome, TeamOutcome::Ongoing);
            }
        }
    }

    #[test]
    fn quarantine_specialist_and_medic_prevent_rulebook_infections() {
        let mut state = initialize(
            &Parameters {
                seed: 7,
                hands: HandVisibility::Closed,
                fixed_roles: Some(vec![Role::QuarantineSpecialist, Role::Medic]),
            },
            2,
        )
        .unwrap();
        state.public.cubes = [[0; 4]; CITY_COUNT];
        state.public.cube_supply = [24; 4];
        let chicago = city("Chicago") as u8;
        infect_city(&mut state, chicago, 1).unwrap();
        assert_eq!(
            state.public.cubes[chicago as usize][Disease::Blue.index()],
            0
        );
        let paris = city("Paris") as u8;
        state.public.locations[1] = paris;
        state.public.cured[Disease::Blue.index()] = true;
        infect_city(&mut state, paris, 1).unwrap();
        assert_eq!(state.public.cubes[paris as usize][Disease::Blue.index()], 0);
        state.public.cubes[paris as usize][Disease::Blue.index()] = 2;
        state.public.cube_supply[Disease::Blue.index()] = 22;
        medic_cleanup(&mut state, PlayerId::new(1));
        assert_eq!(state.public.cube_supply[Disease::Blue.index()], 24);
        assert!(state.public.eradicated[Disease::Blue.index()]);
    }

    #[test]
    fn epidemic_resolves_without_intermediate_pass_windows() {
        let model = PandemicForwardModel;
        let mut state = setup(2, HandVisibility::Closed);
        state.phase = Phase::Main;
        state.player_deck = VecDeque::from([Card::Epidemic, Card::City(1)]);
        state.public.player_deck_count = 2;
        let bottom_city = *state.infection_deck.back().unwrap();
        let actor = state.public.active_player;
        model.next(&mut state, actor, &Action::EndActions).unwrap();
        assert!(
            matches!(state.phase, Phase::Window { ref resume, .. } if matches!(**resume, Phase::Main))
        );
        assert_eq!(state.public.infection_rate_index, 1);
        assert!(state.public.last_infections.len() >= 3);
        assert_eq!(state.public.last_infections[0].city, bottom_city);
        assert!(state.public.last_infections[0].epidemic);
        assert!(
            state.public.last_infections[1..]
                .iter()
                .all(|report| !report.epidemic)
        );
        assert_eq!(state.public.turn_number, 1);
    }

    #[test]
    fn forced_discard_has_no_pass_window_and_forecast_order_stays_private() {
        let model = PandemicForwardModel;
        let mut state = setup(2, HandVisibility::Closed);
        state.hands[0].push(Card::Event(Event::Forecast));
        update_counts(&mut state);
        reach_main(&model, &mut state);
        let forecast = Action::PlayEvent {
            event: Event::Forecast,
            target: EventTarget::Forecast,
            source: EventSource::Hand,
        };
        assert!(
            model
                .available_actions(&state, PlayerId::new(0))
                .unwrap()
                .contains(&forecast)
        );
        model.next(&mut state, PlayerId::new(0), &forecast).unwrap();
        let private = model.observe(&state, PlayerId::new(0)).unwrap();
        let other = model.observe(&state, PlayerId::new(1)).unwrap();
        assert!(
            matches!(private.phase, ObservedPhase::Forecast { ref remaining, .. } if !remaining.is_empty())
        );
        assert!(
            matches!(other.phase, ObservedPhase::Forecast { ref remaining, .. } if remaining.is_empty())
        );
        while matches!(state.phase, Phase::Forecast { .. }) {
            model
                .next(
                    &mut state,
                    PlayerId::new(0),
                    &Action::ForecastChoose { index: 0 },
                )
                .unwrap();
        }
        assert!(matches!(state.phase, Phase::Main));
        state.hands[0] = vec![Card::City(0); 8];
        update_counts(&mut state);
        state.phase = Phase::Draw {
            pending: VecDeque::new(),
        };
        advance_auto(&mut state).unwrap();
        assert!(matches!(state.phase, Phase::Discard { owner, .. } if owner == PlayerId::new(0)));
        assert_eq!(
            model.next_player(&state),
            Decision::Player(PlayerId::new(0))
        );
        assert!(
            model
                .available_actions(&state, PlayerId::new(0))
                .unwrap()
                .iter()
                .all(|action| matches!(action, Action::Discard { .. }))
        );
    }

    #[test]
    fn invalid_external_action_preserves_state_and_chance() {
        let model = PandemicForwardModel;
        let mut state = setup(2, HandVisibility::Closed);
        reach_main(&model, &mut state);
        let snapshot = state.clone();
        let actor = state.public.active_player;
        let invalid = Action::Treat {
            disease: Disease::Black,
        };
        if !model
            .available_actions(&state, actor)
            .unwrap()
            .contains(&invalid)
        {
            assert_eq!(
                model.next(&mut state, actor, &invalid),
                Err(Error::IllegalAction)
            );
            assert_eq!(state, snapshot);
        }
    }

    #[test]
    fn scientist_cures_with_four_cards_and_operations_flight_is_once_per_turn() {
        let model = PandemicForwardModel;
        let mut scientist = initialize(
            &Parameters {
                seed: 9,
                hands: HandVisibility::Open,
                fixed_roles: Some(vec![Role::Scientist, Role::Medic]),
            },
            2,
        )
        .unwrap();
        scientist.phase = Phase::Main;
        scientist.public.active_player = PlayerId::new(0);
        scientist.hands[0] = vec![Card::City(0), Card::City(1), Card::City(2), Card::City(3)];
        update_counts(&mut scientist);
        let cure = Action::Cure {
            disease: Disease::Blue,
            cards: vec![0, 1, 2, 3],
        };
        assert!(
            model
                .available_actions(&scientist, PlayerId::new(0))
                .unwrap()
                .contains(&cure)
        );
        model.next(&mut scientist, PlayerId::new(0), &cure).unwrap();
        assert!(scientist.public.cured[Disease::Blue.index()]);
        assert_eq!(scientist.public.actions_used, 1);

        let mut expert = initialize(
            &Parameters {
                seed: 9,
                hands: HandVisibility::Open,
                fixed_roles: Some(vec![Role::OperationsExpert, Role::Dispatcher]),
            },
            2,
        )
        .unwrap();
        expert.phase = Phase::Main;
        expert.public.active_player = PlayerId::new(0);
        expert.hands[0].push(Card::City(1));
        update_counts(&mut expert);
        let flight = Action::Move {
            pawn: PlayerId::new(0),
            kind: MoveKind::OperationsFlight,
            city: city("Paris") as u8,
            card: Some(1),
        };
        assert!(
            model
                .available_actions(&expert, PlayerId::new(0))
                .unwrap()
                .contains(&flight)
        );
        model.next(&mut expert, PlayerId::new(0), &flight).unwrap();
        reach_main(&model, &mut expert);
        assert!(expert.operations_flight_used);
        assert!(
            !model
                .available_actions(&expert, PlayerId::new(0))
                .unwrap()
                .iter()
                .any(|action| {
                    matches!(
                        action,
                        Action::Move {
                            kind: MoveKind::OperationsFlight,
                            ..
                        }
                    )
                })
        );
    }

    #[test]
    fn sixth_station_is_moved_instead_of_created() {
        let model = PandemicForwardModel;
        let mut state = initialize(
            &Parameters {
                seed: 9,
                hands: HandVisibility::Open,
                fixed_roles: Some(vec![Role::OperationsExpert, Role::Scientist]),
            },
            2,
        )
        .unwrap();
        state.phase = Phase::Main;
        state.public.active_player = PlayerId::new(0);
        state.public.stations = [false; CITY_COUNT];
        for station in 0..6 {
            state.public.stations[station] = true;
        }
        let destination = city("Paris") as u8;
        state.public.locations[0] = destination;
        let build = Action::BuildStation {
            city: destination,
            replace: Some(0),
        };
        assert!(
            model
                .available_actions(&state, PlayerId::new(0))
                .unwrap()
                .contains(&build)
        );
        model.next(&mut state, PlayerId::new(0), &build).unwrap();
        assert_eq!(
            state
                .public
                .stations
                .iter()
                .filter(|&&station| station)
                .count(),
            6
        );
        assert!(!state.public.stations[0]);
        assert!(state.public.stations[destination as usize]);
    }

    #[test]
    fn dispatcher_and_researcher_use_consent_without_hidden_hand_leaks() {
        let model = PandemicForwardModel;
        let mut state = initialize(
            &Parameters {
                seed: 12,
                hands: HandVisibility::Closed,
                fixed_roles: Some(vec![Role::Dispatcher, Role::Researcher]),
            },
            2,
        )
        .unwrap();
        state.phase = Phase::Main;
        state.public.active_player = PlayerId::new(0);
        let move_other = Action::Move {
            pawn: PlayerId::new(1),
            kind: MoveKind::Drive,
            city: city("Chicago") as u8,
            card: None,
        };
        assert!(
            model
                .available_actions(&state, PlayerId::new(0))
                .unwrap()
                .contains(&move_other)
        );
        model
            .next(&mut state, PlayerId::new(0), &move_other)
            .unwrap();
        assert_eq!(
            model.next_player(&state),
            Decision::Player(PlayerId::new(1))
        );
        model
            .next(&mut state, PlayerId::new(1), &Action::AcceptMove)
            .unwrap();
        assert_eq!(state.public.locations[1], city("Chicago") as u8);
        reach_main(&model, &mut state);
        state.public.locations[1] = city("Atlanta") as u8;
        state.hands[1].push(Card::City(9));
        update_counts(&mut state);
        let request = Action::Share {
            from: PlayerId::new(1),
            to: PlayerId::new(0),
            card: None,
        };
        assert!(
            model
                .available_actions(&state, PlayerId::new(0))
                .unwrap()
                .contains(&request)
        );
        model.next(&mut state, PlayerId::new(0), &request).unwrap();
        assert!(
            model
                .available_actions(&state, PlayerId::new(1))
                .unwrap()
                .contains(&Action::AcceptShare { card: 9 })
        );
        model
            .next(
                &mut state,
                PlayerId::new(1),
                &Action::AcceptShare { card: 9 },
            )
            .unwrap();
        assert!(state.hands[0].contains(&Card::City(9)));
    }

    #[test]
    fn dispatcher_direct_flight_uses_own_card_after_pawn_owner_accepts() {
        let model = PandemicForwardModel;
        let mut state = initialize(
            &Parameters {
                seed: 12,
                hands: HandVisibility::Closed,
                fixed_roles: Some(vec![Role::Dispatcher, Role::Researcher]),
            },
            2,
        )
        .unwrap();
        state.phase = Phase::Main;
        state.public.active_player = PlayerId::new(0);
        let destination = city("Tokyo") as u8;
        state.hands[0].push(Card::City(destination));
        update_counts(&mut state);
        let flight = Action::Move {
            pawn: PlayerId::new(1),
            kind: MoveKind::DirectFlight,
            city: destination,
            card: Some(destination),
        };
        assert!(
            model
                .available_actions(&state, PlayerId::new(0))
                .unwrap()
                .contains(&flight)
        );
        model.next(&mut state, PlayerId::new(0), &flight).unwrap();
        assert_eq!(
            model.next_player(&state),
            Decision::Player(PlayerId::new(1))
        );
        assert!(state.hands[0].contains(&Card::City(destination)));
        assert_eq!(state.public.actions_used, 0);
        model
            .next(&mut state, PlayerId::new(1), &Action::AcceptMove)
            .unwrap();
        assert_eq!(state.public.locations[1], destination);
        assert!(!state.hands[0].contains(&Card::City(destination)));
        assert!(
            state
                .public
                .player_discard
                .contains(&Card::City(destination))
        );
        assert_eq!(state.public.actions_used, 1);
    }

    #[test]
    fn one_quiet_night_at_turn_start_skips_that_turns_infection() {
        let model = PandemicForwardModel;
        let mut state = initialize(
            &Parameters {
                seed: 31,
                hands: HandVisibility::Open,
                fixed_roles: Some(vec![Role::Scientist, Role::Dispatcher]),
            },
            2,
        )
        .unwrap();
        state.hands[0].push(Card::Event(Event::OneQuietNight));
        state.player_deck = VecDeque::from([Card::City(0), Card::City(1)]);
        update_counts(&mut state);
        let event = Action::PlayEvent {
            event: Event::OneQuietNight,
            target: EventTarget::QuietNight,
            source: EventSource::Hand,
        };
        assert_eq!(
            model.available_actions(&state, PlayerId::new(0)).unwrap(),
            vec![Action::Pass]
        );
        assert_eq!(
            model.next(&mut state, PlayerId::new(0), &event),
            Err(Error::IllegalAction)
        );
        reach_main(&model, &mut state);
        assert!(
            model
                .available_actions(&state, PlayerId::new(0))
                .unwrap()
                .contains(&event)
        );
        model.next(&mut state, PlayerId::new(0), &event).unwrap();
        assert_eq!(state.quiet_night_turn, Some(0));
        let deck_before = state.infection_deck.len();
        model
            .next(&mut state, PlayerId::new(0), &Action::EndActions)
            .unwrap();
        assert_eq!(state.infection_deck.len(), deck_before);
        assert_eq!(state.quiet_night_turn, None);
        assert!(
            matches!(state.phase, Phase::Window { ref resume, .. } if matches!(**resume, Phase::Main))
        );
    }

    #[test]
    fn contingency_planner_plays_stored_grant_without_spending_action() {
        let model = PandemicForwardModel;
        let mut state = initialize(
            &Parameters {
                seed: 6,
                hands: HandVisibility::Open,
                fixed_roles: Some(vec![Role::ContingencyPlanner, Role::Medic]),
            },
            2,
        )
        .unwrap();
        state.phase = Phase::Main;
        state.public.active_player = PlayerId::new(0);
        state
            .public
            .player_discard
            .push(Card::Event(Event::GovernmentGrant));
        let take = Action::TakeEvent {
            event: Event::GovernmentGrant,
        };
        model.next(&mut state, PlayerId::new(0), &take).unwrap();
        assert_eq!(state.contingency[0], Some(Event::GovernmentGrant));
        let chicago = city("Chicago") as u8;
        let grant = Action::PlayEvent {
            event: Event::GovernmentGrant,
            target: EventTarget::GovernmentGrant {
                city: chicago,
                replace: None,
            },
            source: EventSource::Contingency,
        };
        assert!(
            model
                .available_actions(&state, PlayerId::new(0))
                .unwrap()
                .contains(&grant)
        );
        model.next(&mut state, PlayerId::new(0), &grant).unwrap();
        assert!(state.public.stations[chicago as usize]);
        assert_eq!(state.contingency[0], None);
        assert_eq!(state.removed_events, [Event::GovernmentGrant]);
        assert_eq!(state.public.actions_used, 1);
    }

    #[test]
    fn cured_team_wins_and_cube_or_outbreak_exhaustion_loses() {
        let model = PandemicForwardModel;
        let mut cured = initialize(
            &Parameters {
                seed: 18,
                hands: HandVisibility::Open,
                fixed_roles: Some(vec![Role::Scientist, Role::Dispatcher]),
            },
            2,
        )
        .unwrap();
        cured.phase = Phase::Main;
        cured.public.active_player = PlayerId::new(0);
        cured.public.cured = [false, true, true, true];
        cured.hands[0] = vec![Card::City(0), Card::City(1), Card::City(2), Card::City(3)];
        update_counts(&mut cured);
        let cure = Action::Cure {
            disease: Disease::Blue,
            cards: vec![0, 1, 2, 3],
        };
        model.next(&mut cured, PlayerId::new(0), &cure).unwrap();
        assert_eq!(cured.public.outcome, TeamOutcome::Won);
        assert!(matches!(model.next_player(&cured), Decision::Finished));
        assert_eq!(
            model.player_result(&cured, PlayerId::new(1)).unwrap(),
            PlayerResult::Win
        );

        let mut cubes = setup(2, HandVisibility::Open);
        cubes.public.cube_supply[Disease::Blue.index()] = 0;
        cubes.public.cubes[city("Paris")][Disease::Blue.index()] = 0;
        infect_city(&mut cubes, city("Paris") as u8, 1).unwrap();
        assert_eq!(cubes.public.outcome, TeamOutcome::Lost(LossReason::Cubes));

        let mut outbreaks = setup(2, HandVisibility::Open);
        outbreaks.public.outbreaks = 7;
        outbreaks.public.cubes[city("Paris")][Disease::Blue.index()] = 3;
        infect_city(&mut outbreaks, city("Paris") as u8, 1).unwrap();
        assert_eq!(
            outbreaks.public.outcome,
            TeamOutcome::Lost(LossReason::Outbreaks)
        );
    }

    #[test]
    fn saved_state_replays_identical_randomness_and_actions() {
        let model = PandemicForwardModel;
        let left = setup(2, HandVisibility::Closed);
        let mut a = left.clone();
        let mut b = left;
        for _ in 0..1000 {
            let Decision::Player(actor) = model.next_player(&a) else {
                break;
            };
            let actions = model.available_actions(&a, actor).unwrap();
            let selected = match a.phase {
                Phase::Main => Action::EndActions,
                Phase::Window { .. } => Action::Pass,
                Phase::Consent { .. } => Action::Decline,
                Phase::Discard { .. } => actions
                    .into_iter()
                    .find(|action| matches!(action, Action::Discard { .. }))
                    .unwrap(),
                Phase::Forecast { .. } => Action::ForecastChoose { index: 0 },
                _ => panic!("no automatic phase should be visible"),
            };
            model.next(&mut a, actor, &selected).unwrap();
            model.next(&mut b, actor, &selected).unwrap();
            assert_eq!(a, b);
            assert_eq!(a.chance_snapshot(), b.chance_snapshot());
        }
        assert_ne!(a.public.outcome, TeamOutcome::Ongoing);
    }

    #[test]
    fn shared_runner_completes_first_available_games() {
        use crate::agents::FirstAvailableAgent;
        for players in 2..=4 {
            let mut state = setup(players, HandVisibility::Closed);
            let mut agents = (0..players)
                .map(|seat| FirstAvailableAgent::new(seat as u64))
                .collect::<Vec<_>>();
            crate::runner::run_game(&PandemicForwardModel, &mut state, &mut agents).unwrap();
            assert_ne!(state.public.outcome, TeamOutcome::Ongoing);
        }
    }

    #[test]
    fn varied_random_games_preserve_card_and_cube_supplies() {
        use crate::core::random::AgentRng;
        let model = PandemicForwardModel;
        for players in 2..=4 {
            for hands in [HandVisibility::Open, HandVisibility::Closed] {
                for seed in 0..8 {
                    let mut state = initialize(
                        &Parameters {
                            seed,
                            hands,
                            fixed_roles: None,
                        },
                        players,
                    )
                    .unwrap();
                    let mut choices = AgentRng::new(seed + 1000);
                    for _ in 0..3000 {
                        let Decision::Player(actor) = model.next_player(&state) else {
                            break;
                        };
                        let actions = model.available_actions(&state, actor).unwrap();
                        let chosen = choices
                            .index(actions.len())
                            .expect("ongoing decision has action");
                        model.next(&mut state, actor, &actions[chosen]).unwrap();
                        for disease in Disease::ALL {
                            let color = disease.index();
                            let on_board = state
                                .public
                                .cubes
                                .iter()
                                .map(|city| city[color] as usize)
                                .sum::<usize>();
                            assert_eq!(on_board + state.public.cube_supply[color] as usize, 24);
                        }
                    }
                    assert_ne!(
                        state.public.outcome,
                        TeamOutcome::Ongoing,
                        "players={players} seed={seed} hands={hands:?}"
                    );
                }
            }
        }
    }
}
