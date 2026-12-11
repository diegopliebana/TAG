//! Stable policy IDs and observer-only numeric inputs for Hanabi.
use super::*;
use crate::learning::{
    ActionMapping, ActionSpec, DType, EncodedObservation, EncodingConfiguration, EncodingIdentity,
    Float32Tensor, LearningError, LearningGame, LearningLimits, LearningSpec, PayloadSpec,
    ResultTag, TensorSpec, metadata_spec,
};

const SLOTS: usize = 5;
const HISTORY: usize = 200;
const BASE: usize = 2 * SLOTS;

fn invalid(message: impl Into<String>) -> LearningError {
    LearningError::Invalid(message.into())
}
fn size(n: usize) -> usize {
    BASE + n * 10
}
fn identity(n: usize) -> EncodingIdentity {
    EncodingIdentity {
        game: "hanabi",
        rules_version: 1,
        encoding_version: 1,
        player_count: n,
        configuration: EncodingConfiguration::Named(Default::default()),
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
            "fireworks",
            vec![COLORS],
            vec!["color"],
            vec!["red_yellow_green_white_blue_height"],
            (0, 5),
        ),
        tensor(
            "players",
            vec![n, 3],
            vec!["absolute_seat", "component"],
            vec!["hand_count", "is_observer", "is_active"],
            (0, 5),
        ),
        tensor(
            "hands",
            vec![n, SLOTS, 3],
            vec!["absolute_seat", "slot", "component"],
            vec![
                "visible_color_plus_one_or_zero",
                "visible_rank_or_zero",
                "slot_present",
            ],
            (0, 5),
        ),
        tensor(
            "knowledge",
            vec![n, SLOTS, 2],
            vec!["absolute_seat", "slot", "component"],
            vec!["possible_color_bits", "possible_rank_bits"],
            (0, 31),
        ),
        tensor(
            "discards",
            vec![COLORS, 5],
            vec!["color", "rank_1_to_5"],
            vec!["discarded_copy_count"],
            (0, 3),
        ),
        tensor(
            "context",
            vec![9],
            vec!["component"],
            vec![
                "clues",
                "strikes",
                "draw_count",
                "final_turns_plus_one_or_zero",
                "turns_completed",
                "score",
                "active_player_plus_one",
                "first_player_plus_one",
                "outcome_ongoing_1_perfect_2_failed_3_scored_4",
            ],
            (0, 200),
        ),
        tensor(
            "clue_history",
            vec![HISTORY, 5],
            vec!["event", "component"],
            vec![
                "giver_plus_one",
                "target_plus_one",
                "color_1_rank_2",
                "value_plus_one",
                "slot_bitmask",
            ],
            (0, 31),
        ),
        tensor(
            "terminal_values",
            vec![n],
            vec!["absolute_seat"],
            vec!["ongoing_zero_terminal_score_scaled_minus_one_to_one"],
            (-1, 1),
        ),
    ]
}
fn validate(o: &Observation) -> Result<usize, LearningError> {
    let p = &o.public;
    let n = p.hand_counts.len();
    if !(2..=5).contains(&n)
        || o.observer.index() >= n
        || p.active_player.index() >= n
        || p.first_player.index() >= n
        || o.hands.len() != n
        || o.hand_knowledge.len() != n
        || o.own_knowledge.len() != p.hand_counts[o.observer.index()]
        || p.clues > MAX_CLUES
        || p.strikes > MAX_STRIKES
        || p.fireworks.iter().any(|&v| v > 5)
        || p.clue_history.len() > HISTORY
        || p.discards.len() > 50
        || p.draw_count > 50
        || p.turns_completed > HISTORY
        || p.final_turns_remaining.is_some_and(|v| v > n)
        || p.clue_history.iter().any(|e| {
            e.giver.index() >= n
                || e.target.index() >= n
                || e.slots.iter().any(|&slot| slot >= SLOTS)
                || matches!(e.clue,Clue::Rank(rank) if !(1..=5).contains(&rank))
        })
        || o.hands.iter().enumerate().any(|(seat, hand)| {
            hand.len() != p.hand_counts[seat]
                || hand.len() > if n <= 3 { 5 } else { 4 }
                || o.hand_knowledge[seat].len() != hand.len()
                || hand.iter().enumerate().any(|(slot, card)| {
                    (seat == o.observer.index()) != card.is_none()
                        || card.is_some_and(|c| !(1..=5).contains(&c.rank))
                        || o.hand_knowledge[seat][slot].colors == 0
                        || o.hand_knowledge[seat][slot].ranks == 0
                })
        })
    {
        return Err(invalid("inconsistent Hanabi observation"));
    }
    Ok(n)
}

fn clue_code(clue: Clue) -> usize {
    match clue {
        Clue::Color(color) => color.index(),
        Clue::Rank(rank) => 4 + rank as usize,
    }
}
fn clue_from(code: usize) -> Clue {
    if code < 5 {
        Clue::Color(Color::ALL[code])
    } else {
        Clue::Rank((code - 4) as u8)
    }
}
fn reward(p: &PublicState) -> f32 {
    if p.outcome == TeamOutcome::Ongoing {
        0.
    } else {
        2. * f32::from(p.score()) / 25. - 1.
    }
}

impl LearningGame for HanabiForwardModel {
    fn learning_spec(
        &self,
        p: &Parameters,
        limits: LearningLimits,
    ) -> Result<LearningSpec, LearningError> {
        self.learning_spec_for_players(p, 2, limits)
    }
    fn learning_spec_for_players(
        &self,
        p: &Parameters,
        n: usize,
        limits: LearningLimits,
    ) -> Result<LearningSpec, LearningError> {
        if !(2..=5).contains(&n) || p.first_player.index() >= n {
            return Err(invalid(
                "Hanabi requires 2-5 seats and a valid first player",
            ));
        }
        if limits.max_cells < 50 || limits.max_bytes < size(n) + 8 * size(n) {
            return Err(LearningError::ResourceLimit);
        }
        Ok(LearningSpec {
            identity: identity(n),
            payloads: layouts(n),
            metadata: metadata_spec(n),
            actions: ActionSpec {
                size: size(n),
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
        let n = validate(o)?;
        let spec = self.learning_spec_for_players(
            &Parameters {
                seed: 0,
                first_player: o.public.first_player,
            },
            n,
            limits,
        )?;
        let offered_action_ids = self
            .offered_actions(o)
            .iter()
            .map(|a| self.action_id(o, a))
            .collect::<Result<Vec<_>, _>>()?;
        let mut action_mask = vec![false; spec.actions.size];
        for &id in &offered_action_ids {
            action_mask[id] = true;
        }
        let mut bytes = spec.actions.size + offered_action_ids.len() * 8;
        let mut tensors = Vec::new();
        let p = &o.public;
        for (i, &name) in names.iter().enumerate() {
            if names[..i].contains(&name) {
                return Err(invalid(format!("duplicate payload: {name}")));
            }
            let descriptor = spec
                .payloads
                .iter()
                .find(|s| s.name() == name)
                .ok_or_else(|| LearningError::UnsupportedPayload(name.into()))?
                .tensor()
                .expect("feature tensor");
            let values: Vec<f32> = match name {
                "fireworks" => p.fireworks.iter().map(|&v| v as f32).collect(),
                "players" => (0..n)
                    .flat_map(|seat| {
                        [
                            p.hand_counts[seat] as f32,
                            f32::from(seat == o.observer.index()),
                            f32::from(seat == p.active_player.index()),
                        ]
                    })
                    .collect(),
                "hands" => (0..n)
                    .flat_map(|seat| {
                        (0..SLOTS).flat_map(move |slot| {
                            let card = o.hands[seat].get(slot).copied().flatten();
                            [
                                card.map_or(0., |c| (c.color.index() + 1) as f32),
                                card.map_or(0., |c| c.rank as f32),
                                f32::from(slot < o.hands[seat].len()),
                            ]
                        })
                    })
                    .collect(),
                "knowledge" => (0..n)
                    .flat_map(|seat| {
                        (0..SLOTS).flat_map(move |slot| {
                            o.hand_knowledge[seat]
                                .get(slot)
                                .map_or([0., 0.], |k| [k.colors as f32, k.ranks as f32])
                        })
                    })
                    .collect(),
                "discards" => {
                    let mut counts = vec![0.; COLORS * 5];
                    for card in &p.discards {
                        if !(1..=5).contains(&card.rank) {
                            return Err(invalid("invalid discard rank"));
                        }
                        counts[card.color.index() * 5 + (card.rank - 1) as usize] += 1.;
                    }
                    counts
                }
                "context" => vec![
                    p.clues as f32,
                    p.strikes as f32,
                    p.draw_count as f32,
                    p.final_turns_remaining.map_or(0, |v| v + 1) as f32,
                    p.turns_completed as f32,
                    p.score() as f32,
                    (p.active_player.index() + 1) as f32,
                    (p.first_player.index() + 1) as f32,
                    match p.outcome {
                        TeamOutcome::Ongoing => 1.,
                        TeamOutcome::Perfect => 2.,
                        TeamOutcome::Failed => 3.,
                        TeamOutcome::Scored => 4.,
                    },
                ],
                "clue_history" => {
                    let mut data = vec![0.; HISTORY * 5];
                    for (i, event) in p.clue_history.iter().enumerate() {
                        let (kind, value) = match event.clue {
                            Clue::Color(c) => (1., (c.index() + 1) as f32),
                            Clue::Rank(r) => (2., r as f32),
                        };
                        data[i * 5..i * 5 + 5].copy_from_slice(&[
                            (event.giver.index() + 1) as f32,
                            (event.target.index() + 1) as f32,
                            kind,
                            value,
                            event
                                .slots
                                .iter()
                                .fold(0usize, |mask, &slot| mask | (1 << slot))
                                as f32,
                        ]);
                    }
                    data
                }
                "terminal_values" => vec![reward(p); n],
                _ => unreachable!("validated payload"),
            };
            bytes = bytes
                .checked_add(values.len().checked_mul(4).ok_or(LearningError::Overflow)?)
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
        Ok(EncodedObservation {
            identity: identity(n),
            observer: o.observer,
            next_player: (p.outcome == TeamOutcome::Ongoing).then_some(p.active_player),
            tensors,
            progress: [
                p.turns_completed as i64,
                p.turns_completed as i64,
                p.turns_completed as i64,
                0,
            ],
            results: vec![
                match p.outcome {
                    TeamOutcome::Ongoing => ResultTag::Ongoing,
                    TeamOutcome::Perfect => ResultTag::Win,
                    TeamOutcome::Failed => ResultTag::Loss,
                    TeamOutcome::Scored => ResultTag::Draw,
                };
                n
            ],
            action_mask,
            offered_action_ids,
        })
    }
    fn action_id(&self, o: &Observation, action: &Action) -> Result<usize, LearningError> {
        let n = validate(o)?;
        Ok(match *action {
            Action::Play { slot } if slot < SLOTS => slot,
            Action::Discard { slot } if slot < SLOTS => SLOTS + slot,
            Action::Clue { target, clue } if target.index() < n && target != o.observer => {
                if matches!(clue,Clue::Rank(rank) if !(1..=5).contains(&rank)) {
                    return Err(invalid("invalid clue rank"));
                }
                BASE + target.index() * 10 + clue_code(clue)
            }
            _ => return Err(invalid("Hanabi action outside fixed domain")),
        })
    }
    fn action_from_id(&self, o: &Observation, id: usize) -> Result<Action, LearningError> {
        let n = validate(o)?;
        Ok(match id {
            0..=4 => Action::Play { slot: id },
            5..=9 => Action::Discard { slot: id - SLOTS },
            BASE.. if id < size(n) => {
                let target = PlayerId::new((id - BASE) / 10);
                if target == o.observer {
                    return Err(invalid("cannot clue own hand"));
                }
                Action::Clue {
                    target,
                    clue: clue_from((id - BASE) % 10),
                }
            }
            _ => return Err(invalid("Hanabi action ID outside fixed domain")),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::{Agent, RandomAgent};
    #[test]
    fn action_ids_and_observer_arrays_keep_hidden_cards_out() {
        let model = HanabiForwardModel;
        for n in 2..=5 {
            let p = Parameters {
                seed: 42,
                first_player: PlayerId::new(0),
            };
            let state = model.init_state(&p, n).unwrap();
            let spec = model
                .learning_spec_for_players(&p, n, LearningLimits::default())
                .unwrap();
            assert_eq!(spec.actions.size, 10 + n * 10);
            for seat in 0..n {
                let o = model.observe(&state, PlayerId::new(seat)).unwrap();
                let encoded = model
                    .encode(
                        &o,
                        &["hands", "knowledge", "context"],
                        LearningLimits::default(),
                    )
                    .unwrap();
                let hands = &encoded.tensors[0].values;
                for slot in 0..o.hands[seat].len() {
                    assert_eq!(
                        &hands[(seat * SLOTS + slot) * 3..(seat * SLOTS + slot) * 3 + 3],
                        &[0., 0., 1.]
                    );
                }
                assert_eq!(
                    encoded
                        .offered_action_ids
                        .iter()
                        .copied()
                        .collect::<std::collections::BTreeSet<_>>()
                        .len(),
                    encoded.offered_action_ids.len()
                );
                for action in model.offered_actions(&o) {
                    let id = model.action_id(&o, &action).unwrap();
                    assert_eq!(model.action_from_id(&o, id).unwrap(), action);
                    assert!(encoded.action_mask[id]);
                }
            }
            let before = model.observe(&state, PlayerId::new(0)).unwrap();
            let mut swapped = state.clone();
            std::mem::swap(&mut swapped.hands[0][0], swapped.deck.front_mut().unwrap());
            let after = model.observe(&swapped, PlayerId::new(0)).unwrap();
            assert_eq!(before, after);
            assert_eq!(
                model
                    .encode(
                        &before,
                        &["hands", "knowledge", "context"],
                        LearningLimits::default()
                    )
                    .unwrap(),
                model
                    .encode(
                        &after,
                        &["hands", "knowledge", "context"],
                        LearningLimits::default()
                    )
                    .unwrap()
            );
        }
    }
    #[test]
    fn terminal_value_is_shared_scaled_firework_score() {
        let model = HanabiForwardModel;
        let mut state = model.init_state(&Parameters::default(), 2).unwrap();
        let mut random = RandomAgent::new(3);
        while let Decision::Player(actor) = model.next_player(&state) {
            let o = model.observe(&state, actor).unwrap();
            let actions = model.offered_actions(&o);
            let index = random.choose(&model, actor, &o, &actions).unwrap();
            model.next(&mut state, actor, &actions[index]).unwrap();
        }
        let o = model.observe(&state, PlayerId::new(0)).unwrap();
        let encoded = model
            .encode(
                &o,
                &["terminal_values", "context"],
                LearningLimits::default(),
            )
            .unwrap();
        let expected = 2. * f32::from(state.public.score()) / 25. - 1.;
        assert_eq!(encoded.tensors[0].values, vec![expected; 2]);
        for seat in 0..2 {
            let search_value = model.terminal_value(&state, PlayerId::new(seat)).unwrap();
            assert!((search_value.unwrap() - f64::from(expected)).abs() < 1e-7);
        }
        assert!(encoded.action_mask.iter().all(|&value| !value));
    }
}
