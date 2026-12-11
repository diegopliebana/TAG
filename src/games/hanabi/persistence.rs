//! Exact privileged state for the browser session and replay verifier.
use super::*;
use crate::core::evaluation::Evaluator;
use crate::replay::{PersistableGame, PersistenceError, ReplayGame, RngData};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SavedState {
    public: PublicState,
    hands: Vec<Vec<Card>>,
    knowledge: Vec<Vec<Knowledge>>,
    deck: Vec<Card>,
    chance: RngData,
}
fn invalid(message: impl std::fmt::Display) -> PersistenceError {
    PersistenceError::Invalid(message.to_string())
}
impl PersistableGame for HanabiForwardModel {
    type SavedState = SavedState;
    const GAME_ID: &'static str = "hanabi";
    const RULES_VERSION: u32 = 1;
    fn storage_units(_: &Parameters) -> Option<usize> {
        Some(50)
    }
    fn validation_work(_: &Parameters, data: &SavedState) -> Option<usize> {
        data.public
            .clue_history
            .len()
            .checked_mul(25)?
            .checked_add(2000)
    }
    fn state_data(&self, state: &State) -> SavedState {
        SavedState {
            public: state.public.clone(),
            hands: state.hands.clone(),
            knowledge: state.knowledge.clone(),
            deck: state.deck.iter().copied().collect(),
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
        if !(2..=5).contains(&n)
            || p.first_player != parameters.first_player
            || p.active_player.index() >= n
            || p.clues > MAX_CLUES
            || p.strikes > MAX_STRIKES
            || p.fireworks.iter().any(|&height| height > 5)
            || p.hand_counts.len() != n
            || data.knowledge.len() != n
            || data.deck.len() > 50
            || p.discards.len() > 50
            || p.clue_history.len() > 200
            || p.turns_completed > 200
            || p.final_turns_remaining.is_some_and(|v| {
                v > n || !data.deck.is_empty() || (v == 0) != (p.outcome == TeamOutcome::Scored)
            })
            || p.outcome == TeamOutcome::Perfect && p.score() != 25
            || p.outcome == TeamOutcome::Failed && p.strikes != MAX_STRIKES
            || p.outcome == TeamOutcome::Scored && p.final_turns_remaining != Some(0)
            || p.outcome == TeamOutcome::Ongoing && (p.score() == 25 || p.strikes == MAX_STRIKES)
        {
            return Err(invalid("invalid Hanabi state dimensions or result"));
        }
        let hand_limit = if n <= 3 { 5 } else { 4 };
        if data.hands.iter().enumerate().any(|(seat, hand)| {
            hand.len() > hand_limit
                || p.hand_counts[seat] != hand.len()
                || data.knowledge[seat].len() != hand.len()
                || hand.iter().zip(&data.knowledge[seat]).any(|(card, k)| {
                    !(1..=5).contains(&card.rank)
                        || k.colors == 0
                        || k.ranks == 0
                        || k.colors & !0b11111 != 0
                        || k.ranks & !0b11111 != 0
                        || k.colors & (1 << card.color.index()) == 0
                        || k.ranks & (1 << (card.rank - 1)) == 0
                })
        }) || p.draw_count != data.deck.len()
        {
            return Err(invalid("Hanabi hands or clue knowledge disagree"));
        }
        let mut inventory = data.deck.clone();
        inventory.extend(data.hands.iter().flatten().copied());
        inventory.extend(p.discards.iter().copied());
        for color in Color::ALL {
            for rank in 1..=p.fireworks[color.index()] {
                inventory.push(Card { color, rank });
            }
        }
        if !cards::same_multiset(&standard_deck(), &inventory) {
            return Err(invalid("Hanabi card inventory disagrees"));
        }
        if p.clue_history.iter().any(|event| {
            event.giver.index() >= n
                || event.target.index() >= n
                || event.giver == event.target
                || event.slots.is_empty()
                || event.slots.iter().any(|&slot| slot >= hand_limit)
        }) {
            return Err(invalid("invalid Hanabi clue history"));
        }
        let chance = data.chance.snapshot()?;
        let expected = self
            .init_state(parameters, n)
            .map_err(invalid)?
            .random
            .snapshot()
            .generator;
        if chance != expected {
            return Err(invalid("Hanabi shuffle stream disagrees with setup seed"));
        }
        let random =
            ChanceRng::from_snapshot(&ChanceRngSnapshot { generator: chance }).map_err(invalid)?;
        Ok(State {
            public: p.clone(),
            hands: data.hands.clone(),
            knowledge: data.knowledge.clone(),
            deck: VecDeque::from(data.deck.clone()),
            random,
        })
    }
}
#[derive(Default)]
pub struct ReplayEvaluator;
impl Evaluator<State> for ReplayEvaluator {
    type Error = Error;
    fn evaluate(&mut self, state: &State, player: PlayerId) -> Result<f64, Error> {
        HanabiForwardModel.player_score(state, player)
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
impl ReplayGame for HanabiForwardModel {
    type SavedEvaluator = ReplayEvaluator;
    fn verification_work(_: &Parameters, _: bool) -> Option<usize> {
        Some(20000)
    }
}
