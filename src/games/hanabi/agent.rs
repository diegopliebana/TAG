//! A deliberately simple observation-only Hanabi teammate.
//! It treats clues as facts, without inferring an agreed signaling convention.
use super::{Action, Card, Clue, Color, HanabiForwardModel, Knowledge, MAX_CLUES, Observation};
use crate::agents::Agent;
use crate::core::PlayerId;
use crate::core::checkpoint::Checkpoint;
use crate::core::random::{AgentRng, AgentRngSnapshot, RngSnapshotError};

#[derive(Debug)]
pub struct ClueAwareAgent {
    rng: AgentRng,
}
impl ClueAwareAgent {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: AgentRng::new(seed),
        }
    }
}
impl Checkpoint for ClueAwareAgent {
    type Snapshot = AgentRngSnapshot;
    type RestoreError = RngSnapshotError;
    fn snapshot(&self) -> Self::Snapshot {
        self.rng.snapshot()
    }
    fn from_snapshot(snapshot: &Self::Snapshot) -> Result<Self, Self::RestoreError> {
        Ok(Self {
            rng: AgentRng::from_snapshot(snapshot)?,
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentError {
    EmptyActions,
    InvalidObservation,
}
impl std::fmt::Display for AgentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for AgentError {}

fn remaining(view: &Observation) -> [[u8; 5]; 5] {
    let mut counts = [[0; 5]; 5];
    counts.fill([3, 2, 2, 2, 1]);
    for color in Color::ALL {
        for rank in 1..=view.public.fireworks[color.index()] {
            counts[color.index()][(rank - 1) as usize] -= 1;
        }
    }
    for card in view
        .public
        .discards
        .iter()
        .chain(view.hands.iter().flatten().flatten())
    {
        counts[card.color.index()][(card.rank - 1) as usize] -= 1;
    }
    counts
}
fn possible(card: Card, knowledge: Knowledge) -> bool {
    knowledge.colors & (1 << card.color.index()) != 0
        && knowledge.ranks & (1 << (card.rank - 1)) != 0
}
fn playable(view: &Observation, card: Card) -> bool {
    view.public.fireworks[card.color.index()] + 1 == card.rank
}
fn dead(view: &Observation, card: Card) -> bool {
    card.rank <= view.public.fireworks[card.color.index()]
}
fn own_probabilities(
    view: &Observation,
    slot: usize,
    counts: &[[u8; 5]; 5],
) -> Result<(f64, f64, f64), AgentError> {
    let knowledge = *view
        .own_knowledge
        .get(slot)
        .ok_or(AgentError::InvalidObservation)?;
    let mut total = 0u32;
    let mut play = 0u32;
    let mut spent = 0u32;
    let mut critical = 0u32;
    for color in Color::ALL {
        for rank in 1..=5 {
            let card = Card { color, rank };
            if possible(card, knowledge) {
                let count = u32::from(counts[color.index()][(rank - 1) as usize]);
                total += count;
                if playable(view, card) {
                    play += count;
                }
                if dead(view, card) {
                    spent += count;
                }
                if count == 1 && !dead(view, card) {
                    critical += count;
                }
            }
        }
    }
    if total == 0 {
        return Err(AgentError::InvalidObservation);
    }
    Ok((
        play as f64 / total as f64,
        spent as f64 / total as f64,
        critical as f64 / total as f64,
    ))
}
fn clue_value(view: &Observation, target: PlayerId, clue: Clue) -> f64 {
    let seat = target.index();
    let mut value = 25.0;
    let next = (view.observer.index() + 1) % view.hands.len();
    if seat == next {
        value += 3.0;
    }
    for (slot, face) in view.hands[seat].iter().enumerate() {
        let Some(card) = face else { continue };
        let matches = match clue {
            Clue::Color(color) => card.color == color,
            Clue::Rank(rank) => card.rank == rank,
        };
        let current = view.hand_knowledge[seat][slot];
        let mut updated = current;
        updated.apply(clue, matches);
        if updated != current && matches && playable(view, *card) {
            value += 12.0;
            if updated.colors.count_ones() == 1 && updated.ranks.count_ones() == 1 {
                value += 5.0;
            }
        }
    }
    value
}
impl Agent<HanabiForwardModel> for ClueAwareAgent {
    type Error = AgentError;
    fn rng(&self) -> &AgentRng {
        &self.rng
    }
    fn rng_mut(&mut self) -> &mut AgentRng {
        &mut self.rng
    }
    fn choose(
        &mut self,
        _: &HanabiForwardModel,
        actor: PlayerId,
        view: &Observation,
        actions: &[Action],
    ) -> Result<usize, AgentError> {
        if actions.is_empty() {
            return Err(AgentError::EmptyActions);
        }
        if view.observer != actor
            || actor.index() >= view.hands.len()
            || view.hand_knowledge.len() != view.hands.len()
        {
            return Err(AgentError::InvalidObservation);
        }
        let counts = remaining(view);
        let mut best = f64::NEG_INFINITY;
        let mut ties = Vec::new();
        for (index, action) in actions.iter().enumerate() {
            let score = match *action {
                Action::Play { slot } => {
                    let (p, _, _) = own_probabilities(view, slot, &counts)?;
                    if p == 1.0 { 100.0 } else { -30.0 + 25.0 * p }
                }
                Action::Discard { slot } => {
                    let (play, spent, critical) = own_probabilities(view, slot, &counts)?;
                    if spent == 1.0 {
                        70.0
                    } else {
                        15.0 - 20.0 * play - 10.0 * critical + 5.0 * spent
                    }
                }
                Action::Clue { target, clue } => {
                    if view.public.clues == 0 || target == actor {
                        return Err(AgentError::InvalidObservation);
                    }
                    clue_value(view, target, clue)
                        + if view.public.clues == MAX_CLUES {
                            5.0
                        } else {
                            0.0
                        }
                }
            };
            if score > best {
                best = score;
                ties.clear();
                ties.push(index);
            } else if score == best {
                ties.push(index);
            }
        }
        Ok(ties[self.rng.index(ties.len()).expect("nonempty action list")])
    }
}
