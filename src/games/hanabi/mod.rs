//! Hanabi base game, following the R&R Games rulebook:
//! <https://rnrgames.com/Content/RRGames/images/ProductRules/hanabiRules.pdf>.
//! Five colors only. Card faces in one's own hand and deck order are private.
use crate::core::cards;
use crate::core::checkpoint::Checkpoint;
use crate::core::random::{ChanceRng, ChanceRngSnapshot};
use crate::core::{Decision, ForwardModel, OutcomeScore, PlayerId, PlayerResult, ScoreScope};
use std::collections::VecDeque;
use std::fmt;

pub const COLORS: usize = 5;
pub const MAX_CLUES: u8 = 8;
pub const MAX_STRIKES: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
pub enum Color {
    Red,
    Yellow,
    Green,
    White,
    Blue,
}
impl Color {
    pub const ALL: [Self; COLORS] = [
        Self::Red,
        Self::Yellow,
        Self::Green,
        Self::White,
        Self::Blue,
    ];
    pub const fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
pub struct Card {
    pub color: Color,
    pub rank: u8,
}

/// Bits 0–4 are ranks 1–5 or the five colors. Clues also exclude every
/// nonmatching slot, so a later observation keeps both positive and negative facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
pub struct Knowledge {
    pub colors: u8,
    pub ranks: u8,
}
impl Default for Knowledge {
    fn default() -> Self {
        Self {
            colors: 0b11111,
            ranks: 0b11111,
        }
    }
}
impl Knowledge {
    fn apply(&mut self, clue: Clue, matches: bool) {
        match clue {
            Clue::Color(color) => update_mask(&mut self.colors, 1 << color.index(), matches),
            Clue::Rank(rank) => update_mask(&mut self.ranks, 1 << (rank - 1), matches),
        }
    }
}
fn update_mask(mask: &mut u8, bit: u8, matches: bool) {
    if matches {
        *mask &= bit;
    } else {
        *mask &= !bit;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
pub enum Clue {
    Color(Color),
    Rank(u8),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
pub enum Action {
    Clue { target: PlayerId, clue: Clue },
    Discard { slot: usize },
    Play { slot: usize },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "replay", serde(deny_unknown_fields))]
pub struct Parameters {
    pub seed: u64,
    pub first_player: PlayerId,
}
impl Default for Parameters {
    fn default() -> Self {
        Self {
            seed: 0,
            first_player: PlayerId::new(0),
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
pub enum TeamOutcome {
    Ongoing,
    Perfect,
    Failed,
    Scored,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
pub struct ClueEvent {
    pub giver: PlayerId,
    pub target: PlayerId,
    pub clue: Clue,
    pub slots: Vec<usize>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
pub struct PublicState {
    pub active_player: PlayerId,
    pub first_player: PlayerId,
    pub fireworks: [u8; COLORS],
    pub discards: Vec<Card>,
    pub clues: u8,
    pub strikes: u8,
    pub draw_count: usize,
    pub hand_counts: Vec<usize>,
    /// Includes the turn on which the last card was drawn, until it ends.
    pub final_turns_remaining: Option<usize>,
    pub turns_completed: usize,
    pub outcome: TeamOutcome,
    pub clue_history: Vec<ClueEvent>,
}
impl PublicState {
    pub fn score(&self) -> u8 {
        self.fireworks.iter().sum()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct State {
    pub public: PublicState,
    hands: Vec<Vec<Card>>,
    knowledge: Vec<Vec<Knowledge>>,
    deck: VecDeque<Card>,
    random: ChanceRng,
}
impl State {
    pub fn privileged_hand(&self, player: PlayerId) -> Result<&[Card], Error> {
        self.hands
            .get(player.index())
            .map(Vec::as_slice)
            .ok_or(Error::InvalidPlayer(player))
    }
    pub fn privileged_deck(&self) -> &VecDeque<Card> {
        &self.deck
    }
    pub fn chance_snapshot(&self) -> ChanceRngSnapshot {
        self.random.snapshot()
    }
}
impl Checkpoint for State {
    type Snapshot = Self;
    type RestoreError = std::convert::Infallible;
    fn snapshot(&self) -> Self {
        self.clone()
    }
    fn from_snapshot(snapshot: &Self) -> Result<Self, Self::RestoreError> {
        Ok(snapshot.clone())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Observation {
    pub observer: PlayerId,
    pub public: PublicState,
    /// None is the observer's own hand; card order and slot count are retained.
    pub hands: Vec<Vec<Option<Card>>>,
    /// Clue constraints for every hand are public facts. Faces remain hidden
    /// for the observer's own slots.
    pub hand_knowledge: Vec<Vec<Knowledge>>,
    pub own_knowledge: Vec<Knowledge>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedPlayers(usize),
    InvalidPlayer(PlayerId),
    InvalidFirstPlayer(PlayerId),
    InvalidDeck,
    InvalidObservation,
    WrongPlayer,
    IllegalAction,
    Finished,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, Default)]
pub struct HanabiForwardModel;
impl HanabiForwardModel {
    /// Controlled top-first deck for rule tests; the normal shuffle still
    /// advances the saved environment RNG by the same amount.
    pub fn init_with_deck(
        &self,
        parameters: &Parameters,
        players: usize,
        top_first: &[Card],
    ) -> Result<State, Error> {
        self.initialize(parameters, players, Some(top_first))
    }
    fn initialize(
        &self,
        parameters: &Parameters,
        players: usize,
        supplied: Option<&[Card]>,
    ) -> Result<State, Error> {
        if !(2..=5).contains(&players) {
            return Err(Error::UnsupportedPlayers(players));
        }
        if parameters.first_player.index() >= players {
            return Err(Error::InvalidFirstPlayer(parameters.first_player));
        }
        let standard = standard_deck();
        let mut random = ChanceRng::new(parameters.seed);
        let deck = cards::prepare_deck(&standard, supplied, &mut random)
            .map_err(|_| Error::InvalidDeck)?;
        let hand_size = if players <= 3 { 5 } else { 4 };
        let mut state = State {
            public: PublicState {
                active_player: parameters.first_player,
                first_player: parameters.first_player,
                fireworks: [0; COLORS],
                discards: Vec::new(),
                clues: MAX_CLUES,
                strikes: 0,
                draw_count: 0,
                hand_counts: vec![0; players],
                final_turns_remaining: None,
                turns_completed: 0,
                outcome: TeamOutcome::Ongoing,
                clue_history: Vec::new(),
            },
            hands: vec![Vec::with_capacity(hand_size); players],
            knowledge: vec![Vec::with_capacity(hand_size); players],
            deck: VecDeque::from(deck),
            random,
        };
        for seat in 0..players {
            for _ in 0..hand_size {
                state.hands[seat].push(cards::draw(&mut state.deck).expect("50 cards cover setup"));
                state.knowledge[seat].push(Knowledge::default());
            }
        }
        state.sync_counts();
        Ok(state)
    }
}
fn standard_deck() -> Vec<Card> {
    let mut deck = Vec::with_capacity(50);
    for color in Color::ALL {
        for (rank, copies) in [(1, 3), (2, 2), (3, 2), (4, 2), (5, 1)] {
            for _ in 0..copies {
                deck.push(Card { color, rank });
            }
        }
    }
    deck
}
impl State {
    fn sync_counts(&mut self) {
        self.public.draw_count = self.deck.len();
        self.public.hand_counts = self.hands.iter().map(Vec::len).collect();
    }
    fn draw_for(&mut self, seat: usize) {
        if let Some(card) = cards::draw(&mut self.deck) {
            self.hands[seat].push(card);
            self.knowledge[seat].push(Knowledge::default());
            if self.deck.is_empty() {
                self.public.final_turns_remaining = Some(self.hands.len());
            }
        }
    }
    fn end_turn(&mut self) {
        self.public.turns_completed += 1;
        if self.public.outcome != TeamOutcome::Ongoing {
            return;
        }
        if let Some(turns) = &mut self.public.final_turns_remaining {
            *turns -= 1;
            if *turns == 0 {
                self.public.outcome = TeamOutcome::Scored;
                return;
            }
        }
        self.public.active_player =
            PlayerId::new((self.public.active_player.index() + 1) % self.hands.len());
    }
}
fn offered(view: &Observation) -> Vec<Action> {
    let p = &view.public;
    if p.outcome != TeamOutcome::Ongoing || p.active_player != view.observer {
        return Vec::new();
    }
    let mut result = Vec::new();
    if p.clues > 0 {
        for (seat, hand) in view.hands.iter().enumerate() {
            if seat == view.observer.index() {
                continue;
            }
            for color in Color::ALL {
                if hand
                    .iter()
                    .any(|card| card.is_some_and(|c| c.color == color))
                {
                    result.push(Action::Clue {
                        target: PlayerId::new(seat),
                        clue: Clue::Color(color),
                    });
                }
            }
            for rank in 1..=5 {
                if hand.iter().any(|card| card.is_some_and(|c| c.rank == rank)) {
                    result.push(Action::Clue {
                        target: PlayerId::new(seat),
                        clue: Clue::Rank(rank),
                    });
                }
            }
        }
    }
    for slot in 0..view.hands[view.observer.index()].len() {
        if p.clues < MAX_CLUES {
            result.push(Action::Discard { slot });
        }
        result.push(Action::Play { slot });
    }
    result
}
impl ForwardModel for HanabiForwardModel {
    type State = State;
    type Action = Action;
    type Observation = Observation;
    type Parameters = Parameters;
    type Error = Error;
    fn init_state(&self, parameters: &Parameters, players: usize) -> Result<State, Error> {
        self.initialize(parameters, players, None)
    }
    fn player_count(&self, state: &State) -> usize {
        state.hands.len()
    }
    fn next_player(&self, state: &State) -> Decision {
        if state.public.outcome == TeamOutcome::Ongoing {
            Decision::Player(state.public.active_player)
        } else {
            Decision::Finished
        }
    }
    fn observe(&self, state: &State, observer: PlayerId) -> Result<Observation, Error> {
        if observer.index() >= state.hands.len() {
            return Err(Error::InvalidPlayer(observer));
        }
        Ok(Observation {
            observer,
            public: state.public.clone(),
            hands: state
                .hands
                .iter()
                .enumerate()
                .map(|(seat, hand)| {
                    hand.iter()
                        .map(|card| {
                            if seat == observer.index() {
                                None
                            } else {
                                Some(*card)
                            }
                        })
                        .collect()
                })
                .collect(),
            hand_knowledge: state.knowledge.clone(),
            own_knowledge: state.knowledge[observer.index()].clone(),
        })
    }
    fn offered_actions(&self, observation: &Observation) -> Vec<Action> {
        offered(observation)
    }
    fn available_actions(&self, state: &State, actor: PlayerId) -> Result<Vec<Action>, Error> {
        if actor.index() >= state.hands.len() {
            return Err(Error::InvalidPlayer(actor));
        }
        if state.public.outcome != TeamOutcome::Ongoing {
            return Ok(Vec::new());
        }
        if actor != state.public.active_player {
            return Err(Error::WrongPlayer);
        }
        Ok(offered(&self.observe(state, actor)?))
    }
    fn next(&self, state: &mut State, actor: PlayerId, action: &Action) -> Result<(), Error> {
        if state.public.outcome != TeamOutcome::Ongoing {
            return Err(Error::Finished);
        }
        if !self.available_actions(state, actor)?.contains(action) {
            return Err(Error::IllegalAction);
        }
        match *action {
            Action::Clue { target, clue } => {
                let seat = target.index();
                let mut slots = Vec::new();
                for (slot, (card, knowledge)) in state.hands[seat]
                    .iter()
                    .zip(&mut state.knowledge[seat])
                    .enumerate()
                {
                    let matches = match clue {
                        Clue::Color(c) => card.color == c,
                        Clue::Rank(r) => card.rank == r,
                    };
                    knowledge.apply(clue, matches);
                    if matches {
                        slots.push(slot);
                    }
                }
                state.public.clues -= 1;
                state.public.clue_history.push(ClueEvent {
                    giver: actor,
                    target,
                    clue,
                    slots,
                });
            }
            Action::Discard { slot } => {
                state
                    .public
                    .discards
                    .push(state.hands[actor.index()].remove(slot));
                state.knowledge[actor.index()].remove(slot);
                state.public.clues += 1;
                state.draw_for(actor.index());
            }
            Action::Play { slot } => {
                let card = state.hands[actor.index()].remove(slot);
                state.knowledge[actor.index()].remove(slot);
                let height = &mut state.public.fireworks[card.color.index()];
                if card.rank == *height + 1 {
                    *height += 1;
                    if card.rank == 5 {
                        state.public.clues = (state.public.clues + 1).min(MAX_CLUES);
                    }
                } else {
                    state.public.discards.push(card);
                    state.public.strikes += 1;
                }
                if state.public.strikes == MAX_STRIKES {
                    state.public.outcome = TeamOutcome::Failed;
                } else if state.public.score() == 25 {
                    state.public.outcome = TeamOutcome::Perfect;
                }
                if state.public.outcome == TeamOutcome::Ongoing {
                    state.draw_for(actor.index());
                }
            }
        }
        state.sync_counts();
        state.end_turn();
        Ok(())
    }
    fn player_result(&self, state: &State, player: PlayerId) -> Result<PlayerResult, Error> {
        if player.index() >= state.hands.len() {
            return Err(Error::InvalidPlayer(player));
        }
        Ok(match state.public.outcome {
            TeamOutcome::Ongoing => PlayerResult::Ongoing,
            TeamOutcome::Perfect => PlayerResult::Win,
            TeamOutcome::Failed => PlayerResult::Loss,
            TeamOutcome::Scored => PlayerResult::Draw,
        })
    }
    fn terminal_value(&self, state: &State, player: PlayerId) -> Result<Option<f64>, Error> {
        if player.index() >= state.hands.len() {
            return Err(Error::InvalidPlayer(player));
        }
        Ok((state.public.outcome != TeamOutcome::Ongoing)
            .then(|| 2.0 * f64::from(state.public.score()) / 25.0 - 1.0))
    }
    fn player_score(&self, state: &State, player: PlayerId) -> Result<f64, Error> {
        if player.index() >= state.hands.len() {
            return Err(Error::InvalidPlayer(player));
        }
        Ok(f64::from(state.public.score()))
    }
    fn outcome_score(&self, state: &State) -> Result<Option<OutcomeScore>, Error> {
        Ok(Some(OutcomeScore {
            scope: ScoreScope::Team,
            values: vec![f64::from(state.public.score())],
            unit: "firework_points",
            maximum: Some(25.0),
        }))
    }
}

mod agent;
mod evaluation;
mod learning;
#[cfg(feature = "replay")]
mod persistence;
mod simulation;
#[cfg(test)]
mod tests;
pub use agent::ClueAwareAgent;
pub use evaluation::HanabiHeuristic;
