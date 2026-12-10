//! Pandemic base game. Rules by Matt Leacock, published by Z-Man Games.
//! Rulebook: <https://cdn.svc.asmodee.net/production-zman/uploads/2024/09/Pandemic_Rulebook.pdf>.
//! City and card catalog adapted from public TAG revision
//! d65ad79f04992e238663c37c812dc2c5f6ce7ff2; rule differences are
//! recorded in `docs/milestones/m14/stage1-review.md`.

use crate::core::checkpoint::Checkpoint;
use crate::core::random::{ChanceRng, ChanceRngSnapshot, SimulationRng};
use crate::core::simulation::SimulationModel;
use crate::core::{Decision, ForwardModel, PlayerId, PlayerResult};
use std::collections::VecDeque;

mod data;
#[cfg(feature = "replay")]
mod persistence;
#[cfg(feature = "replay")]
pub use persistence::ReplayEvaluator;
mod evaluation;
mod rules;
mod simulation;
pub use evaluation::PandemicHeuristic;
mod learning;
pub use data::{CITIES, CITY_GRAPH};

pub const CITY_COUNT: usize = 48;
pub const DISEASE_COUNT: usize = 4;
pub const EPIDEMIC_COUNT: usize = 4;
pub const INFECTION_RATE: [u8; 7] = [2, 2, 2, 3, 3, 4, 4];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(
    any(feature = "replay", feature = "mcts-json"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum Disease {
    Blue,
    Yellow,
    Black,
    Red,
}
impl Disease {
    pub const ALL: [Self; 4] = [Self::Blue, Self::Yellow, Self::Black, Self::Red];
    pub const fn index(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CityDef {
    pub name: &'static str,
    pub disease: Disease,
    pub population: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(
    any(feature = "replay", feature = "mcts-json"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum Role {
    ContingencyPlanner,
    Dispatcher,
    Medic,
    OperationsExpert,
    QuarantineSpecialist,
    Researcher,
    Scientist,
}
impl Role {
    pub const ALL: [Self; 7] = [
        Self::ContingencyPlanner,
        Self::Dispatcher,
        Self::Medic,
        Self::OperationsExpert,
        Self::QuarantineSpecialist,
        Self::Researcher,
        Self::Scientist,
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(
    any(feature = "replay", feature = "mcts-json"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum Event {
    Airlift,
    GovernmentGrant,
    OneQuietNight,
    Forecast,
    ResilientPopulation,
}
impl Event {
    pub const ALL: [Self; 5] = [
        Self::Airlift,
        Self::GovernmentGrant,
        Self::OneQuietNight,
        Self::Forecast,
        Self::ResilientPopulation,
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(
    any(feature = "replay", feature = "mcts-json"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum Card {
    City(u8),
    Event(Event),
    Epidemic,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "replay", feature = "mcts-json"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum HandVisibility {
    #[default]
    Open,
    Closed,
}

/// A resolved seed is supplied by the calling runner. Four Epidemic cards are
/// fixed in this stage; closed hands are an explicit research variant.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    any(feature = "replay", feature = "mcts-json"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "replay", feature = "mcts-json"),
    serde(default, deny_unknown_fields)
)]
pub struct Parameters {
    pub seed: u64,
    pub hands: HandVisibility,
    pub fixed_roles: Option<Vec<Role>>,
}
impl Default for Parameters {
    fn default() -> Self {
        Self {
            seed: 0,
            hands: HandVisibility::Open,
            fixed_roles: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    any(feature = "replay", feature = "mcts-json"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum MoveKind {
    Drive,
    DirectFlight,
    CharterFlight,
    ShuttleFlight,
    OperationsFlight,
    DispatcherGather,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    any(feature = "replay", feature = "mcts-json"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum EventSource {
    Hand,
    Contingency,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    any(feature = "replay", feature = "mcts-json"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum EventTarget {
    Airlift { pawn: PlayerId, city: u8 },
    GovernmentGrant { city: u8, replace: Option<u8> },
    QuietNight,
    Forecast,
    ResilientPopulation { city: u8 },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(
    any(feature = "replay", feature = "mcts-json"),
    derive(serde::Serialize, serde::Deserialize)
)]
pub enum Action {
    Move {
        pawn: PlayerId,
        kind: MoveKind,
        city: u8,
        card: Option<u8>,
    },
    BuildStation {
        city: u8,
        replace: Option<u8>,
    },
    Treat {
        disease: Disease,
    },
    Share {
        from: PlayerId,
        to: PlayerId,
        card: Option<u8>,
    },
    Cure {
        disease: Disease,
        cards: Vec<u8>,
    },
    TakeEvent {
        event: Event,
    },
    PlayEvent {
        event: Event,
        target: EventTarget,
        source: EventSource,
    },
    ForecastChoose {
        index: u8,
    },
    AcceptShare {
        card: u8,
    },
    AcceptMove,
    Decline,
    Discard {
        card: Card,
    },
    EndActions,
    Pass,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
pub enum Phase {
    Main,
    Window {
        next_seat: usize,
        resume: Box<Phase>,
    },
    Consent {
        target: PlayerId,
        request: Box<Action>,
        resume: Box<Phase>,
    },
    Forecast {
        owner: PlayerId,
        remaining: Vec<u8>,
        arranged: Vec<u8>,
        resume: Box<Phase>,
    },
    Draw {
        pending: VecDeque<Card>,
    },
    Intensify {
        pending: VecDeque<Card>,
    },
    Infect {
        remaining: u8,
    },
    Discard {
        owner: PlayerId,
        resume: Box<Phase>,
    },
    Finished,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
pub enum ObservedPhase {
    Main,
    Window {
        seat: PlayerId,
    },
    Consent {
        target: PlayerId,
        request: Box<Action>,
    },
    Forecast {
        owner: PlayerId,
        remaining: Vec<u8>,
        arranged: Vec<u8>,
    },
    Discard {
        owner: PlayerId,
        resume_infection: Option<u8>,
    },
    Finished,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
pub enum TeamOutcome {
    Ongoing,
    Won,
    Lost(LossReason),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
pub enum LossReason {
    Outbreaks,
    Cubes,
    PlayerDeck,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
pub struct PublicState {
    pub hands_visibility: HandVisibility,
    pub roles: Vec<Role>,
    pub locations: Vec<u8>,
    #[cfg_attr(feature = "replay", serde(with = "persistence::array_48"))]
    pub cubes: [[u8; 4]; CITY_COUNT],
    pub cube_supply: [u8; 4],
    #[cfg_attr(feature = "replay", serde(with = "persistence::array_48"))]
    pub stations: [bool; CITY_COUNT],
    pub cured: [bool; 4],
    pub eradicated: [bool; 4],
    pub outbreaks: u8,
    pub infection_rate_index: u8,
    pub player_deck_count: usize,
    pub infection_deck_count: usize,
    pub hand_counts: Vec<usize>,
    pub player_discard: Vec<Card>,
    pub infection_discard: Vec<u8>,
    pub last_infections: Vec<InfectionReport>,
    pub removed_infections: Vec<u8>,
    pub active_player: PlayerId,
    pub actions_used: u8,
    pub turn_number: u32,
    pub outcome: TeamOutcome,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
pub struct InfectionReport {
    pub city: u8,
    pub epidemic: bool,
    pub source_before: u8,
    pub cubes_added: Vec<CubePlacement>,
    pub outbreaks: u8,
    pub outbreak_total: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "replay", derive(serde::Serialize, serde::Deserialize))]
pub struct CubePlacement {
    pub city: u8,
    pub disease: Disease,
    pub count: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct State {
    pub public: PublicState,
    hands: Vec<Vec<Card>>,
    player_deck: VecDeque<Card>,
    infection_deck: VecDeque<u8>,
    contingency: Vec<Option<Event>>,
    removed_events: Vec<Event>,
    forecast_known: Vec<Vec<u8>>,
    phase: Phase,
    quiet_night_turn: Option<u32>,
    operations_flight_used: bool,
    random: ChanceRng,
}
impl State {
    pub fn phase(&self) -> &Phase {
        &self.phase
    }
    pub fn privileged_hand(&self, player: PlayerId) -> Option<&[Card]> {
        self.hands.get(player.index()).map(Vec::as_slice)
    }
    pub fn privileged_player_deck(&self) -> Vec<Card> {
        self.player_deck.iter().copied().collect()
    }
    pub fn privileged_infection_deck(&self) -> Vec<u8> {
        self.infection_deck.iter().copied().collect()
    }
    pub fn chance_snapshot(&self) -> ChanceRngSnapshot {
        self.random.snapshot()
    }
    pub fn contingency_event(&self, player: PlayerId) -> Option<Event> {
        self.contingency.get(player.index()).copied().flatten()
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
    pub visible_hands: Vec<Option<Vec<Card>>>,
    pub contingency: Vec<Option<Event>>,
    /// Events played from the Contingency Planner slot are publicly removed.
    pub removed_events: Vec<Event>,
    /// Ordered Infection cards this observer has retained from a completed Forecast.
    pub known_infection_top: Vec<u8>,
    pub operations_flight_used: bool,
    /// Publicly announced One Quiet Night target, if it has not resolved yet.
    pub quiet_night_turn: Option<u32>,
    pub phase: ObservedPhase,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedPlayers(usize),
    InvalidPlayer(PlayerId),
    InvalidRoles,
    WrongPlayer {
        expected: PlayerId,
        actual: PlayerId,
    },
    IllegalAction,
    InvalidObservation,
    Finished,
    Internal(&'static str),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}

#[derive(Clone, Copy, Debug, Default)]
pub struct PandemicForwardModel;

impl ForwardModel for PandemicForwardModel {
    type State = State;
    type Action = Action;
    type Observation = Observation;
    type Parameters = Parameters;
    type Error = Error;
    fn init_state(&self, parameters: &Parameters, players: usize) -> Result<State, Error> {
        rules::initialize(parameters, players)
    }
    fn player_count(&self, state: &State) -> usize {
        state.hands.len()
    }
    fn next_player(&self, state: &State) -> Decision {
        rules::decision(state)
    }
    fn observe(&self, state: &State, observer: PlayerId) -> Result<Observation, Error> {
        rules::observe(state, observer)
    }
    fn offered_actions(&self, observation: &Observation) -> Vec<Action> {
        rules::actions(observation)
    }
    fn available_actions(&self, state: &State, actor: PlayerId) -> Result<Vec<Action>, Error> {
        if actor.index() >= state.hands.len() {
            return Err(Error::InvalidPlayer(actor));
        }
        if state.public.outcome != TeamOutcome::Ongoing {
            return Ok(Vec::new());
        }
        let expected = match rules::decision(state) {
            Decision::Player(p) => p,
            Decision::Finished => return Ok(Vec::new()),
        };
        if expected != actor {
            return Err(Error::WrongPlayer {
                expected,
                actual: actor,
            });
        }
        Ok(rules::actions(&rules::observe(state, actor)?))
    }
    fn next(&self, state: &mut State, actor: PlayerId, action: &Action) -> Result<(), Error> {
        if state.public.outcome != TeamOutcome::Ongoing {
            return Err(Error::Finished);
        }
        if !self.available_actions(state, actor)?.contains(action) {
            return Err(Error::IllegalAction);
        }
        rules::apply(state, actor, action)
    }
    fn player_result(&self, state: &State, player: PlayerId) -> Result<PlayerResult, Error> {
        if player.index() >= state.hands.len() {
            return Err(Error::InvalidPlayer(player));
        }
        Ok(match state.public.outcome {
            TeamOutcome::Ongoing => PlayerResult::Ongoing,
            TeamOutcome::Won => PlayerResult::Win,
            TeamOutcome::Lost(_) => PlayerResult::Loss,
        })
    }
    fn player_score(&self, state: &State, player: PlayerId) -> Result<f64, Error> {
        Ok(match self.player_result(state, player)? {
            PlayerResult::Win => 1.0,
            PlayerResult::Loss => -1.0,
            _ => 0.0,
        })
    }
}
