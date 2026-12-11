//! Hanabi browser projection and exact sequential session integration.
use crate::games::{BrowserGame, BrowserReplay};
use crate::learned::Registry;
use crate::protocol::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tag_rust::agents::{Agent, SampledOslaAgent, SampledOslaSnapshot};
use tag_rust::core::checkpoint::Checkpoint;
use tag_rust::core::random::{AgentRng, AgentRngSnapshot, SimulationRng, SimulationRngSnapshot};
use tag_rust::core::{PlayerId, PlayerResult};
use tag_rust::games::hanabi::{
    Action, ClueAwareAgent, HanabiForwardModel, HanabiHeuristic, Observation, Parameters, State,
    TeamOutcome,
};
use tag_rust::inference::{LocalMctsModel, ModelError};
use tag_rust::recording::ControllerSnapshot;
use tag_rust::replay::{PersistenceError, ReplayCodec, RngData, SeatData};
use tag_rust::search::mcts::{MctsAgent, MctsSnapshot, NativeEvaluators, Settings};
use tag_rust::session::Controller;

type Game = HanabiForwardModel;
const GAME_ID: &str = "hanabi";
fn error(value: impl std::fmt::Display) -> ModelError {
    ModelError(value.to_string())
}
fn bridge(value: impl std::fmt::Display) -> BridgeError {
    BridgeError::new("invalid_setup", value.to_string())
}
fn invalid(message: impl std::fmt::Display) -> PersistenceError {
    PersistenceError::Invalid(message.to_string())
}
fn model_parameters(
    _: &tag_rust::inference::LearnedModel,
) -> Result<(Parameters, usize), ModelError> {
    Err(error("Hanabi has no browser neural model"))
}
fn clue_aware_choice(
    rng: &mut AgentRng,
    g: &Game,
    actor: PlayerId,
    o: &Observation,
    actions: &[Action],
) -> Result<usize, ModelError> {
    let mut agent = ClueAwareAgent::from_snapshot(&rng.snapshot()).map_err(error)?;
    let choice = agent.choose(g, actor, o, actions).map_err(error)?;
    *rng = AgentRng::from_snapshot(&agent.snapshot()).map_err(error)?;
    Ok(choice)
}
fn no_neural(
    _: &LocalMctsModel,
    _: &mut tag_rust::search::mcts::EvaluatorRegistry<Game>,
    _: PlayerId,
) -> Result<(), ModelError> {
    Err(error("Hanabi has no browser neural model"))
}
crate::stochastic::stochastic_controllers!(
    Observation,
    Action,
    HanabiHeuristic,
    clue_aware_choice,
    no_neural
);

impl BrowserGame for Game {
    type Agent = StochasticAgent;
    const KIND: GameKind = GameKind::Hanabi;
    const HIDDEN_INFORMATION: bool = true;
    fn dimensions(_: &Parameters) -> (usize, usize) {
        (5, 1)
    }
    fn parse_parameters(value: Option<Value>) -> Result<Parameters, BridgeError> {
        crate::seeds::parameters(value)
    }
    fn parameters_view(p: &Parameters) -> Result<Value, BridgeError> {
        Ok(json!({"seed":p.seed.to_string(),"first_player":p.first_player.index()}))
    }
    fn validate_seats(
        _: &Parameters,
        seats: &[SeatSetup],
        _: &Registry,
    ) -> Result<(), BridgeError> {
        if !(2..=5).contains(&seats.len()) {
            return Err(bridge("Hanabi requires 2–5 seats"));
        }
        if seats.iter().any(|s| {
            !matches!(
                s,
                SeatSetup::Human
                    | SeatSetup::Random { .. }
                    | SeatSetup::HanabiClueAware { .. }
                    | SeatSetup::Mcts { .. }
            )
        }) {
            return Err(bridge(
                "Hanabi supports Human, Random, clue-aware and native MCTS seats",
            ));
        }
        Ok(())
    }
    fn controller(setup: SeatSetup) -> Result<Controller<StochasticAgent>, BridgeError> {
        controller(setup, &Registry::new())
    }
    fn settings(agent: &StochasticAgent) -> SeatSetup {
        serde_json::from_value(agent.saved.setup.clone()).expect("validated setup")
    }
    fn player_values(
        o: &Observation,
        player: PlayerId,
    ) -> Result<(PlayerResult, f64), tag_rust::games::hanabi::Error> {
        if player.index() >= o.public.hand_counts.len() {
            return Err(tag_rust::games::hanabi::Error::InvalidPlayer(player));
        }
        let result = match o.public.outcome {
            TeamOutcome::Ongoing => PlayerResult::Ongoing,
            TeamOutcome::Perfect => PlayerResult::Win,
            TeamOutcome::Failed => PlayerResult::Loss,
            TeamOutcome::Scored => PlayerResult::Draw,
        };
        Ok((result, f64::from(o.public.score())))
    }
    fn observation_score(o: &Observation) -> Option<tag_rust::core::OutcomeScore> {
        Some(tag_rust::core::OutcomeScore {
            scope: tag_rust::core::ScoreScope::Team,
            values: vec![f64::from(o.public.score())],
            unit: "firework_points",
            maximum: Some(25.),
        })
    }
    fn board(o: &Observation) -> BoardView {
        let p = &o.public;
        BoardView {
            cantstop: None,
            loveletter: None,
            sushigo: None,
            thegame: None,
            pandemic: None,
            hanabi: Some(
                json!({"fireworks":p.fireworks,"discards":p.discards,"clues":p.clues,
                "strikes":p.strikes,"draw_count":p.draw_count,"hand_counts":p.hand_counts,
                "final_turns_remaining":p.final_turns_remaining,"turns_completed":p.turns_completed,
                "outcome":p.outcome,"active_player":p.active_player.index(),"clue_history":p.clue_history,
                "hands":o.hands,"knowledge":o.hand_knowledge,"observer":o.observer.index(),"public_only":false}),
            ),
            width: 5,
            height: 1,
            cells: Vec::new(),
            current_player: p.active_player.index(),
            counters: [
                p.turns_completed,
                usize::from(p.clues),
                usize::from(p.strikes),
                usize::from(p.score()),
            ],
            outcome: match p.outcome {
                TeamOutcome::Ongoing => BoardOutcome::Ongoing,
                TeamOutcome::Perfect => BoardOutcome::SharedWin((0..p.hand_counts.len()).collect()),
                TeamOutcome::Failed => BoardOutcome::TeamLoss,
                TeamOutcome::Scored => BoardOutcome::Draw,
            },
            winning_cells: Vec::new(),
        }
    }
    fn display_board(state: &State, o: &Observation, reveal: bool, public_only: bool) -> BoardView {
        let mut board = Self::board(o);
        let data = board.hanabi.as_mut().expect("Hanabi board");
        if public_only {
            data["hands"] = json!(
                state
                    .public
                    .hand_counts
                    .iter()
                    .map(|&count| vec![Option::<u8>::None; count])
                    .collect::<Vec<_>>()
            );
            data["public_only"] = json!(true);
        }
        if reveal {
            data["privileged_hands"] = json!(
                (0..state.public.hand_counts.len())
                    .map(|seat| state
                        .privileged_hand(PlayerId::new(seat))
                        .expect("valid seat"))
                    .collect::<Vec<_>>()
            );
            data["privileged_deck"] = json!(state.privileged_deck());
        }
        board
    }
}
impl BrowserReplay for Game {
    fn codec(models: &Registry) -> impl ReplayCodec<StochasticAgent> {
        Codec(models)
    }
    fn validate_models(&self, _: &Parameters, _: &Registry, text: &str) -> Result<(), BridgeError> {
        if !crate::learned::references(text)?.is_empty() {
            return Err(bridge("Hanabi has no browser neural model"));
        }
        Ok(())
    }
    fn prediction(
        &self,
        _: &State,
        _: &Parameters,
        _: &tag_rust::inference::LearnedModel,
        _: usize,
    ) -> Result<Value, BridgeError> {
        Err(bridge("Hanabi has no browser neural prediction"))
    }
}
