//! Permitted Pandemic browser view and sampled-world controller registration.
use crate::games::{BrowserGame, BrowserReplay};
use crate::learned::Registry;
use crate::protocol::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tag_rust::agents::{Agent, SampledOslaAgent, SampledOslaSnapshot};
use tag_rust::core::checkpoint::Checkpoint;
use tag_rust::core::random::{AgentRng, AgentRngSnapshot, SimulationRng, SimulationRngSnapshot};
use tag_rust::core::{PlayerId, PlayerResult};
use tag_rust::games::pandemic::{
    Action, CITIES, CITY_COUNT, CITY_GRAPH, HandVisibility, INFECTION_RATE, Observation,
    PandemicForwardModel, PandemicHeuristic, Parameters, State, TeamOutcome,
};
use tag_rust::inference::{LocalMctsModel, ModelError};
use tag_rust::learning::{LearningGame, LearningLimits};
use tag_rust::recording::ControllerSnapshot;
use tag_rust::replay::{PersistenceError, ReplayCodec, RngData, SeatData};
use tag_rust::search::mcts::{MctsAgent, MctsSnapshot, NativeEvaluators, Settings};
use tag_rust::session::Controller;

type Game = PandemicForwardModel;
const GAME_ID: &str = "pandemic";

fn error(value: impl std::fmt::Display) -> ModelError {
    ModelError(value.to_string())
}
fn bridge(value: impl std::fmt::Display) -> BridgeError {
    BridgeError::new("invalid_setup", value.to_string())
}
fn invalid(message: impl std::fmt::Display) -> PersistenceError {
    PersistenceError::Invalid(message.to_string())
}

crate::stochastic::stochastic_controllers!(Observation, Action, PandemicHeuristic);

pub(crate) fn model_parameters(
    model: &tag_rust::inference::LearnedModel,
) -> Result<(Parameters, usize), ModelError> {
    let document = model.as_document();
    let identity = &document["contract"]["identity"];
    if identity["game"] != GAME_ID {
        return Err(error("model is not Pandemic"));
    }
    let players = identity["player_count"]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| (2..=4).contains(n))
        .ok_or_else(|| error("Pandemic model player count must be 2–4"))?;
    let configuration: Vec<(String, String)> =
        serde_json::from_value(identity["configuration"].clone()).map_err(error)?;
    let hands = match configuration.as_slice() {
        [(key, value)] if key == "hands" && value == "open" => HandVisibility::Open,
        [(key, value)] if key == "hands" && value == "closed" => HandVisibility::Closed,
        _ => return Err(error("unsupported Pandemic model hand visibility")),
    };
    let expected: Vec<_> = (0..players).collect();
    let network = model
        .network()
        .ok_or_else(|| error("Pandemic requires a neural model"))?;
    if network.value_players() != Some(expected.as_slice()) {
        return Err(error("Pandemic requires full absolute-seat team values"));
    }
    Ok((
        Parameters {
            hands,
            ..Parameters::default()
        },
        players,
    ))
}

impl BrowserGame for Game {
    type Agent = StochasticAgent;
    const KIND: GameKind = GameKind::Pandemic;
    const HIDDEN_INFORMATION: bool = true;
    fn dimensions(_: &Parameters) -> (usize, usize) {
        (12, 4)
    }
    fn parse_parameters(value: Option<Value>) -> Result<Parameters, BridgeError> {
        crate::seeds::parameters(value)
    }
    fn parameters_view(p: &Parameters) -> Result<Value, BridgeError> {
        Ok(json!({"seed":p.seed.to_string(),"hands":p.hands,"fixed_roles":p.fixed_roles}))
    }
    fn validate_seats(
        parameters: &Parameters,
        seats: &[SeatSetup],
        models: &Registry,
    ) -> Result<(), BridgeError> {
        if !(2..=4).contains(&seats.len()) {
            return Err(BridgeError::new(
                "invalid_setup",
                "Pandemic requires 2–4 players",
            ));
        }
        if seats.iter().any(|seat| {
            !matches!(
                seat,
                SeatSetup::Human
                    | SeatSetup::Random { .. }
                    | SeatSetup::SampledOsla { .. }
                    | SeatSetup::Osla { .. }
                    | SeatSetup::Mcts { .. }
                    | SeatSetup::NeuralMcts { .. }
            )
        }) {
            return Err(BridgeError::new(
                "invalid_setup",
                "Pandemic supports Human, Random, sampled OSLA, MCTS and Neural MCTS controllers",
            ));
        }
        for seat in seats {
            if let SeatSetup::NeuralMcts { model_id, .. } = seat {
                let model = models
                    .get(model_id)
                    .ok_or_else(|| bridge("missing model"))?;
                let (_, players) = model_parameters(model).map_err(bridge)?;
                if players != seats.len() {
                    return Err(bridge("model player count differs from game seats"));
                }
                model
                    .validate_spec(
                        &Self
                            .learning_spec_for_players(
                                parameters,
                                players,
                                LearningLimits::default(),
                            )
                            .map_err(bridge)?,
                    )
                    .map_err(bridge)?;
            }
        }
        Ok(())
    }
    fn controller(setup: SeatSetup) -> Result<Controller<StochasticAgent>, BridgeError> {
        controller(setup, &Registry::new())
    }
    fn controller_with_models(
        _: &Self,
        parameters: &Parameters,
        setup: SeatSetup,
        models: &Registry,
    ) -> Result<Controller<StochasticAgent>, BridgeError> {
        if let SeatSetup::NeuralMcts { model_id, .. } = &setup {
            let model = models
                .get(model_id)
                .ok_or_else(|| bridge("missing model"))?;
            let (_, players) = model_parameters(model).map_err(bridge)?;
            model
                .validate_spec(
                    &Self
                        .learning_spec_for_players(parameters, players, LearningLimits::default())
                        .map_err(bridge)?,
                )
                .map_err(bridge)?;
        }
        controller(setup, models)
    }
    fn settings(agent: &StochasticAgent) -> SeatSetup {
        serde_json::from_value(agent.saved.setup.clone()).expect("validated setup")
    }
    fn player_values(
        o: &Observation,
        player: PlayerId,
    ) -> Result<(PlayerResult, f64), tag_rust::games::pandemic::Error> {
        if player.index() >= o.public.roles.len() {
            return Err(tag_rust::games::pandemic::Error::InvalidPlayer(player));
        }
        Ok((
            match o.public.outcome {
                TeamOutcome::Ongoing => PlayerResult::Ongoing,
                TeamOutcome::Won => PlayerResult::Win,
                TeamOutcome::Lost(_) => PlayerResult::Loss,
            },
            0.0,
        ))
    }
    fn board(o: &Observation) -> BoardView {
        let p = &o.public;
        BoardView {
            pandemic: Some(json!({
                "cities": (0..CITY_COUNT).map(|i| json!({
                    "name":CITIES[i].name,"disease":CITIES[i].disease,
                    "neighbors":CITY_GRAPH.neighbors(i),"cubes":p.cubes[i],"station":p.stations[i]
                })).collect::<Vec<_>>(),
                "roles":p.roles,"locations":p.locations,"cube_supply":p.cube_supply,
                "cured":p.cured,"eradicated":p.eradicated,"outbreaks":p.outbreaks,
                "infection_rate_index":p.infection_rate_index,
                "infection_rate":INFECTION_RATE[p.infection_rate_index as usize],
                "infection_rate_track":INFECTION_RATE,
                "player_deck_count":p.player_deck_count,"infection_deck_count":p.infection_deck_count,
                "hand_counts":p.hand_counts,"player_discard":p.player_discard,
                "infection_discard":p.infection_discard,"last_infections":p.last_infections,
                "removed_infections":p.removed_infections,
                "active_player":p.active_player.index(),"actions_used":p.actions_used,
                "turn_number":p.turn_number,"outcome":p.outcome,"phase":o.phase,
                "visible_hands":o.visible_hands,"contingency":o.contingency,
                "hands_visibility":p.hands_visibility,"observer":o.observer.index(),
                "public_only":false
            })),
            cantstop: None,
            loveletter: None,
            sushigo: None,
            thegame: None,
            hanabi: None,
            width: 12,
            height: 4,
            cells: Vec::new(),
            current_player: p.active_player.index(),
            counters: [
                usize::from(p.outbreaks),
                p.turn_number as usize,
                p.cured.iter().filter(|&&c| c).count(),
                usize::from(p.actions_used),
            ],
            outcome: match p.outcome {
                TeamOutcome::Ongoing => BoardOutcome::Ongoing,
                TeamOutcome::Won => BoardOutcome::SharedWin((0..p.roles.len()).collect()),
                TeamOutcome::Lost(_) => BoardOutcome::TeamLoss,
            },
            winning_cells: Vec::new(),
        }
    }
    fn display_board(state: &State, o: &Observation, reveal: bool, public_only: bool) -> BoardView {
        let mut board = Self::board(o);
        let data = board.pandemic.as_mut().expect("Pandemic data");
        if public_only {
            if o.public.hands_visibility == HandVisibility::Closed {
                data["visible_hands"] = json!(vec![Option::<Vec<u8>>::None; o.public.roles.len()]);
            }
            data["phase"] = match &o.phase {
                tag_rust::games::pandemic::ObservedPhase::Forecast { owner, .. } => {
                    json!({"Forecast":{"owner":owner,"remaining":[]}})
                }
                other => json!(other),
            };
            data["public_only"] = json!(true);
        }
        if reveal {
            data["privileged_hands"] = json!(
                (0..o.public.roles.len())
                    .map(|seat| state.privileged_hand(PlayerId::new(seat)).expect("seat"))
                    .collect::<Vec<_>>()
            );
            data["privileged_player_deck"] = json!(state.privileged_player_deck());
            data["privileged_infection_deck"] = json!(state.privileged_infection_deck());
        }
        board
    }
}

impl BrowserReplay for Game {
    fn codec(models: &Registry) -> impl ReplayCodec<StochasticAgent> {
        Codec(models)
    }
    fn validate_models(
        &self,
        parameters: &Parameters,
        models: &Registry,
        text: &str,
    ) -> Result<(), BridgeError> {
        let file: Value = serde_json::from_str(text).map_err(bridge)?;
        let players = file["initial_state"]["public"]["roles"]
            .as_array()
            .map(Vec::len)
            .filter(|n| (2..=4).contains(n))
            .ok_or_else(|| bridge("missing or invalid Pandemic root players"))?;
        for id in crate::learned::references(text)? {
            let model = models
                .get(&id)
                .ok_or_else(|| bridge("missing referenced model"))?;
            let (_, count) = model_parameters(model).map_err(bridge)?;
            if count != players {
                return Err(bridge("replay model player count differs from root"));
            }
            model
                .validate_spec(
                    &self
                        .learning_spec_for_players(parameters, players, LearningLimits::default())
                        .map_err(bridge)?,
                )
                .map_err(bridge)?;
        }
        Ok(())
    }
    fn prediction(
        &self,
        state: &State,
        parameters: &Parameters,
        model: &tag_rust::inference::LearnedModel,
        observer: usize,
    ) -> Result<Value, BridgeError> {
        crate::learned::prediction(self, state, parameters, model, observer)
    }
}
