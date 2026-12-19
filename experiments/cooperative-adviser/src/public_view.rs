//! Common-public adviser inputs. Build from permitted observations and never
//! serialize a full state, private hand, or private Forecast preview.

use crate::Result;
use serde_json::{Value, json};
use tag_rust::core::{ForwardModel, PlayerId};
use tag_rust::games::{hanabi, pandemic, thegame};

/// Version 2 extends Stage 1's public-state-only projection. A request using
/// this version carries the same value for every seat at the same position.
pub const VIEW_VERSION: u32 = 2;

pub fn thegame(state: &thegame::State) -> Result<Value> {
    let model = thegame::TheGameForwardModel;
    let observation = model.observe(state, PlayerId::new(0))?;
    Ok(json!({
        "version": VIEW_VERSION,
        "game": "thegame",
        "public": observation.public,
    }))
}

pub fn hanabi(state: &hanabi::State) -> Result<Value> {
    let model = hanabi::HanabiForwardModel;
    let observation = model.observe(state, PlayerId::new(0))?;
    hanabi_observation(&observation)
}

pub fn hanabi_observation(observation: &hanabi::Observation) -> Result<Value> {
    Ok(json!({
        "version": VIEW_VERSION,
        "game": "hanabi",
        "public": observation.public,
        // The clue masks are identical in every seat's observation. Card faces
        // are absent because each holder cannot see their own hand.
        "hand_knowledge": observation.hand_knowledge,
    }))
}

pub fn pandemic(state: &pandemic::State) -> Result<Value> {
    let model = pandemic::PandemicForwardModel;
    let observation = model.observe(state, PlayerId::new(0))?;
    pandemic_observation(&observation)
}

pub fn pandemic_observation(observation: &pandemic::Observation) -> Result<Value> {
    let phase = match &observation.phase {
        pandemic::ObservedPhase::Forecast { owner, .. } => {
            // Only the owner sees remaining/arranged preview cards.
            json!({"Forecast": {"owner": owner}})
        }
        phase => serde_json::to_value(phase)?,
    };
    let hands = if observation.public.hands_visibility == pandemic::HandVisibility::Open {
        serde_json::to_value(&observation.visible_hands)?
    } else {
        Value::Null
    };
    Ok(json!({
        "version": VIEW_VERSION,
        "game": "pandemic",
        "public": observation.public,
        "open_hands": hands,
        "contingency": observation.contingency,
        "removed_events": observation.removed_events,
        "operations_flight_used": observation.operations_flight_used,
        "quiet_night_turn": observation.quiet_night_turn,
        "phase": phase,
        // known_infection_top is seat-specific and deliberately absent.
    }))
}
