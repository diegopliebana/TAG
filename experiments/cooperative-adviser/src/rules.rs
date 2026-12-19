//! Game-specific advice programs. Their only game data is a shared public view.

use crate::{Advice, Game, Result, digest, public_view};
use serde_json::Value;

/// Input to a rule adviser. The projector creates this from facts available to
/// every seat. It is not a full state, a sampled state, or an actor's private
/// observation. Keep its fields private so a rule cannot reach back into state.
pub struct SharedObservation {
    game: Game,
    data: Value,
}

impl SharedObservation {
    pub fn from_thegame(state: &tag_rust::games::thegame::State) -> Result<Self> {
        Ok(Self {
            game: Game::TheGame,
            data: public_view::thegame(state)?,
        })
    }

    pub fn from_hanabi(state: &tag_rust::games::hanabi::State) -> Result<Self> {
        Ok(Self {
            game: Game::Hanabi,
            data: public_view::hanabi(state)?,
        })
    }

    pub fn from_pandemic(state: &tag_rust::games::pandemic::State) -> Result<Self> {
        Ok(Self {
            game: Game::Pandemic,
            data: public_view::pandemic(state)?,
        })
    }

    pub fn game(&self) -> Game {
        self.game
    }
    pub fn data(&self) -> &Value {
        &self.data
    }
}

/// Implement this for another game-specific, deterministic advice program.
/// It sees only the common observation and returns free-form text for all seats.
pub trait AdviceRules {
    fn game(&self) -> Game;
    fn source_id(&self) -> &'static str;
    fn advise(&self, observation: &SharedObservation) -> Result<String>;
}

pub fn generate(rules: &dyn AdviceRules, observation: &SharedObservation) -> Result<Advice> {
    if rules.game() != observation.game() {
        return Err("rule adviser and shared observation name different games".into());
    }
    let text = rules.advise(observation)?;
    if text.trim().is_empty()
        || text.len() > 4096
        || text
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
    {
        return Err("rule adviser returned blank, oversized or invalid text".into());
    }
    Ok(Advice {
        content_digest: digest(text.as_bytes()),
        text,
        source: rules.source_id().to_owned(),
        public_view_version: public_view::VIEW_VERSION,
    })
}

/// Initial examples. Replace or add implementations without changing the
/// coordinator or game rules. Every numeric input comes from the shared view.
pub struct BasicRules(pub Game);

/// Register additional named rule programs here. The selected name is passed
/// at runtime; no game engine or player controller needs to know its type.
pub fn named(game: Game, name: &str) -> Result<Box<dyn AdviceRules>> {
    match name {
        "basic" => Ok(Box::new(BasicRules(game))),
        _ => Err(format!("unknown adviser ruleset {name}").into()),
    }
}

impl AdviceRules for BasicRules {
    fn game(&self) -> Game {
        self.0
    }
    fn source_id(&self) -> &'static str {
        match self.0 {
            Game::TheGame => "rules:thegame-basic-v1",
            Game::Hanabi => "rules:hanabi-basic-v1",
            Game::Pandemic => "rules:pandemic-basic-v1",
        }
    }
    fn advise(&self, observation: &SharedObservation) -> Result<String> {
        let public = observation
            .data()
            .get("public")
            .ok_or("shared view has no public facts")?;
        let text = match self.0 {
            Game::TheGame => {
                let remaining = public
                    .get("draw_count")
                    .and_then(Value::as_u64)
                    .ok_or("missing public draw count")?;
                format!(
                    "The draw pile has {remaining} cards. Coordinate around the public pile tops and preserve useful reverse steps."
                )
            }
            Game::Hanabi => {
                let clues = public
                    .get("clues")
                    .and_then(Value::as_u64)
                    .ok_or("missing public clue count")?;
                format!(
                    "The team has {clues} clue tokens. Use the public clue history and firework progress when discussing safe plays."
                )
            }
            Game::Pandemic => {
                let outbreaks = public
                    .get("outbreaks")
                    .and_then(Value::as_u64)
                    .ok_or("missing public outbreak count")?;
                format!(
                    "The public outbreak count is {outbreaks}. Consider visible disease pressure, cures and available stations together."
                )
            }
        };
        Ok(text)
    }
}
