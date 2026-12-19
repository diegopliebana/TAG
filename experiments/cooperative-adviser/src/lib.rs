//! Optional, game-independent advice delivery around ordinary native matches.
//! The first provider reads fixed text; no game rule or MCTS value uses that text.

pub mod consumer;
pub mod local_model;
pub mod public_view;
pub mod rules;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::error::Error;
use std::path::{Path, PathBuf};
use tag_rust::agents::Agent;
use tag_rust::core::checkpoint::Checkpoint;
use tag_rust::core::random::AgentRng;
use tag_rust::core::{ForwardModel, PlayerId, PlayerResult};
use tag_rust::replay::PersistableGame;
use tag_rust::runner::run_game_observed;

pub type Result<T> = std::result::Result<T, Box<dyn Error>>;
const MAX_ADVICE_BYTES: usize = 4096;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Game {
    #[serde(rename = "thegame")]
    TheGame,
    Hanabi,
    Pandemic,
}
impl Game {
    pub fn id(self) -> &'static str {
        match self {
            Self::TheGame => "thegame",
            Self::Hanabi => "hanabi",
            Self::Pandemic => "pandemic",
        }
    }
    pub fn file_name(self) -> &'static str {
        match self {
            Self::TheGame => "thegame.txt",
            Self::Hanabi => "hanabi.txt",
            Self::Pandemic => "pandemic.txt",
        }
    }
    pub fn default_advice_path(self) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("advice")
            .join(self.file_name())
    }
    pub fn rules_version(self) -> u32 {
        match self {
            Self::TheGame => {
                <tag_rust::games::thegame::TheGameForwardModel as PersistableGame>::RULES_VERSION
            }
            Self::Hanabi => {
                <tag_rust::games::hanabi::HanabiForwardModel as PersistableGame>::RULES_VERSION
            }
            Self::Pandemic => {
                <tag_rust::games::pandemic::PandemicForwardModel as PersistableGame>::RULES_VERSION
            }
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct MatchSettings {
    pub game: Game,
    pub players: usize,
    pub seed: u64,
    /// Applies to Pandemic; other games leave it false.
    pub closed_hands: bool,
}

/// A fixed text source is loaded before play. `off` is represented by None.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Advice {
    pub text: String,
    pub source: String,
    pub content_digest: String,
    pub public_view_version: u32,
}
impl Advice {
    pub fn from_text(text: String, source: String) -> Result<Self> {
        if text.is_empty()
            || text.len() > MAX_ADVICE_BYTES
            || text.trim().is_empty()
            || text
                .chars()
                .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
        {
            return Err("advice must contain 1..=4096 UTF-8 bytes of nonblank text without unsupported control characters".into());
        }
        Ok(Self {
            content_digest: digest(text.as_bytes()),
            text,
            source,
            public_view_version: public_view::VIEW_VERSION,
        })
    }
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        if bytes.is_empty() || bytes.len() > MAX_ADVICE_BYTES {
            return Err(format!("advice file must contain 1..={MAX_ADVICE_BYTES} bytes").into());
        }
        let text = String::from_utf8(bytes)?;
        if text.trim().is_empty()
            || text
                .chars()
                .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
        {
            return Err("advice file is blank or contains unsupported control characters".into());
        }
        Self::from_text(text, path.display().to_string())
    }
    pub fn from_recorded(event: &AdviceEvent) -> Self {
        Self {
            text: event.text.clone(),
            source: event.source.clone(),
            content_digest: event.content_digest.clone(),
            public_view_version: event.public_view_version,
        }
    }
}

/// Stable FNV-1a identifier for detecting changed content, not a security hash.
pub fn digest(bytes: &[u8]) -> String {
    let mut value = 0xcbf29ce484222325_u64;
    for byte in bytes {
        value ^= u64::from(*byte);
        value = value.wrapping_mul(0x100000001b3);
    }
    format!("fnv1a64:{value:016x}")
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct AdviceEvent {
    pub after_game_actions: usize,
    pub public_view_version: u32,
    pub recipients: Vec<usize>,
    pub source: String,
    pub content_digest: String,
    pub text: String,
    pub public_view: Value,
    pub public_view_digest: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct MoveEvent {
    pub actor: usize,
    pub action: Value,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct Trace {
    pub schema_version: u32,
    pub rules_version: u32,
    pub settings: MatchSettings,
    pub agent_seeds: Vec<u64>,
    pub advice: Option<AdviceEvent>,
    pub moves: Vec<MoveEvent>,
    pub results: Vec<PlayerResult>,
    pub score: Option<Value>,
    pub chance_rng_after: String,
    pub agent_rng_after: Vec<String>,
}
impl Trace {
    pub fn write(&self, path: &Path) -> Result<()> {
        std::fs::write(path, serde_json::to_vec_pretty(self)?)?;
        Ok(())
    }
    pub fn read(path: &Path) -> Result<Self> {
        let trace: Self = serde_json::from_slice(&std::fs::read(path)?)?;
        if trace.schema_version != 1 {
            return Err(
                format!("unsupported advice trace version {}", trace.schema_version).into(),
            );
        }
        if trace.rules_version != trace.settings.game.rules_version() {
            return Err("advice trace rules version differs from the current game".into());
        }
        if trace.advice.as_ref().is_some_and(|event| {
            !matches!(event.public_view_version, 1 | public_view::VIEW_VERSION)
        }) {
            return Err("unsupported adviser public view version".into());
        }
        if let Some(event) = &trace.advice
            && (event.content_digest != digest(event.text.as_bytes())
                || event.public_view_digest != digest(&serde_json::to_vec(&event.public_view)?))
        {
            return Err("advice trace digest mismatch".into());
        }
        Ok(trace)
    }
}

/// A delivery-only adapter. It forwards each ordinary action choice unchanged.
pub struct AdviceRecipient<'a, A> {
    inner: &'a mut A,
    text: &'a str,
}
impl<'a, A> AdviceRecipient<'a, A> {
    pub fn new(inner: &'a mut A, text: &'a str) -> Self {
        Self { inner, text }
    }
    pub fn received_text(&self) -> &str {
        self.text
    }
}
impl<F: ForwardModel, A: Agent<F>> Agent<F> for AdviceRecipient<'_, A> {
    type Error = A::Error;
    fn rng(&self) -> &AgentRng {
        self.inner.rng()
    }
    fn rng_mut(&mut self) -> &mut AgentRng {
        self.inner.rng_mut()
    }
    fn choose(
        &mut self,
        model: &F,
        actor: PlayerId,
        observation: &F::Observation,
        actions: &[F::Action],
    ) -> std::result::Result<usize, Self::Error> {
        self.inner.choose(model, actor, observation, actions)
    }
    fn choose_async<'b>(
        &'b mut self,
        model: &'b F,
        actor: PlayerId,
        observation: &'b F::Observation,
        actions: &'b [F::Action],
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = std::result::Result<usize, Self::Error>> + 'b>,
    > {
        self.inner.choose_async(model, actor, observation, actions)
    }
}

/// Execute through the existing native runner. The disabled branch does not
/// build a public view or wrap agents, and never reads an advice file.
pub struct RunOptions<'a> {
    pub settings: MatchSettings,
    pub agent_seeds: Vec<u64>,
    pub advice: Option<&'a Advice>,
}

pub fn run_match<F, A, V, C>(
    model: &F,
    state: &mut F::State,
    agents: &mut [A],
    options: RunOptions<'_>,
    public_view: V,
    chance_rng: C,
) -> Result<Trace>
where
    F: PersistableGame,
    F::Action: Serialize,
    F::Error: Error + 'static,
    A: Agent<F>,
    A::Error: Error + 'static,
    V: Fn(&F::State) -> Result<Value>,
    C: Fn(&F::State) -> String,
{
    let RunOptions {
        settings,
        agent_seeds,
        advice,
    } = options;
    if F::GAME_ID != settings.game.id() {
        return Err("match settings name a different game model".into());
    }
    if model.player_count(state) != settings.players
        || agents.len() != settings.players
        || agent_seeds.len() != settings.players
    {
        return Err("state, agent or seed count differs from configured player count".into());
    }
    if agents
        .iter()
        .zip(&agent_seeds)
        .any(|(agent, seed)| agent.rng().initial_seed() != *seed)
    {
        return Err("reported agent seeds differ from the live controllers".into());
    }
    if advice.is_some_and(|advice| advice.content_digest != digest(advice.text.as_bytes())) {
        return Err("advice text identifier does not match its content".into());
    }
    if advice
        .is_some_and(|advice| !matches!(advice.public_view_version, 1 | public_view::VIEW_VERSION))
    {
        return Err("unsupported adviser public view version".into());
    }
    let event = advice
        .map(|advice| {
            let view = public_view(state)?;
            if advice.public_view_version == public_view::VIEW_VERSION
                && view.get("version").and_then(Value::as_u64)
                    != Some(u64::from(public_view::VIEW_VERSION))
            {
                return Err("adviser public view does not match its declared version".into());
            }
            let public_view_digest = digest(&serde_json::to_vec(&view)?);
            Ok::<_, Box<dyn Error>>(AdviceEvent {
                after_game_actions: 0,
                public_view_version: advice.public_view_version,
                recipients: (0..settings.players).collect(),
                source: advice.source.clone(),
                content_digest: advice.content_digest.clone(),
                text: advice.text.clone(),
                public_view: view,
                public_view_digest,
            })
        })
        .transpose()?;
    let mut moves = Vec::new();
    if let Some(advice) = advice {
        let mut recipients = agents
            .iter_mut()
            .map(|inner| AdviceRecipient::new(inner, &advice.text))
            .collect::<Vec<_>>();
        run_game_observed(model, state, &mut recipients, |_, _, actor, action, _| {
            moves.push((actor.index(), action));
        })?;
    } else {
        run_game_observed(model, state, agents, |_, _, actor, action, _| {
            moves.push((actor.index(), action));
        })?;
    }
    let moves = moves
        .into_iter()
        .map(|(actor, action)| {
            Ok::<_, serde_json::Error>(MoveEvent {
                actor,
                action: serde_json::to_value(action)?,
            })
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let result = model.game_result(state).map_err(|e| e.to_string())?;
    let score = result.score.map(serde_json::to_value).transpose()?;
    let agent_rng_after = agents
        .iter()
        .map(|agent| format!("{:?}", agent.rng().snapshot()))
        .collect();
    Ok(Trace {
        schema_version: 1,
        rules_version: settings.game.rules_version(),
        settings,
        agent_seeds,
        advice: event,
        moves,
        results: result.players,
        score,
        chance_rng_after: chance_rng(state),
        agent_rng_after,
    })
}

/// Version 1 derives independent per-seat agent seeds from a reported game seed.
pub fn agent_seed(seed: u64, seat: usize) -> u64 {
    let mut x = seed
        ^ (seat as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// Project only the game-owned public state. Player-specific observations and
/// privileged hands never enter these requests.
pub fn thegame_public(state: &tag_rust::games::thegame::State) -> Result<Value> {
    Ok(serde_json::to_value(&state.public)?)
}
pub fn hanabi_public(state: &tag_rust::games::hanabi::State) -> Result<Value> {
    Ok(serde_json::to_value(&state.public)?)
}
pub fn pandemic_public(state: &tag_rust::games::pandemic::State) -> Result<Value> {
    Ok(serde_json::to_value(&state.public)?)
}
