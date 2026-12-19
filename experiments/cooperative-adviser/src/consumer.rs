//! Player-side interpretation of shared advice, separate from advice generation.

use crate::{Result, RunOptions, Trace, digest, run_match};
use serde::Serialize;
use serde_json::Value;
use std::error::Error;
use tag_rust::agents::Agent;
use tag_rust::core::random::AgentRng;
use tag_rust::core::{ForwardModel, PlayerId};
use tag_rust::replay::PersistableGame;

/// A game/controller-specific interpretation of text. `prepare` can reject
/// unsupported wording without changing an agent. `apply` receives exclusive
/// access to the agent and installs the prepared, typed effect. A state-value
/// setting, action heuristic or search configuration can be carried in Update.
pub trait AdviceInterpreter<A> {
    type Update;
    fn prepare(&self, text: &str, agent: &A) -> Result<Self::Update>;
    fn apply(&mut self, agent: &mut A, update: Self::Update);
}

/// A receiver for any agent type that records delivery without changing its decisions.
pub struct StoreOnly;
impl<A> AdviceInterpreter<A> for StoreOnly {
    type Update = ();
    fn prepare(&self, _text: &str, _agent: &A) -> Result<()> {
        Ok(())
    }
    fn apply(&mut self, _agent: &mut A, _update: ()) {}
}

/// An ordinary agent plus its game-specific advice interpreter. The agent's
/// normal `choose` path remains authoritative after an update is applied.
pub struct AdvisedAgent<A, I> {
    agent: A,
    interpreter: I,
    received_text: Option<String>,
}

impl<A, I> AdvisedAgent<A, I> {
    pub fn new(agent: A, interpreter: I) -> Self {
        Self {
            agent,
            interpreter,
            received_text: None,
        }
    }
    pub fn agent(&self) -> &A {
        &self.agent
    }
    pub fn received_text(&self) -> Option<&str> {
        self.received_text.as_deref()
    }
}

/// Prepare every seat before mutating any controller. Call between accepted
/// actions for a future revision; no game action is submitted here.
pub fn deliver_to_all<A, I>(agents: &mut [AdvisedAgent<A, I>], text: &str) -> Result<()>
where
    I: AdviceInterpreter<A>,
{
    let updates = agents
        .iter()
        .map(|seat| seat.interpreter.prepare(text, &seat.agent))
        .collect::<Result<Vec<_>>>()?;
    for (seat, update) in agents.iter_mut().zip(updates) {
        seat.interpreter.apply(&mut seat.agent, update);
        seat.received_text = Some(text.to_owned());
    }
    Ok(())
}

impl<F, A, I> Agent<F> for AdvisedAgent<A, I>
where
    F: ForwardModel,
    A: Agent<F>,
{
    type Error = A::Error;
    fn rng(&self) -> &AgentRng {
        self.agent.rng()
    }
    fn rng_mut(&mut self) -> &mut AgentRng {
        self.agent.rng_mut()
    }
    fn choose(
        &mut self,
        model: &F,
        actor: PlayerId,
        observation: &F::Observation,
        actions: &[F::Action],
    ) -> std::result::Result<usize, Self::Error> {
        self.agent.choose(model, actor, observation, actions)
    }
    fn choose_async<'a>(
        &'a mut self,
        model: &'a F,
        actor: PlayerId,
        observation: &'a F::Observation,
        actions: &'a [F::Action],
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = std::result::Result<usize, Self::Error>> + 'a>,
    > {
        self.agent.choose_async(model, actor, observation, actions)
    }
}

/// Deliver the recorded text through the interpreter, then use the existing
/// coordinator and trace. The caller chooses this path only for advised play.
/// To replay a trace whose agent decisions changed, reconstruct the same agent
/// and interpreter; the Stage 1 CLI replay constructs Random agents only.
pub fn run_match_advised<F, A, I, V, C>(
    model: &F,
    state: &mut F::State,
    agents: &mut [AdvisedAgent<A, I>],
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
    I: AdviceInterpreter<A>,
    V: Fn(&F::State) -> Result<Value>,
    C: Fn(&F::State) -> String,
{
    let advice = options
        .advice
        .ok_or("advised match requires an advice event")?;
    if F::GAME_ID != options.settings.game.id()
        || model.player_count(state) != options.settings.players
        || agents.len() != options.settings.players
        || options.agent_seeds.len() != options.settings.players
        || agents
            .iter()
            .zip(&options.agent_seeds)
            .any(|(seat, seed)| seat.agent.rng().initial_seed() != *seed)
        || advice.content_digest != digest(advice.text.as_bytes())
    {
        return Err("advised match setup differs from its settings or advice".into());
    }
    deliver_to_all(agents, &advice.text)?;
    run_match(model, state, agents, options, public_view, chance_rng)
}
