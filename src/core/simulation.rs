//! Construct simulations without exposing a real game's future randomness.
use super::random::SimulationRng;
use super::{ForwardModel, PlayerId, PublicInformationModel};

/// Construct simulations from a player's permitted information, including memory.
/// Hidden facts may be sampled subject to that information; future random events
/// use an independent simulation stream.
/// Unlike an exact state snapshot, a fork deliberately changes future chance.
/// The caller owns/checkpoints `random`; neither observations nor forks receive
/// the live game's RNG. Failed construction must leave `random` unchanged.
pub trait SimulationModel: ForwardModel {
    /// Name a legal action as the searching player can distinguish it in the
    /// tree. The returned action is an identity key, never applied to a state.
    /// Games with hidden choices may return one canonical representative for
    /// several concrete actions. The search samples a compatible concrete
    /// action in the current hypothetical world before advancing the rules.
    fn search_move_key(
        &self,
        _state: &Self::State,
        _observer: PlayerId,
        _actor: PlayerId,
        action: &Self::Action,
    ) -> Self::Action
    where
        Self::Action: Clone,
    {
        action.clone()
    }

    /// Compare two permitted observations for the same searching seat. The
    /// single-observer tree uses this to share a continuation only when the
    /// player could make the same distinction. The conservative default keeps
    /// continuations separate; games can opt into exact equality after an
    /// observation audit. Neither input is a full simulation state.
    fn same_search_observation(
        &self,
        _first: &Self::Observation,
        _second: &Self::Observation,
    ) -> bool {
        false
    }

    /// Return an independent state consistent with the supplied observation.
    /// Stochastic implementations consume only the caller's simulation stream;
    /// deterministic implementations need not consume any random draws.
    /// Invalid observations return the game's error before advancing the stream.
    fn simulation_fork(
        &self,
        observation: &Self::Observation,
        random: &mut SimulationRng,
    ) -> Result<Self::State, Self::Error>;
}

// Deterministic public games need no new random draws. Retaining this path keeps
// their existing seeded search trajectories unchanged when callers adopt forks.
impl<F: PublicInformationModel> SimulationModel for F {
    fn simulation_fork(
        &self,
        observation: &Self::Observation,
        _: &mut SimulationRng,
    ) -> Result<Self::State, Self::Error> {
        self.simulation_state(observation)
    }
}
