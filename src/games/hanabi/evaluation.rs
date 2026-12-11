//! Shared team progress estimate for sampled search.
use super::*;
use crate::core::checkpoint::Checkpoint;
use crate::core::evaluation::Evaluator;

#[derive(Clone, Copy, Debug, Default)]
pub struct HanabiHeuristic;
impl Checkpoint for HanabiHeuristic {
    type Snapshot = ();
    type RestoreError = std::convert::Infallible;
    fn snapshot(&self) {}
    fn from_snapshot(_: &()) -> Result<Self, Self::RestoreError> {
        Ok(Self)
    }
}
impl Evaluator<State> for HanabiHeuristic {
    type Error = Error;
    fn evaluate(&mut self, state: &State, player: PlayerId) -> Result<f64, Error> {
        if player.index() >= state.hands.len() {
            return Err(Error::InvalidPlayer(player));
        }
        let score_value = 2.0 * f64::from(state.public.score()) / 25.0 - 1.0;
        Ok(if state.public.outcome == TeamOutcome::Ongoing {
            // Public progress only. The same estimate belongs to every seat.
            score_value + 0.05 * f64::from(state.public.clues) / f64::from(MAX_CLUES)
                - 0.05 * f64::from(state.public.strikes) / f64::from(MAX_STRIKES)
        } else {
            score_value
        })
    }
}
