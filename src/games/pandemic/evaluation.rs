//! Bounded cooperative search estimate; terminal rule results remain authoritative.
use super::*;
use crate::core::checkpoint::Checkpoint;
use crate::core::evaluation::Evaluator;

#[derive(Clone, Copy, Debug, Default)]
pub struct PandemicHeuristic;

impl Checkpoint for PandemicHeuristic {
    type Snapshot = ();
    type RestoreError = std::convert::Infallible;
    fn snapshot(&self) -> Self::Snapshot {}
    fn from_snapshot(_: &Self::Snapshot) -> Result<Self, Self::RestoreError> {
        Ok(Self)
    }
}

impl Evaluator<State> for PandemicHeuristic {
    type Error = Error;

    fn evaluate(&mut self, state: &State, player: PlayerId) -> Result<f64, Error> {
        if player.index() >= state.hands.len() {
            return Err(Error::InvalidPlayer(player));
        }
        Ok(match state.public.outcome {
            TeamOutcome::Won => 1.0,
            TeamOutcome::Lost(_) => -1.0,
            TeamOutcome::Ongoing => {
                let cures = state.public.cured.iter().filter(|&&cured| cured).count() as f64;
                let outbreaks = f64::from(state.public.outbreaks);
                let cube_pressure = state
                    .public
                    .cube_supply
                    .iter()
                    .map(|&supply| (24.0 - f64::from(supply)) / 24.0)
                    .sum::<f64>()
                    / DISEASE_COUNT as f64;
                (0.2 * cures - 0.08 * outbreaks - 0.2 * cube_pressure).clamp(-0.9, 0.9)
            }
        })
    }
}
