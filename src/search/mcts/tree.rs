//! Search nodes store action statistics across sampled simulations.
//! The single-observer mode also separates continuations by permitted views.
use super::{Error, Result};
use crate::core::PlayerId;
use std::collections::BTreeMap;

pub(super) struct Edge<A> {
    pub action: A,
    pub child: usize,
    /// Number of completed iterations that selected this edge.
    pub visits: u64,
    /// Completed visits to this decision node where this action was offered.
    /// Used by single-observer IS-MCTS; open-loop search leaves it at zero.
    pub availability: u64,
    /// Sum of evaluated values for each player, indexed by absolute player ID.
    pub value_sums: Vec<f64>,
}
/// Visits and explored actions for one deciding player at an action history.
pub(super) struct PlayerStatistics<A> {
    pub visits: u64,
    pub edges: Vec<Edge<A>>,
}
impl<A> Default for PlayerStatistics<A> {
    fn default() -> Self {
        Self {
            visits: 0,
            edges: Vec::new(),
        }
    }
}
pub(super) struct Node<A> {
    // A stochastic history may lead to different deciding players. Keep their
    // selection statistics separate; each edge stores values for every player.
    pub decisions: BTreeMap<usize, PlayerStatistics<A>>,
}
impl<A> Default for Node<A> {
    fn default() -> Self {
        Self {
            decisions: BTreeMap::new(),
        }
    }
}
pub(super) struct PathEntry {
    pub node: usize,
    pub actor: PlayerId,
    pub edge: usize,
}
/// Offered existing edges at one visited information-set decision. These counts
/// are committed only after the iteration finishes successfully.
pub(super) struct AvailabilityEntry {
    pub node: usize,
    pub actor: PlayerId,
    pub edges: Vec<usize>,
}
/// Statistics and expansion prepared by one simulation, committed only when
/// its evaluation succeeds.
pub(super) struct IterationTrace<A> {
    pub path: Vec<PathEntry>,
    pub availability: Vec<AvailabilityEntry>,
    pub expansion: Option<PendingExpansion<A>>,
}
/// A sampled continuation after one root-observable move. The edge's base
/// child is used for the first permitted observation; later distinct views get
/// separate nodes. Hidden concrete choices share a canonical move key.
pub(super) struct ObservationBranch<O> {
    pub base: usize,
    pub observation: O,
    pub node: usize,
}
pub(super) struct ObserverTree<O> {
    pub observer: PlayerId,
    pub branches: Vec<ObservationBranch<O>>,
}
impl<O> ObserverTree<O> {
    pub fn route<A>(
        &mut self,
        tree: &mut Vec<Node<A>>,
        base: usize,
        observed: O,
        max_nodes: usize,
        same: impl Fn(&O, &O) -> bool,
    ) -> Result<usize> {
        if let Some(branch) = self
            .branches
            .iter()
            .find(|branch| branch.base == base && same(&branch.observation, &observed))
        {
            return Ok(branch.node);
        }
        let use_base = !self.branches.iter().any(|branch| branch.base == base);
        let node = if use_base {
            base
        } else {
            if tree.len() >= max_nodes {
                return Err(Error::ResourceLimit);
            }
            let fresh = tree.len();
            tree.push(Node::default());
            fresh
        };
        self.branches.push(ObservationBranch {
            base,
            observation: observed,
            node,
        });
        Ok(node)
    }
}
impl<A> Default for IterationTrace<A> {
    fn default() -> Self {
        Self {
            path: Vec::new(),
            availability: Vec::new(),
            expansion: None,
        }
    }
}
/// Insert this edge only after evaluation succeeds within the time budget.
pub(super) struct PendingExpansion<A> {
    pub node: usize,
    pub actor: PlayerId,
    pub action: A,
}
