//! Borrowed adjacency graph for game boards with stable node indices.
//!
//! Each row lists outgoing neighbors in game-defined order. The graph does not
//! assume that edges are symmetric or decide what a move along an edge means.

/// A graph whose nodes are indexed by their position in an adjacency table.
/// The table can be a compile-time constant shared by every game state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Graph<'a, Id> {
    adjacency: &'a [&'a [Id]],
}

impl<'a, Id> Graph<'a, Id> {
    /// Borrow adjacency rows without copying or allocating.
    pub const fn new(adjacency: &'a [&'a [Id]]) -> Self {
        Self { adjacency }
    }

    /// Number of nodes in the graph.
    pub const fn node_count(&self) -> usize {
        self.adjacency.len()
    }

    /// Outgoing neighbors of a valid node, in the supplied order.
    /// Panics if `node` is outside the graph.
    pub fn neighbors(&self, node: usize) -> &'a [Id] {
        self.adjacency[node]
    }
}

impl<Id: PartialEq> Graph<'_, Id> {
    /// Whether `to` is an outgoing neighbor of a valid `from` node.
    /// Panics if `from` is outside the graph.
    pub fn has_edge(&self, from: usize, to: &Id) -> bool {
        self.neighbors(from).contains(to)
    }
}

#[cfg(test)]
mod tests {
    use super::Graph;

    #[test]
    fn preserves_direction_and_neighbor_order() {
        const ROUTES: Graph<'static, usize> = Graph::new(&[&[2, 1], &[], &[1]]);
        assert_eq!(ROUTES.node_count(), 3);
        assert_eq!(ROUTES.neighbors(0), &[2, 1]);
        assert!(ROUTES.has_edge(0, &2));
        assert!(!ROUTES.has_edge(2, &0));
    }
}
