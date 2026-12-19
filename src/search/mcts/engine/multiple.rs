//! Cowling-style multiple-observer traversal for sequential decisions.
use super::*;

struct Perspective<A, O> {
    nodes: Vec<Node<A>>,
    routes: ObserverTree<O>,
}

struct MultiTrace {
    paths: Vec<Vec<PathEntry>>,
    availability: Vec<Vec<AvailabilityEntry>>,
    new_edges: Vec<(usize, usize, usize)>,
}

impl MultiTrace {
    fn new(players: usize) -> Self {
        Self {
            paths: (0..players).map(|_| Vec::new()).collect(),
            availability: (0..players).map(|_| Vec::new()).collect(),
            new_edges: Vec::new(),
        }
    }

    fn rollback<A, O>(self, trees: &mut [Perspective<A, O>], sizes: &[(usize, usize)]) {
        for (seat, node, actor) in self.new_edges.into_iter().rev() {
            let record = trees[seat].nodes[node].decisions.get_mut(&actor).unwrap();
            record.edges.pop();
        }
        for (tree, &(nodes, branches)) in trees.iter_mut().zip(sizes) {
            tree.routes.branches.truncate(branches);
            tree.nodes.truncate(nodes);
        }
    }
}

impl<F> MctsAgent<F>
where
    F: SimulationModel + 'static,
    F::State: Clone,
    F::Action: Clone + PartialEq,
    F::Error: std::fmt::Display,
{
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn search_multiple_impl(
        &mut self,
        actor: PlayerId,
        observation: &F::Observation,
        actions: &[F::Action],
        players: usize,
        effective: Settings,
        mut context: SimulationContext<'_, F>,
        cooperative: bool,
    ) -> Result<SearchReport<F::Action>> {
        if players > effective.limits.max_nodes {
            return Err(Error::ResourceLimit);
        }
        let mut trees: Vec<Perspective<F::Action, F::Observation>> = (0..players)
            .map(|seat| Perspective {
                nodes: vec![Node::default()],
                routes: ObserverTree {
                    observer: PlayerId::new(seat),
                    branches: Vec::new(),
                },
            })
            .collect();
        let mut edges = 0usize;
        let mut forced_stop = None;
        while context.reasons().is_empty() && forced_stop.is_none() {
            let mut simulation = match context.fork(observation, &mut self.simulation_rng) {
                Ok(state) => state,
                Err(Error::BudgetExhausted) => break,
                Err(error) => return Err(error),
            };
            let sizes: Vec<_> = trees
                .iter()
                .map(|tree| (tree.nodes.len(), tree.routes.branches.len()))
                .collect();
            let mut trace = MultiTrace::new(players);
            let result = self
                .multiple_iteration(&mut simulation, &mut trees, &mut trace, edges, &mut context)
                .await;
            let values = match result {
                Ok(values) => values,
                Err(Error::ResourceLimit) => {
                    trace.rollback(&mut trees, &sizes);
                    forced_stop = Some(StopReason::Resources);
                    break;
                }
                Err(Error::BudgetExhausted) => {
                    trace.rollback(&mut trees, &sizes);
                    break;
                }
                Err(error) => return Err(error),
            };
            match context.check_interrupt() {
                Ok(()) => {}
                Err(Error::BudgetExhausted) => {
                    trace.rollback(&mut trees, &sizes);
                    break;
                }
                Err(error) => return Err(error),
            }
            for (tree, offered) in trees.iter().zip(&trace.availability) {
                validate_availability(&tree.nodes, offered)?;
            }
            for (tree, path) in trees.iter_mut().zip(&trace.paths) {
                backpropagate(&mut tree.nodes, path, &values)?;
            }
            for (tree, offered) in trees.iter_mut().zip(&trace.availability) {
                commit_availability(&mut tree.nodes, offered)?;
            }
            edges = edges
                .checked_add(trace.new_edges.len())
                .ok_or(Error::Overflow)?;
            increment(&mut context.counters.completed_iterations)?;
            if cooperative {
                YieldIteration(false).await;
            }
        }
        context.check_interrupt().or_else(|error| {
            if error == Error::BudgetExhausted {
                Ok(())
            } else {
                Err(error)
            }
        })?;
        let mut reasons = context.reasons();
        if let Some(reason) = forced_stop
            && !reasons.contains(&reason)
        {
            reasons.push(reason);
        }
        let root = trees[actor.index()].nodes[0].decisions.get(&actor.index());
        let root_actions: Vec<_> = actions
            .iter()
            .map(|action| {
                let edge =
                    root.and_then(|record| record.edges.iter().find(|e| &e.action == action));
                RootActionReport {
                    action: action.clone(),
                    visits: edge.map_or(0, |e| e.visits),
                    mean_values: edge.map_or_else(
                        || vec![0.0; players],
                        |e| {
                            e.value_sums
                                .iter()
                                .map(|value| value / e.visits as f64)
                                .collect()
                        },
                    ),
                }
            })
            .collect();
        let visited: Vec<_> = root_actions
            .iter()
            .enumerate()
            .filter_map(|(index, action)| (action.visits > 0).then_some(index))
            .collect();
        let fallback = visited.is_empty();
        let selected_index = if fallback {
            self.rng
                .index(actions.len())
                .expect("validated root actions")
        } else {
            self.final_action(&root_actions, &visited, actor)?
        };
        Ok(SearchReport {
            selected_index,
            root_actions,
            counters: context.counters.clone(),
            stop_reasons: reasons,
            elapsed_ms: context.elapsed_ms(),
            fallback,
            forced: false,
            nodes: trees.iter().map(|tree| tree.nodes.len()).sum(),
            edges,
            effective_settings: effective,
        })
    }

    async fn multiple_iteration(
        &mut self,
        simulation: &mut F::State,
        trees: &mut [Perspective<F::Action, F::Observation>],
        trace: &mut MultiTrace,
        prior_edges: usize,
        context: &mut SimulationContext<'_, F>,
    ) -> Result<Vec<f64>> {
        let mut position = vec![0usize; trees.len()];
        let mut depth = 0u64;
        loop {
            context.check_interrupt()?;
            let actor = match context.model().next_player(simulation) {
                Decision::Finished => return self.evaluate(simulation, context).await,
                Decision::Player(actor) => actor,
            };
            if actor.index() >= trees.len() {
                return Err(Error::Game("simulation returned an invalid actor".into()));
            }
            if self.settings.tree_depth.is_some_and(|limit| depth >= limit)
                || context.remaining_transitions() == Some(0)
            {
                return self.evaluate(simulation, context).await;
            }
            let mut total_nodes: usize = trees.iter().map(|tree| tree.nodes.len()).sum();
            for (seat, tree) in trees.iter_mut().enumerate() {
                if position[seat] == 0 {
                    continue;
                }
                let observed = context
                    .model()
                    .observe(simulation, tree.routes.observer)
                    .map_err(|error| Error::Game(error.to_string()))?;
                let local_limit = self
                    .settings
                    .limits
                    .max_nodes
                    .saturating_sub(total_nodes)
                    .saturating_add(tree.nodes.len());
                let before = tree.nodes.len();
                position[seat] = tree.routes.route(
                    &mut tree.nodes,
                    position[seat],
                    observed,
                    local_limit,
                    |a, b| context.model().same_search_observation(a, b),
                )?;
                total_nodes += tree.nodes.len() - before;
            }
            let actions = context
                .model()
                .available_actions(simulation, actor)
                .map_err(|error| Error::Game(error.to_string()))?;
            validate_actions(&actions, self.settings.limits.max_actions_per_decision)?;
            let keys: Vec<Vec<_>> = trees
                .iter()
                .map(|tree| {
                    actions
                        .iter()
                        .map(|action| {
                            context.model().search_move_key(
                                simulation,
                                tree.routes.observer,
                                actor,
                                action,
                            )
                        })
                        .collect()
                })
                .collect();
            if keys[actor.index()] != actions {
                return Err(Error::Invalid(
                    "acting player's move keys must equal their concrete actions".into(),
                ));
            }
            for (seat, tree) in trees.iter_mut().enumerate() {
                let record = tree.nodes[position[seat]]
                    .decisions
                    .entry(actor.index())
                    .or_default();
                let offered = record
                    .edges
                    .iter()
                    .enumerate()
                    .filter_map(|(index, edge)| keys[seat].contains(&edge.action).then_some(index))
                    .collect();
                trace.availability[seat].push(AvailabilityEntry {
                    node: position[seat],
                    actor,
                    edges: offered,
                });
            }
            let record =
                &trees[actor.index()].nodes[position[actor.index()]].decisions[&actor.index()];
            let unvisited: Vec<_> = actions
                .iter()
                .enumerate()
                .filter_map(|(index, action)| {
                    (!record.edges.iter().any(|edge| &edge.action == action)).then_some(index)
                })
                .collect();
            let expanding = !unvisited.is_empty();
            let choice = if expanding {
                unvisited[self.rng.index(unvisited.len()).expect("nonempty unvisited")]
            } else {
                let scores: Vec<_> = actions
                    .iter()
                    .map(|action| {
                        let edge = record
                            .edges
                            .iter()
                            .find(|edge| &edge.action == action)
                            .expect("visited legal action");
                        selection::tree_score(
                            TreePolicy::Ucb1,
                            self.settings.exploration_constant,
                            edge.availability,
                            edge.visits,
                            edge.value_sums[actor.index()] / edge.visits as f64,
                            0.0,
                            (BiasMode::None, 0.0, 1.0),
                        )
                    })
                    .collect::<Result<_>>()?;
                selection::best(&scores, &mut self.rng)?
            };
            context.apply(simulation, actor, &actions[choice])?;
            let players = trees.len();
            let mut total_nodes: usize = trees.iter().map(|tree| tree.nodes.len()).sum();
            for (seat, tree) in trees.iter_mut().enumerate() {
                let node = position[seat];
                let key = &keys[seat][choice];
                let existing = tree.nodes[node].decisions[&actor.index()]
                    .edges
                    .iter()
                    .position(|edge| &edge.action == key);
                let edge = if let Some(index) = existing {
                    index
                } else {
                    if total_nodes >= self.settings.limits.max_nodes
                        || prior_edges
                            .checked_add(trace.new_edges.len())
                            .ok_or(Error::Overflow)?
                            >= self.settings.limits.max_edges
                    {
                        return Err(Error::ResourceLimit);
                    }
                    let child = tree.nodes.len();
                    let record = tree.nodes[node].decisions.get_mut(&actor.index()).unwrap();
                    let index = record.edges.len();
                    record.edges.push(Edge {
                        action: key.clone(),
                        child,
                        visits: 0,
                        availability: 1,
                        value_sums: vec![0.0; players],
                    });
                    tree.nodes.push(Node::default());
                    total_nodes += 1;
                    trace.new_edges.push((seat, node, actor.index()));
                    index
                };
                trace.paths[seat].push(PathEntry { node, actor, edge });
                position[seat] = tree.nodes[node].decisions[&actor.index()].edges[edge].child;
            }
            depth = depth.checked_add(1).ok_or(Error::Overflow)?;
            if expanding {
                if self.settings.tree_depth.is_some_and(|limit| depth >= limit) {
                    return self.evaluate(simulation, context).await;
                }
                return self.rollout(simulation, context).await;
            }
        }
    }
}
