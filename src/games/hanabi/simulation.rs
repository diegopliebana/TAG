//! Observation-consistent Hanabi worlds for sampled experiments.
//! The randomized feasible assignment is not asserted to be a Bayesian posterior.
use super::*;
use crate::core::random::SimulationRng;
use crate::core::simulation::SimulationModel;

fn matches(card: Card, knowledge: Knowledge) -> bool {
    knowledge.colors & (1 << card.color.index()) != 0
        && knowledge.ranks & (1 << (card.rank - 1)) != 0
}

fn assign(slots: &[Knowledge], pool: &mut Vec<Card>, assigned: &mut Vec<Card>) -> bool {
    if slots.is_empty() {
        return true;
    }
    for index in 0..pool.len() {
        if !matches(pool[index], slots[0]) {
            continue;
        }
        let card = pool.remove(index);
        assigned.push(card);
        if assign(&slots[1..], pool, assigned) {
            return true;
        }
        assigned.pop();
        pool.insert(index, card);
    }
    false
}

impl SimulationModel for HanabiForwardModel {
    fn same_search_observation(&self, first: &Observation, second: &Observation) -> bool {
        first == second
    }

    fn simulation_fork(
        &self,
        view: &Observation,
        random: &mut SimulationRng,
    ) -> Result<State, Error> {
        let p = &view.public;
        let n = p.hand_counts.len();
        let observer = view.observer.index();
        if !(2..=5).contains(&n)
            || observer >= n
            || p.active_player.index() >= n
            || p.first_player.index() >= n
            || p.clues > MAX_CLUES
            || p.strikes > MAX_STRIKES
            || p.fireworks.iter().any(|&height| height > 5)
            || view.hands.len() != n
            || view.hand_knowledge.len() != n
            || view.own_knowledge != view.hand_knowledge[observer]
            || p.draw_count
                + p.discards.len()
                + p.fireworks.iter().map(|&v| v as usize).sum::<usize>()
                + p.hand_counts.iter().sum::<usize>()
                != 50
            || p.final_turns_remaining
                .is_some_and(|remaining| remaining == 0 || remaining > n || p.draw_count != 0)
            || (p.outcome == TeamOutcome::Ongoing && p.strikes == MAX_STRIKES)
            || (p.outcome == TeamOutcome::Perfect) != (p.score() == 25)
        {
            return Err(Error::InvalidObservation);
        }
        let mut pool = standard_deck();
        for color in Color::ALL {
            for rank in 1..=p.fireworks[color.index()] {
                if cards::take_one(&mut pool, &Card { color, rank }).is_none() {
                    return Err(Error::InvalidObservation);
                }
            }
        }
        if cards::remove_all(&mut pool, p.discards.iter().copied()).is_err() {
            return Err(Error::InvalidObservation);
        }
        for seat in 0..n {
            if view.hands[seat].len() != p.hand_counts[seat]
                || view.hand_knowledge[seat].len() != p.hand_counts[seat]
                || view.hand_knowledge[seat].iter().any(|k| {
                    k.colors == 0
                        || k.ranks == 0
                        || k.colors & !0b11111 != 0
                        || k.ranks & !0b11111 != 0
                })
            {
                return Err(Error::InvalidObservation);
            }
            if seat == observer {
                if view.hands[seat].iter().any(Option::is_some) {
                    return Err(Error::InvalidObservation);
                }
            } else {
                for (face, knowledge) in view.hands[seat].iter().zip(&view.hand_knowledge[seat]) {
                    let Some(card) = face else {
                        return Err(Error::InvalidObservation);
                    };
                    if !matches(*card, *knowledge) || cards::take_one(&mut pool, card).is_none() {
                        return Err(Error::InvalidObservation);
                    }
                }
            }
        }
        let mut source =
            SimulationRng::from_snapshot(&random.snapshot()).expect("valid simulation stream");
        let mut future = source.fork_chance();
        cards::shuffle(&mut pool, &mut future);
        let mut own = Vec::with_capacity(p.hand_counts[observer]);
        if !assign(&view.own_knowledge, &mut pool, &mut own) {
            return Err(Error::InvalidObservation);
        }
        if pool.len() != p.draw_count {
            return Err(Error::InvalidObservation);
        }
        let mut hands = Vec::with_capacity(n);
        for seat in 0..n {
            if seat == observer {
                hands.push(own.clone());
            } else {
                hands.push(
                    view.hands[seat]
                        .iter()
                        .map(|face| face.expect("validated visible face"))
                        .collect(),
                );
            }
        }
        let state = State {
            public: p.clone(),
            hands,
            knowledge: view.hand_knowledge.clone(),
            deck: VecDeque::from(pool),
            random: future,
        };
        *random = source;
        Ok(state)
    }
}
