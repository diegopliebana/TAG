//! Play a reproducible native Pandemic base game with Random controllers.
#[path = "support/seeds.rs"]
mod seeds;
use tag_rust::agents::RandomAgent;
use tag_rust::core::{ForwardModel, PlayerId};
use tag_rust::games::pandemic::{HandVisibility, PandemicForwardModel, Parameters};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let players: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(2);
    let game_seed = seeds::resolve_seed(args.next().as_deref())?;
    let agent_seed = seeds::resolve_seed(args.next().as_deref())?;
    let hands = match args.next().as_deref() {
        None | Some("open") => HandVisibility::Open,
        Some("closed") => HandVisibility::Closed,
        _ => return Err("hands must be open or closed".into()),
    };
    if args.next().is_some() {
        return Err(
            "usage: pandemic [players: 2-4] [game seed or auto] [agent seed or auto] [open|closed]"
                .into(),
        );
    }
    let model = PandemicForwardModel;
    let mut state = model.init_state(
        &Parameters {
            seed: game_seed,
            hands,
            fixed_roles: None,
        },
        players,
    )?;
    let agent_seeds = (0..players)
        .map(|seat| agent_seed.wrapping_add(seat as u64))
        .collect::<Vec<_>>();
    let mut agents = agent_seeds
        .iter()
        .copied()
        .map(RandomAgent::new)
        .collect::<Vec<_>>();
    println!("Pandemic: {players} players; hands: {hands:?}");
    println!("Game seed: {game_seed}; agent seed base: {agent_seed}; agent seeds: {agent_seeds:?}");
    tag_rust::runner::run_game(&model, &mut state, &mut agents)?;
    println!(
        "Team: {:?}; cures: {}; outbreaks: {}; turns: {}",
        state.public.outcome,
        state.public.cured.iter().filter(|&&cured| cured).count(),
        state.public.outbreaks,
        state.public.turn_number
    );
    for seat in 0..players {
        println!(
            "Seat {seat}: {:?}",
            model.player_result(&state, PlayerId::new(seat))?
        );
    }
    Ok(())
}
