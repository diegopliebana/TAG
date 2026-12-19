use std::path::{Path, PathBuf};
use std::time::Duration;
use tag_cooperative_adviser::local_model::LocalModel;
use tag_cooperative_adviser::rules::{SharedObservation, generate, named};
use tag_cooperative_adviser::{
    Advice, Game, MatchSettings, Result, RunOptions, Trace, agent_seed, run_match,
};
use tag_rust::agents::RandomAgent;
use tag_rust::core::ForwardModel;
use tag_rust::core::PlayerId;
use tag_rust::core::random::automatic_seed;
use tag_rust::games::{hanabi, pandemic, thegame};

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args.iter().any(|arg| arg == "--help") {
        println!(
            "Usage: tag-cooperative-adviser --game thegame|hanabi|pandemic [--players N] [--seed N] [--hands open|closed] [--adviser off|static|rules|local] [--ruleset basic] [--advice-file PATH] [--model NAME] [--model-port N] [--model-timeout-seconds N] [--model-max-tokens N] [--trace PATH]\n       tag-cooperative-adviser --replay PATH"
        );
        return Ok(());
    }
    if args.len() == 2 && args[0] == "--replay" {
        let expected = Trace::read(Path::new(&args[1]))?;
        let advice = expected.advice.as_ref().map(Advice::from_recorded);
        let actual = dispatch(expected.settings.clone(), advice.as_ref(), None, None)?;
        if actual != expected {
            return Err("recorded advice replay diverged from the saved trace".into());
        }
        println!(
            "Replay verified: {} actions; advice events: {}",
            actual.moves.len(),
            usize::from(actual.advice.is_some())
        );
        return Ok(());
    }
    let mut game = None;
    let mut players = 2;
    let mut seed = None;
    let mut closed_hands = false;
    let mut mode = "off";
    let mut ruleset: Option<String> = None;
    let mut advice_file: Option<PathBuf> = None;
    let mut trace_path: Option<PathBuf> = None;
    let mut local_model = LocalModel::default();
    let mut local_option_used = false;
    let mut index = 0;
    while index < args.len() {
        let value = args.get(index + 1).ok_or("each option needs a value")?;
        match args[index].as_str() {
            "--game" => {
                game = Some(match value.as_str() {
                    "thegame" => Game::TheGame,
                    "hanabi" => Game::Hanabi,
                    "pandemic" => Game::Pandemic,
                    _ => return Err("game must be thegame, hanabi or pandemic".into()),
                });
            }
            "--players" => players = value.parse()?,
            "--seed" => seed = Some(value.parse()?),
            "--hands" => {
                closed_hands = match value.as_str() {
                    "open" => false,
                    "closed" => true,
                    _ => return Err("hands must be open or closed".into()),
                }
            }
            "--adviser" => mode = value,
            "--ruleset" => ruleset = Some(value.clone()),
            "--advice-file" => advice_file = Some(PathBuf::from(value)),
            "--trace" => trace_path = Some(PathBuf::from(value)),
            "--model" => {
                local_model.model = value.clone();
                local_option_used = true;
            }
            "--model-port" => {
                local_model.port = value.parse()?;
                local_option_used = true;
            }
            "--model-timeout-seconds" => {
                local_model.timeout = Duration::from_secs(value.parse()?);
                local_option_used = true;
            }
            "--model-max-tokens" => {
                local_model.max_tokens = value.parse()?;
                local_option_used = true;
            }
            _ => return Err(format!("unknown option {}", args[index]).into()),
        }
        index += 2;
    }
    let game = game.ok_or("--game is required")?;
    if game != Game::Pandemic && closed_hands {
        return Err("--hands closed applies only to Pandemic".into());
    }
    if !matches!(mode, "off" | "static" | "rules" | "local") {
        return Err("--adviser must be off, static, rules or local".into());
    }
    if mode != "off" && trace_path.is_none() {
        return Err("enabled adviser requires --trace to save exact advice".into());
    }
    if mode == "rules" && advice_file.is_some() {
        return Err("--advice-file applies only to --adviser static".into());
    }
    if mode != "rules" && ruleset.is_some() {
        return Err("--ruleset applies only to --adviser rules".into());
    }
    if mode != "local" && local_option_used {
        return Err("--model, --model-port, --model-timeout-seconds and --model-max-tokens apply only to --adviser local".into());
    }
    let settings = MatchSettings {
        game,
        players,
        seed: seed.map_or_else(automatic_seed, Ok)?,
        closed_hands,
    };
    let advice = if mode == "static" {
        Some(Advice::from_file(
            &advice_file.unwrap_or_else(|| game.default_advice_path()),
        )?)
    } else {
        None
    };
    let trace = dispatch(
        settings,
        advice.as_ref(),
        (mode == "rules").then_some(ruleset.as_deref().unwrap_or("basic")),
        (mode == "local").then_some(&local_model),
    )?;
    println!(
        "game={:?} players={} seed={} actions={} results={:?} score={:?} advice={}",
        trace.settings.game,
        trace.settings.players,
        trace.settings.seed,
        trace.moves.len(),
        trace.results,
        trace.score,
        if trace.advice.is_some() { mode } else { "off" }
    );
    println!("agent_seeds={:?}", trace.agent_seeds);
    if let Some(path) = trace_path {
        trace.write(&path)?;
        println!("trace={}", path.display());
    }
    Ok(())
}

fn dispatch(
    settings: MatchSettings,
    advice: Option<&Advice>,
    ruleset: Option<&str>,
    local_model: Option<&LocalModel>,
) -> Result<Trace> {
    let seeds = (0..settings.players)
        .map(|seat| agent_seed(settings.seed, seat))
        .collect::<Vec<_>>();
    let mut agents = seeds
        .iter()
        .copied()
        .map(RandomAgent::new)
        .collect::<Vec<_>>();
    match settings.game {
        Game::TheGame => {
            let model = thegame::TheGameForwardModel;
            let parameters = thegame::Parameters {
                seed: settings.seed,
                ..Default::default()
            };
            let mut state = model.init_state(&parameters, settings.players)?;
            let generated = if let Some(local) = local_model {
                Some(local.advise(
                    Game::TheGame,
                    &tag_cooperative_adviser::public_view::thegame(&state)?,
                    settings.seed,
                )?)
            } else {
                ruleset
                    .map(|name| {
                        generate(
                            named(Game::TheGame, name)?.as_ref(),
                            &SharedObservation::from_thegame(&state)?,
                        )
                    })
                    .transpose()?
            };
            let advice = advice.or(generated.as_ref());
            let projector = if advice.is_some_and(|a| a.public_view_version == 1) {
                tag_cooperative_adviser::thegame_public
            } else {
                tag_cooperative_adviser::public_view::thegame
            };
            run_match(
                &model,
                &mut state,
                &mut agents,
                RunOptions {
                    settings,
                    agent_seeds: seeds,
                    advice,
                },
                projector,
                |state| format!("{:?}", state.chance_snapshot()),
            )
        }
        Game::Hanabi => {
            let model = hanabi::HanabiForwardModel;
            let parameters = hanabi::Parameters {
                seed: settings.seed,
                first_player: PlayerId::new(0),
            };
            let mut state = model.init_state(&parameters, settings.players)?;
            let generated = if let Some(local) = local_model {
                Some(local.advise(
                    Game::Hanabi,
                    &tag_cooperative_adviser::public_view::hanabi(&state)?,
                    settings.seed,
                )?)
            } else {
                ruleset
                    .map(|name| {
                        generate(
                            named(Game::Hanabi, name)?.as_ref(),
                            &SharedObservation::from_hanabi(&state)?,
                        )
                    })
                    .transpose()?
            };
            let advice = advice.or(generated.as_ref());
            let projector = if advice.is_some_and(|a| a.public_view_version == 1) {
                tag_cooperative_adviser::hanabi_public
            } else {
                tag_cooperative_adviser::public_view::hanabi
            };
            run_match(
                &model,
                &mut state,
                &mut agents,
                RunOptions {
                    settings,
                    agent_seeds: seeds,
                    advice,
                },
                projector,
                |state| format!("{:?}", state.chance_snapshot()),
            )
        }
        Game::Pandemic => {
            let model = pandemic::PandemicForwardModel;
            let parameters = pandemic::Parameters {
                seed: settings.seed,
                hands: if settings.closed_hands {
                    pandemic::HandVisibility::Closed
                } else {
                    pandemic::HandVisibility::Open
                },
                ..Default::default()
            };
            let mut state = model.init_state(&parameters, settings.players)?;
            let generated = if let Some(local) = local_model {
                Some(local.advise(
                    Game::Pandemic,
                    &tag_cooperative_adviser::public_view::pandemic(&state)?,
                    settings.seed,
                )?)
            } else {
                ruleset
                    .map(|name| {
                        generate(
                            named(Game::Pandemic, name)?.as_ref(),
                            &SharedObservation::from_pandemic(&state)?,
                        )
                    })
                    .transpose()?
            };
            let advice = advice.or(generated.as_ref());
            let projector = if advice.is_some_and(|a| a.public_view_version == 1) {
                tag_cooperative_adviser::pandemic_public
            } else {
                tag_cooperative_adviser::public_view::pandemic
            };
            run_match(
                &model,
                &mut state,
                &mut agents,
                RunOptions {
                    settings,
                    agent_seeds: seeds,
                    advice,
                },
                projector,
                |state| format!("{:?}", state.chance_snapshot()),
            )
        }
    }
}
