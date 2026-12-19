use tag_cooperative_adviser::consumer::{
    AdviceInterpreter, AdvisedAgent, StoreOnly, deliver_to_all, run_match_advised,
};
use tag_cooperative_adviser::{
    Advice, Game, MatchSettings, Result, RunOptions, agent_seed, digest, run_match,
};
use tag_rust::agents::{Agent, RandomAgent};
use tag_rust::core::checkpoint::Checkpoint;
use tag_rust::core::random::AgentRng;
use tag_rust::core::{ForwardModel, PlayerId};
use tag_rust::games::thegame;

struct ChoiceAgent {
    rng: AgentRng,
    choose_last: bool,
}
impl ChoiceAgent {
    fn new(seed: u64) -> Self {
        Self {
            rng: AgentRng::new(seed),
            choose_last: false,
        }
    }
}
impl Agent<thegame::TheGameForwardModel> for ChoiceAgent {
    type Error = std::io::Error;
    fn rng(&self) -> &AgentRng {
        &self.rng
    }
    fn rng_mut(&mut self) -> &mut AgentRng {
        &mut self.rng
    }
    fn choose(
        &mut self,
        _: &thegame::TheGameForwardModel,
        _: PlayerId,
        _: &thegame::Observation,
        actions: &[thegame::Action],
    ) -> std::result::Result<usize, Self::Error> {
        Ok(if self.choose_last {
            actions.len() - 1
        } else {
            0
        })
    }
}
struct ChoiceInterpreter;
impl AdviceInterpreter<ChoiceAgent> for ChoiceInterpreter {
    type Update = bool;
    fn prepare(&self, text: &str, _: &ChoiceAgent) -> Result<bool> {
        match text {
            "choose last" => Ok(true),
            "choose first" => Ok(false),
            _ => Err("unrecognized advice".into()),
        }
    }
    fn apply(&mut self, agent: &mut ChoiceAgent, update: bool) {
        agent.choose_last = update;
    }
}

#[test]
fn advice_reaches_each_agent_and_changes_its_choice() -> Result<()> {
    let model = thegame::TheGameForwardModel;
    let settings = MatchSettings {
        game: Game::TheGame,
        players: 2,
        seed: 41,
        closed_hands: false,
    };
    let seeds = vec![agent_seed(41, 0), agent_seed(41, 1)];
    let initial = model.init_state(
        &thegame::Parameters {
            seed: 41,
            ..Default::default()
        },
        2,
    )?;
    let mut baseline_state = initial.clone();
    let mut baseline = seeds
        .iter()
        .copied()
        .map(ChoiceAgent::new)
        .collect::<Vec<_>>();
    let baseline_trace = run_match(
        &model,
        &mut baseline_state,
        &mut baseline,
        RunOptions {
            settings: settings.clone(),
            agent_seeds: seeds.clone(),
            advice: None,
        },
        tag_cooperative_adviser::public_view::thegame,
        |s| format!("{:?}", s.chance_snapshot()),
    )?;

    let mut advised_state = initial;
    let mut advised = seeds
        .iter()
        .copied()
        .map(|seed| AdvisedAgent::new(ChoiceAgent::new(seed), ChoiceInterpreter))
        .collect::<Vec<_>>();
    let advice = Advice {
        text: "choose last".into(),
        source: "fixture".into(),
        content_digest: digest(b"choose last"),
        public_view_version: 2,
    };
    let trace = run_match_advised(
        &model,
        &mut advised_state,
        &mut advised,
        RunOptions {
            settings,
            agent_seeds: seeds,
            advice: Some(&advice),
        },
        tag_cooperative_adviser::public_view::thegame,
        |s| format!("{:?}", s.chance_snapshot()),
    )?;
    assert_ne!(baseline_trace.moves[0].action, trace.moves[0].action);
    assert_eq!(trace.advice.as_ref().unwrap().text, "choose last");
    assert!(
        advised
            .iter()
            .all(|seat| seat.received_text() == Some("choose last") && seat.agent().choose_last)
    );
    Ok(())
}

#[test]
fn invalid_advice_does_not_update_any_seat() -> Result<()> {
    let mut seats = [
        AdvisedAgent::new(ChoiceAgent::new(1), ChoiceInterpreter),
        AdvisedAgent::new(ChoiceAgent::new(2), ChoiceInterpreter),
    ];
    let before = seats
        .iter()
        .map(|seat| seat.agent().rng.snapshot())
        .collect::<Vec<_>>();
    assert!(deliver_to_all(&mut seats, "unclear advice").is_err());
    assert!(
        seats
            .iter()
            .all(|seat| seat.received_text().is_none() && !seat.agent().choose_last)
    );
    assert_eq!(
        before,
        seats
            .iter()
            .map(|seat| seat.agent().rng.snapshot())
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn same_receiver_contract_accepts_another_agent_type() -> Result<()> {
    let mut random = [AdvisedAgent::new(RandomAgent::new(3), StoreOnly)];
    deliver_to_all(&mut random, "shared advice")?;
    assert_eq!(random[0].received_text(), Some("shared advice"));
    Ok(())
}
