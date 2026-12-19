use tag_cooperative_adviser::rules::{AdviceRules, BasicRules, SharedObservation, generate};
use tag_cooperative_adviser::{Game, Result};
use tag_rust::core::random::SimulationRng;
use tag_rust::core::simulation::SimulationModel;
use tag_rust::core::{ForwardModel, PlayerId};
use tag_rust::games::{hanabi, pandemic, thegame};

#[test]
fn rules_read_shared_facts_without_sampled_hidden_cards() -> Result<()> {
    let model = thegame::TheGameForwardModel;
    let state = model.init_state(&thegame::Parameters::default(), 2)?;
    let common = SharedObservation::from_thegame(&state)?;
    let observed = model.observe(&state, PlayerId::new(0))?;
    let fork = model.simulation_fork(&observed, &mut SimulationRng::new(8))?;
    assert_eq!(
        common.data(),
        SharedObservation::from_thegame(&fork)?.data()
    );
    assert!(common.data().get("hand").is_none());
    let advice = generate(&BasicRules(Game::TheGame), &common)?;
    assert!(advice.text.contains("draw pile"));
    assert_eq!(advice.public_view_version, 2);

    let model = hanabi::HanabiForwardModel;
    let state = model.init_state(&hanabi::Parameters::default(), 2)?;
    let common = SharedObservation::from_hanabi(&state)?;
    for seat in 0..2 {
        let seat_view = model.observe(&state, PlayerId::new(seat))?;
        assert_eq!(
            common.data(),
            &tag_cooperative_adviser::public_view::hanabi_observation(&seat_view)?
        );
    }
    let observed = model.observe(&state, PlayerId::new(0))?;
    let fork = model.simulation_fork(&observed, &mut SimulationRng::new(8))?;
    assert_eq!(common.data(), SharedObservation::from_hanabi(&fork)?.data());
    assert!(common.data().get("hands").is_none());
    assert!(common.data().get("hand_knowledge").is_some());
    assert!(
        generate(&BasicRules(Game::Hanabi), &common)?
            .text
            .contains("clue tokens")
    );
    let before = generate(&BasicRules(Game::Hanabi), &common)?.text;
    let mut after_state = state.clone();
    let clue = model
        .available_actions(&after_state, PlayerId::new(0))?
        .into_iter()
        .find(|action| matches!(action, hanabi::Action::Clue { .. }))
        .expect("an opening clue is legal");
    model.next(&mut after_state, PlayerId::new(0), &clue)?;
    let after = generate(
        &BasicRules(Game::Hanabi),
        &SharedObservation::from_hanabi(&after_state)?,
    )?
    .text;
    assert_ne!(before, after);

    let model = pandemic::PandemicForwardModel;
    for hands in [
        pandemic::HandVisibility::Open,
        pandemic::HandVisibility::Closed,
    ] {
        let state = model.init_state(
            &pandemic::Parameters {
                hands,
                ..Default::default()
            },
            2,
        )?;
        let common = SharedObservation::from_pandemic(&state)?;
        for seat in 0..2 {
            let seat_view = model.observe(&state, PlayerId::new(seat))?;
            assert_eq!(
                common.data(),
                &tag_cooperative_adviser::public_view::pandemic_observation(&seat_view)?
            );
        }
        let observed = model.observe(&state, PlayerId::new(0))?;
        let fork = model.simulation_fork(&observed, &mut SimulationRng::new(8))?;
        assert_eq!(
            common.data(),
            SharedObservation::from_pandemic(&fork)?.data()
        );
        assert!(common.data().get("known_infection_top").is_none());
        assert_eq!(
            common.data()["open_hands"].is_null(),
            hands == pandemic::HandVisibility::Closed
        );
        assert!(
            generate(&BasicRules(Game::Pandemic), &common)?
                .text
                .contains("outbreak count")
        );
    }
    Ok(())
}

struct WrongGame;
impl AdviceRules for WrongGame {
    fn game(&self) -> Game {
        Game::Hanabi
    }
    fn source_id(&self) -> &'static str {
        "rules:wrong"
    }
    fn advise(&self, _: &SharedObservation) -> Result<String> {
        Ok("Wrong".into())
    }
}

#[test]
fn rules_cannot_use_another_games_observation() -> Result<()> {
    let model = thegame::TheGameForwardModel;
    let state = model.init_state(&thegame::Parameters::default(), 2)?;
    let common = SharedObservation::from_thegame(&state)?;
    assert!(generate(&WrongGame, &common).is_err());
    Ok(())
}
