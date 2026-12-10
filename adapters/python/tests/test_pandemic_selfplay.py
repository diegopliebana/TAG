"""Complete-game Pandemic training contracts across supported setups."""
import tempfile
import unittest
from pathlib import Path

from tag_rust.engine.api import create
from tag_rust.learning.artifacts import load_model
from tag_rust.learning.selfplay import SelfPlaySession, SelfPlaySettings, evaluate_model, load_checkpoint, save_checkpoint
from tag_rust.learning.selfplay.collection import collect_games, move_settings, neural_evaluator, start_search
from tag_rust.learning.snapshot import FrozenModel
from tag_rust.search.mcts import MctsBatch


def complete_cycle_resume_and_export(tmp_path, players, hands):
    settings = SelfPlaySettings.load("examples/selfplay/pandemic.json").document()
    settings.update(players=players, parameters={"hands": hands}, seed=100 + players)
    settings["model"]["hidden_sizes"] = [2]
    settings["output"] = {}
    session = SelfPlaySession(settings)
    report = session.run_cycle()
    assert report["games"][0]["outcomes"] in ([1] * players, [3] * players)
    assert report["games"][0]["game_seed"] == session.history[0]["games"][0]["game_seed"]
    assert len(report["optimization"]) == 1
    assert report["combined"]["games"] == players
    first = session.buffer.positions[0]
    assert len(first.observations) == 1
    assert first.observations[0].observer == first.actor
    assert first.terminal_values.tolist() in ([1.0] * players, [-1.0] * players)
    assert first.policy[~first.observations[0].action_mask].sum() == 0
    if hands == "Closed":
        hidden = first.observations[0].payloads["hands"].reshape(players, 53)
        assert all((hidden[seat] == -1).all() for seat in range(players) if seat != first.actor)
    checkpoint = tmp_path / "session.pt"
    save_checkpoint(checkpoint, session)
    restored = load_checkpoint(checkpoint)
    assert restored.history == session.history
    assert restored.buffer.digest() == session.buffer.digest()
    model_path = tmp_path / "model.json"
    from tag_rust.learning.artifacts import save_model
    save_model(model_path, session.model, provenance=session.provenance())
    loaded = load_model(model_path)
    assert FrozenModel(loaded).identity == FrozenModel(session.model).identity
    assert model_path.stat().st_size < 10 * 1024 * 1024
    evaluator = neural_evaluator(FrozenModel(loaded))
    with create("pandemic", {"seed": 600 + players, "hands": hands}, players=players) as game:
        saw_search = False
        for ply in range(players + 1):
            configuration = move_settings(session.settings, 0, ply, phase="evaluation", evaluation=True)
            with start_search(game, session.settings, configuration, evaluator) as search:
                with MctsBatch([search]) as batch:
                    report, = batch.run()
                    assert not batch.errors
                saw_search |= report["counters"]["completed_iterations"] > 0
                game.apply(report["action_id"], position=search.position)
        assert saw_search


def game_seed_schedule_is_independent_of_parallel_games():
    settings = SelfPlaySettings.load("examples/selfplay/pandemic.json").document()
    settings.update(games_per_cycle=2, seed=71, output={})
    settings["model"]["hidden_sizes"] = [2]
    single = SelfPlaySession(settings)
    settings["parallel_games"] = 2
    parallel = SelfPlaySession(settings)
    one = collect_games(single.settings, FrozenModel(single.model))
    two = collect_games(parallel.settings, FrozenModel(parallel.model))
    assert [(g.game_seed, g.outcomes, [p.action for p in g.positions]) for g in one.games] == [
        (g.game_seed, g.outcomes, [p.action for p in g.positions]) for g in two.games
    ]


class PandemicSelfPlayTests(unittest.TestCase):
    def test_supported_setups_complete_and_resume(self):
        for players in (2, 3, 4):
            for hands in ("Open", "Closed"):
                with self.subTest(players=players, hands=hands), tempfile.TemporaryDirectory() as directory:
                    complete_cycle_resume_and_export(Path(directory), players, hands)

    def test_parallelism_keeps_game_schedule(self):
        game_seed_schedule_is_independent_of_parallel_games()

    def test_native_teammates_and_deal_relative_rotation(self):
        base = SelfPlaySettings.load("examples/selfplay/pandemic.json").document()
        base["model"]["hidden_sizes"] = [2]
        base["output"] = {}
        for kind in ("random", "osla", "mcts"):
            settings = {**base, "evaluation": {"enabled": True, "games": 2,
                "opponent": {"name": kind, "agent": {"type": kind}}, "max_actions": 1024}}
            session = SelfPlaySession(settings)
            report = evaluate_model(session.settings, FrozenModel(session.model))
            self.assertEqual(report["completed_games"], 2)
            self.assertEqual(report["failed_games"], 0)
            self.assertEqual([row["candidate_seat"] for row in report["games"]], [0, 1])
            self.assertEqual([row["candidate_relative_position"] for row in report["games"]], [0, 1])
        for players in (3, 4):
            agents = [{"name": f"teammate-{i}", "agent": {"type": "random"}}
                      for i in range(players-1)]
            settings = {**base, "players": players, "evaluation": {"enabled": True,
                "games": players, "opponents": agents, "max_actions": 5}}
            session = SelfPlaySession(settings)
            report = evaluate_model(session.settings, FrozenModel(session.model))
            self.assertEqual(report["truncated_games"], players)
            self.assertEqual(report["combined"]["games"], 0)
            self.assertEqual({row["candidate_seat"] for row in report["games"]}, set(range(players)))
            self.assertEqual({row["candidate_relative_position"] for row in report["games"]}, set(range(players)))

    def test_completed_cycle_resume_matches_continuous_run(self):
        settings = SelfPlaySettings.load("examples/selfplay/pandemic.json").document()
        settings.update(cycles=2, seed=91, output={})
        settings["model"]["hidden_sizes"] = [2]
        continuous = SelfPlaySession(settings)
        list(continuous.run())
        partial = SelfPlaySession(settings)
        partial.run_cycle()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "resume.pt"
            save_checkpoint(path, partial)
            resumed = load_checkpoint(path)
            resumed.run_cycle()
        self.assertEqual(FrozenModel(continuous.model).identity, FrozenModel(resumed.model).identity)
        self.assertEqual(continuous.buffer.digest(), resumed.buffer.digest())
        self.assertEqual(
            [(g["game_seed"], g["actions"], g["outcomes"]) for r in continuous.history for g in r["games"]],
            [(g["game_seed"], g["actions"], g["outcomes"]) for r in resumed.history for g in r["games"]],
        )


if __name__ == "__main__":
    unittest.main()
