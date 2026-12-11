"""Hanabi score targets, completed-cycle continuation and frozen team evaluation."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
from tag_rust.learning.artifacts import load_model,save_model
from tag_rust.learning.selfplay import SelfPlaySettings,SelfPlaySession,evaluate_model,load_checkpoint,save_checkpoint
from tag_rust.learning.selfplay.collection import collect_games,hanabi_rewards
from tag_rust.learning.selfplay.seeds import game_parameters
from tag_rust.learning.snapshot import FrozenModel


def settings(players=2,**changes):
    document=SelfPlaySettings.load("examples/selfplay/hanabi.json").document()
    document.update(players=players,cycles=2,output={})
    document["model"]["hidden_sizes"]=[2]
    document.update(changes)
    return SelfPlaySettings.from_dict(document)


class HanabiSelfPlay(unittest.TestCase):
    def test_seed_rotation_and_invalid_value_setup(self):
        for players in range(2,6):
            configured=settings(players)
            self.assertEqual([game_parameters(configured,i)["first_player"] for i in range(players)],list(range(players)))
        for change in ({"parameters":{"seed":1}},{"model":{"value_output":"observer"}},
                       {"evaluation":{"enabled":True,"ranking":"score"}}):
            with self.assertRaises(ValueError):settings(**change)

    def test_complete_games_score_targets_and_parallel_trace(self):
        for players in (2,3,5):
            with self.subTest(players=players):
                configured=settings(players,games_per_cycle=2)
                session=SelfPlaySession(configured)
                snapshot=FrozenModel(session.model)
                single=collect_games(configured,snapshot)
                parallel=collect_games(replace(configured,parallel_games=2),snapshot)
                def trace(group):
                    return [(g.game_seed,g.outcomes,g.score,[p.action for p in g.positions]) for g in group.games]
                self.assertEqual(trace(single),trace(parallel))
                for game in single.games:
                    self.assertTrue(0<=game.score<=25)
                    self.assertEqual(len(set(game.outcomes)),1)
                    for position in game.positions:
                        observation,=position.observations
                        self.assertEqual(observation.observer,position.actor)
                        hands=observation.payloads["hands"]
                        self.assertTrue((hands[position.actor,:,:2]==0).all())
                        self.assertFalse(position.policy[~observation.action_mask].any())
                        np.testing.assert_array_equal(position.terminal_values,hanabi_rewards(game.score,players))

    def test_train_checkpoint_exact_resume_export_and_evaluation(self):
        configured=settings(2,evaluation={"enabled":True,"games":2,
            "opponent":{"name":"random","agent":{"type":"random"}},"max_actions":200})
        continuous=SelfPlaySession(configured)
        list(continuous.run())
        partial=SelfPlaySession(configured)
        first=partial.run_cycle()
        self.assertIn("average_score",first["combined"])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"checkpoint.pt"
            save_checkpoint(path,partial)
            resumed=load_checkpoint(path)
            resumed.run_cycle()
            self.assertEqual(FrozenModel(continuous.model).identity,FrozenModel(resumed.model).identity)
            self.assertEqual(continuous.buffer.digest(),resumed.buffer.digest())
            model_path=Path(directory)/"model.json"
            save_model(model_path,resumed.model,provenance=resumed.provenance())
            loaded=load_model(model_path)
            self.assertEqual(FrozenModel(loaded).identity,FrozenModel(resumed.model).identity)
            report=evaluate_model(configured,FrozenModel(loaded))
            self.assertEqual(report["completed_games"],2)
            self.assertEqual(report["failed_games"],0)
            self.assertEqual([row["candidate_seat"] for row in report["games"]],[0,1])
            self.assertTrue(all(row["score"]==row["scores"][0] for row in report["games"]))
            self.assertIsNotNone(report["combined"]["average_score"])
            limited=replace(configured,evaluation=replace(configured.evaluation,max_actions=1))
            truncated=evaluate_model(limited,FrozenModel(loaded))
            self.assertEqual(truncated["truncated_games"],2)

    def test_mixed_native_teammates_rotate_candidate_seats(self):
        configured=settings(3,evaluation={"enabled":True,"games":3,"max_actions":200,
            "opponents":[{"name":"random-teammate","agent":{"type":"random"}},
                         {"name":"sampled-search-teammate","agent":{"type":"mcts",
                          "config":{"schema_version":1,"rollout_length":0,
                                    "budgets":{"iterations":2},"value_completion":"require_full_vector"}}}]})
        session=SelfPlaySession(configured)
        report=evaluate_model(configured,FrozenModel(session.model))
        self.assertEqual(report["completed_games"],3)
        self.assertEqual(report["failed_games"],0)
        self.assertEqual([row["candidate_seat"] for row in report["games"]],[0,1,2])
        self.assertTrue(all(row["first_player"]==0 for row in report["games"]))
        self.assertTrue(all(len(set(row["outcomes"]))==1 for row in report["games"]))
        self.assertIsNotNone(report["combined"]["average_score"])


if __name__=="__main__":unittest.main()
