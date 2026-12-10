"""Pandemic permitted Python operations and learner-step episodes."""
import importlib.util
import json
import unittest

import numpy as np
import tag_rust as tag
from tag_rust import _engine

HAS_GYM = importlib.util.find_spec("gymnasium") is not None
if HAS_GYM:
    from tag_rust.gym import GameEnv


class PandemicOperations(unittest.TestCase):
    def test_seeded_closed_hand_view_and_action_mask(self):
        with tag.create("pandemic", {"seed": 41, "hands": "Closed"}, players=3) as game:
            self.assertEqual(game.spec().identity.game, "pandemic")
            self.assertEqual(game.seed, 41)
            actor = game.next_player
            view = game.observe(actor)
            self.assertEqual(view.payloads["hands"].shape, (3, 53))
            for seat in range(3):
                if seat != actor:
                    np.testing.assert_array_equal(view.payloads["hands"][seat], -np.ones(53))
            self.assertTrue(view.offered_action_ids.size)
            self.assertTrue(np.all(view.action_mask[view.offered_action_ids]))
            game.apply(int(view.offered_action_ids[0]), position=game.position)

    def test_native_and_grouped_python_mcts_use_permitted_values(self):
        class TeamValue:
            identity = "pandemic-test-team-value"
            payloads = ("context",)

            def validate(self, spec, kind, observers, completion):
                assert spec.identity.game == "pandemic"
                assert kind == "values"
                assert observers == "deciding_player"
                assert completion == "require_full_vector"

            def evaluate(self, requests, *, max_bytes):
                return [tag.MctsResponse.for_request(request, [0.25, 0.25])
                        for request in requests]

        with tag.create("pandemic", {"seed": 41, "hands": "Closed"}, players=2) as game:
            for _ in range(2):
                actor = game.next_player
                view = game.observe(actor, ())
                game.apply(int(view.offered_action_ids[0]), position=game.position)
            settings = {"schema_version": 1, "seed": 77, "rollout_length": 0,
                        "budgets": {"iterations": 8},
                        "state_evaluator": {"name": "game_heuristic"}}
            with tag.MctsSearch(game, settings) as search, tag.MctsBatch([search]) as batch:
                native = batch.run()[0]
            self.assertIn(native["action_id"], game.observe(game.next_player).offered_action_ids)

            settings["state_evaluator"] = {"name": "external_value"}
            evaluator = TeamValue()
            with tag.MctsSearch(game, settings, bindings={"external_value": evaluator}) as search, \
                 tag.MctsBatch([search]) as batch:
                grouped = batch.run()[0]
            self.assertIn(grouped["action_id"], game.observe(game.next_player).offered_action_ids)
            self.assertGreater(grouped["counters"]["completed_iterations"], 0, grouped)

    def test_native_opponent_lineup_advances_another_seat(self):
        with tag.create("pandemic", {"seed": 41, "hands": "Closed"}, players=2) as game:
            lineup = _engine.NativeOpponents(
                game._native, 0, json.dumps([None, {"type": "random", "seed": 19}]))
            advanced = False
            for _ in range(8):
                progress = json.loads(lineup.advance(game._native, 10, True))
                self.assertNotEqual(progress["reason"], "failure", progress)
                advanced |= any(action["actor"] == 1 for action in progress["actions"])
                if advanced:
                    break
                self.assertEqual(progress["reason"], "candidate")
                view = game.observe(0, ())
                lineup.apply_candidate(game._native, int(view.offered_action_ids[0]), view.position)
            self.assertTrue(advanced)


@unittest.skipUnless(HAS_GYM, "optional Gymnasium not installed")
class PandemicEpisodes(unittest.TestCase):
    def test_single_learner_steps_replay_and_share_team_reward(self):
        with GameEnv("pandemic", {"hands": "Closed"}, players=3, learner=2) as first, \
             GameEnv("pandemic", {"hands": "Closed"}, players=3, learner=2) as replay:
            a, info_a = first.reset(seed=51)
            b, info_b = replay.reset(seed=51)
            self.assertEqual(info_a["environment_seed"], info_b["environment_seed"])
            for _ in range(2000):
                for key in a:
                    np.testing.assert_array_equal(a[key], b[key])
                action = int(np.flatnonzero(a["action_mask"])[0])
                a, reward_a, ended_a, truncated_a, info_a = first.step(action)
                b, reward_b, ended_b, truncated_b, info_b = replay.step(action)
                self.assertEqual((reward_a, ended_a, truncated_a), (reward_b, ended_b, truncated_b))
                if ended_a or truncated_a:
                    self.assertTrue(ended_a)
                    self.assertIn(reward_a, (-1.0, 1.0))
                    break
            else:
                self.fail("Pandemic episode did not end")


if __name__ == "__main__":
    unittest.main()
