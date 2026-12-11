"""Hanabi permitted inputs, fixed actions and exact learner episode parity."""
import json
import unittest
import numpy as np
import tag_rust as tag
from tag_rust import _engine
from tag_rust.gym import GameEnv
from tag_rust.gym_batch import GameEnvBatch


class HanabiOperations(unittest.TestCase):
    def test_permitted_arrays_and_action_masks_at_every_seat_count(self):
        for players in range(2,6):
            with self.subTest(players=players), tag.create("hanabi",{"seed":41,"first_player":1},players=players) as game:
                self.assertEqual(game.seed,41)
                self.assertEqual(game.spec().actions.size,10+players*10)
                for seat in range(players):
                    view=game.observe(seat,("hands","knowledge","context"))
                    hands=view.payloads["hands"]
                    self.assertTrue((hands[seat,:,:2]==0).all())
                    self.assertEqual(int(hands[seat,:,2].sum()),5 if players<=3 else 4)
                    self.assertEqual(len(view.offered_action_ids),int(view.action_mask.sum()))
                    self.assertTrue(view.action_mask[view.offered_action_ids].all())
                    if seat!=1:self.assertEqual(len(view.offered_action_ids),0)
                action=int(game.observe(1,()).offered_action_ids[0])
                copy=game.clone()
                try:
                    game.apply(action,position=game.position)
                    copy.apply(action,position=copy.position)
                    np.testing.assert_array_equal(game.observe(0,("context",)).payloads["context"],
                                                  copy.observe(0,("context",)).payloads["context"])
                finally: copy.close()

    def test_native_mcts_and_teammate_lineup(self):
        with tag.create("hanabi",{"seed":42},players=2) as game:
            configuration={"schema_version":1,"seed":17,"rollout_length":0,"budgets":{"iterations":8},
                           "value_completion":"require_full_vector","state_evaluator":{"name":"game_heuristic"}}
            with tag.MctsSearch(game,configuration) as search,tag.MctsBatch([search]) as batch:
                result,=batch.run()
            self.assertIn(result["action_id"],game.observe(game.next_player,()).offered_action_ids)
            lineup=_engine.NativeOpponents(game._native,0,json.dumps([None,{"type":"random","seed":19}]))
            first=game.observe(0,())
            lineup.apply_candidate(game._native,int(first.offered_action_ids[0]),first.position)
            progress=json.loads(lineup.advance(game._native,10,True))
            self.assertNotEqual(progress["reason"],"failure",progress)
            self.assertTrue(any(action["actor"]==1 for action in progress["actions"]))


class HanabiEpisodes(unittest.TestCase):
    def test_single_and_batch_steps_match_with_shared_terminal_reward(self):
        batched=[GameEnv("hanabi",players=3,learner=seat,opponent="random") for seat in range(3)]
        singles=[GameEnv("hanabi",players=3,learner=seat,opponent="random") for seat in range(3)]
        batch=GameEnvBatch(batched)
        try:
            result=batch.reset(seeds=[51,52,53])
            reference=[env.reset(seed=51+i) for i,env in enumerate(singles)]
            active=[True]*3
            for _ in range(100):
                actions=[int(np.flatnonzero(reference[i][0]["action_mask"])[0]) if active[i] else None for i in range(3)]
                if all(action is None for action in actions):break
                expected=[None if action is None else singles[i].step(action) for i,action in enumerate(actions)]
                result=batch.step(actions)
                for i,item in enumerate(expected):
                    if item is None:continue
                    observation,reward,terminated,truncated,info=item
                    self.assertTrue(result.valid[i])
                    for name in observation:np.testing.assert_array_equal(result.observations[name][i],observation[name])
                    self.assertEqual((float(result.rewards[i]),bool(result.terminated[i]),bool(result.truncated[i])),
                                     (reward,terminated,truncated))
                    self.assertEqual(result.infos[i]["environment_seed"],info["environment_seed"])
                    reference[i]=(observation,info)
                    active[i]=not(terminated or truncated)
                    if terminated:self.assertTrue(-1.<=reward<=1.)
            self.assertFalse(any(active),"Hanabi episodes did not finish")
        finally:
            batch.close()
            for env in batched+singles:env.close()


if __name__=="__main__":unittest.main()
