"""Gale v2 regressions. Replay fixtures stay in the ignored replays folder."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'build/canopy/runtime'
REPLAYS = ROOT / 'replays/gale_v2'


class GaleV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT / 'vendor/cg').is_dir() or not (RUNTIME / 'model.pt').exists():
            raise unittest.SkipTest('restore the simulator and Canopy runtime')
        with patch.object(sys, 'path', [str(ROOT / 'tools'), *sys.path]):
            import gale_replay
            import gale_v2
            import gale_opponents
        cls.replay = gale_replay
        cls.game = gale_v2
        cls.opponents = gale_opponents
        gale_replay.torch.set_num_threads(1)

    def test_fan_call_preserves_draw_engine(self):
        us = dict(active=[dict(id=174)], bench=[dict(id=848)], benchMax=5, hand=[])
        sel = dict(deck=[dict(id=i) for i in (305, 305, 305, 848)],
                   option=[dict(index=i) for i in range(4)])
        self.assertEqual(self.game.fan_call(sel, us, [0, 1, 2]), [3, 1, 2])
        self.assertEqual(self.game.fan_call(sel, us, [0, 1]), [0, 1])
        us['bench'].append(dict(id=848))
        self.assertEqual(self.game.fan_call(sel, us, [0, 1, 2]), [0, 1, 2])

    def test_froslass_requires_water_and_counts_bench(self):
        us = dict(active=[dict(id=174, hp=70)], bench=[dict(id=849, hp=330)])
        enemy = dict(active=[dict(id=861, energies=[0])], bench=[])
        self.assertFalse(self.game.ready_froslass(enemy))
        enemy['active'][0]['energies'] = [3]
        self.assertTrue(self.game.ready_froslass(enemy))
        self.assertFalse(self.game.exposed(us, 6))
        self.assertTrue(self.game.exposed(us, 7))
        us['bench'][0]['hp'] = 200
        self.assertTrue(self.game.exposed(us, 4))

    def test_no_hilda_commitment_without_a_known_target_and_retreat(self):
        us = dict(handCount=6, hand=[dict(id=1225)] + [dict(id=11)] * 5,
                  active=[dict(id=849, hp=100)], bench=[
                      dict(id=66), dict(id=848, energies=[11], appearThisTurn=False)])
        opts = [dict(type=10, area=5, index=0), dict(type=7, index=0), dict(type=12)]
        tracker = SimpleNamespace(my_prize_known=None, my_unseen=lambda: {849: 1})
        plan = self.game.start_pivot
        self.assertIsNone(plan(us, dict(option=opts), [0], tracker))
        tracker.my_prize_known = {849: 1}
        self.assertIsNone(plan(us, dict(option=opts), [0], tracker))
        tracker.my_prize_known = {849: 0}
        self.assertIsNone(plan(us, dict(option=opts[:2]), [0], tracker))
        self.assertEqual(plan(us, dict(option=opts), [0], tracker), 1)
        us['bench'][1]['appearThisTurn'] = True
        self.assertIsNone(plan(us, dict(option=opts), [0], tracker))

    def test_prize_draw_changes_hand_threshold(self):
        g = self.game
        opts = [dict(type=13, attackId=1225),
                dict(type=8, index=0, inPlayArea=4, inPlayIndex=0)]
        us = dict(active=[dict(id=849, hp=330, energies=[3])], bench=[],
                  hand=[dict(id=11)], handCount=5, confused=False, prize=[None]*3)
        obs = dict(current=dict(yourIndex=0, players=[us, {}]),
                   select=dict(option=opts), search_begin_input='test')
        bot = SimpleNamespace(_determinize=lambda o: ([], None))
        after = dict(current=dict(yourIndex=0, result=-1),
                     select=dict(context=7, maxCount=2, option=[dict(area=6)]*3))
        with patch.multiple(g, search_begin_raw=lambda *_: dict(searchId=0),
                            search_step_raw=lambda *_: dict(observation=after),
                            search_end=lambda: None):
            self.assertEqual(g.reduce_exposure(bot, obs, [0]), [1])
            us['prize'] = [None]*2
            self.assertEqual(g.reduce_exposure(bot, obs, [0]), [0])
            us['prize'] = [None]*3
            us['handCount'] = 4
            self.assertEqual(g.reduce_exposure(bot, obs, [0]), [0])

    def test_proxy_finds_metang_and_excadrill(self):
        sel = dict(context=7, effect=dict(id=547), maxCount=2,
                   deck=[dict(id=x) for x in (1331, 86, 1406, 86)],
                   option=[dict(area=1, index=i) for i in range(4)])
        us = dict(active=[dict(id=1387)], bench=[dict(id=85)], hand=[])
        obs = dict(current=dict(yourIndex=0, players=[us, {}]), select=sel)
        self.assertEqual(self.opponents.metal_choice(obs, [0, 1]), [2, 1])
        us['hand'] = [dict(id=1406)]
        self.assertEqual(self.opponents.metal_choice(obs, [0, 1]), [1, 3])

    def test_early_target_is_sole_evolution_source(self):
        enemy = dict(active=[dict(id=547)], bench=[dict(id=1387)])
        self.assertEqual(self.game.disruption_target(enemy), 1387)
        for other in (1387, 1406):
            enemy['bench'] = [dict(id=1387), dict(id=other)]
            self.assertIsNone(self.game.disruption_target(enemy))

    def test_disruption_requires_confirmed_knockout(self):
        game = self.game
        def mon(cid):
            return dict(id=cid, serial=cid, hp=70, energies=[])

        us = dict(active=[mon(174)], bench=[], hand=[dict(id=1182)],
                  prize=[None]*6, asleep=False, confused=False)
        enemy = dict(active=[mon(547)], bench=[mon(1387)])
        cur = dict(players=[us, enemy], yourIndex=0, turn=2, stadium=[dict(id=1264)], result=-1)
        action = dict(context=0, option=[dict(type=7, index=0)])
        start = dict(current=cur, select=action, search_begin_input='fixture')
        boss = dict(context=3, maxCount=1, option=[dict(type=3, area=5, index=0, playerIndex=1)])
        switched = dict(cur, players=[us, dict(active=enemy['bench'], bench=enemy['active'])])
        attack = dict(context=0, option=[dict(type=13, attackId=230)])
        prize = dict(context=7, option=[dict(area=6)], maxCount=1)
        bot = SimpleNamespace(_determinize=lambda _: ([], None))
        for prompt, expected in ((prize, 3), (None, 0)):
            states = [start, dict(current=cur, select=boss), dict(current=switched, select=attack),
                      dict(current=switched, select=prompt)]
            def state(i):
                return dict(observation=states[i], searchId=i)
            with patch.multiple(game, search_begin_raw=lambda *_: state(0),
                                search_step_raw=lambda i, _: state(i+1), search_end=lambda: None):
                self.assertEqual(len(game.finish(bot, start, target=1387)), expected)

    def test_recorded_decisions(self):
        bot = self.game.GaleV2(RUNTIME, ROOT / 'bots/gale_v2/deck.csv')
        for eid, step in self.replay.CASES.items():
            with self.subTest(episode=eid):
                try:
                    data = self.replay.load(REPLAYS, eid)
                except FileNotFoundError:
                    self.skipTest(f'optional Kaggle replay {eid} missing')
                result, actions = self.replay.branch(bot, data, step)
                if eid == 131079654:
                    self.assertEqual(result, (False, 5, 330, 80))
                    self.assertEqual(actions[0][2], 1225)
                else:
                    self.assertTrue(result[0])
                    self.assertEqual(actions[0][2], 1182)
                self.assertEqual((bot.failures, bot.search_errors, bot.rescues), (0, 0, 0))
