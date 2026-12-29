"""Counter allocation, search guards and game-state isolation for Wisp."""
from collections import Counter
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
BOT = ROOT/'bots/wisp'
RUNTIME = ROOT/'build/canopy/runtime'
with patch.object(sys, 'path', [str(BOT), *sys.path]):
    import spread


def target(cid, hp, *energy):
    return dict(id=cid, hp=hp, serial=cid, energies=list(energy),
                energyCards=[dict(id=i) for i in energy])


def dive(*mons, budget=6):
    sel = dict(context=14, remainDamageCounter=budget,
               option=[dict(area=5, playerIndex=1, index=i, type=3) for i in range(len(mons))])
    us = dict(active=[target(121, 320)], bench=[], hand=[])
    foe = dict(active=[target(150, 130)], bench=list(mons))
    return dict(select=sel, current=dict(players=[us, foe], yourIndex=0, turn=5, stadium=[]))


class WispSpreadTests(unittest.TestCase):
    def test_split_two_knockouts(self):
        obs = dive(target(92, 40), target(235, 20), target(96, 210))
        self.assertEqual(Counter(spread.allocation(obs, {96: 2})), {0: 4, 1: 2})

    def test_avoid_immunity_and_waste(self):
        obs = dive(target(848, 10, 11), target(92, 40), target(96, 210))
        self.assertEqual(Counter(spread.allocation(obs, {96: 2})), {1: 4, 2: 2})
        obs['current']['stadium'] = [dict(id=1264)]
        self.assertEqual(spread.allocation(obs, {}), [])

    def test_take_two_prizes_over_one(self):
        obs = dive(target(92, 40), target(96, 50), budget=5)
        self.assertEqual(spread.allocation(obs, {96: 2}), [1]*5)

    def test_project_second_dive_and_healing(self):
        obs = dive(target(96, 210), target(140, 210))
        path = spread.allocation(obs, {96: 2, 140: 2})
        self.assertEqual(len(path), 6)
        self.assertEqual(set(path), {0, 1})
        self.assertGreaterEqual(max(Counter(path).values()), 4)

    def test_munkidori_can_hit_mist_but_not_cage(self):
        obs = dive(target(848, 20, 11), target(96, 210))
        self.assertEqual(spread.redirect(obs, 1, 2, {96: 2}), 0)
        obs['current']['stadium'] = [dict(id=1264)]
        self.assertEqual(spread.redirect(obs, 1, 2, {96: 2}), 1)

    def test_conservative_policy_preserves_setup_until_a_ko_is_available(self):
        obs = dive(target(150, 330), target(96, 210))
        values = {150: 2, 96: 2}
        self.assertEqual(spread.counter_choice(obs, values, 0, True), 0)
        obs['current']['players'][1]['bench'][1]['hp'] = 60
        self.assertEqual(spread.counter_choice(obs, values, 0, True), 1)

    def test_ko_only_redirect_preserves_nonlethal_choice(self):
        obs = dive(target(150, 330), target(96, 210))
        self.assertEqual(spread.redirect(obs, 0, 2, {96: 2}, ko_only=True), 0)

    def test_counter_budget_after_partial_placement(self):
        obs = dive(target(92, 0), target(140, 20), budget=2)
        self.assertEqual(spread.allocation(obs, {140: 2}), [1, 1])


class WispEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT/'vendor/cg').is_dir() or not (RUNTIME/'model.pt').is_file():
            raise unittest.SkipTest('restore simulator and pinned PPO runtime')
        with patch.object(sys, 'path', [str(BOT), str(ROOT/'bots/canopy'),
                                        str(ROOT/'vendor'), str(RUNTIME), *sys.path]):
            import forecast
            import wisp
            import torch
        torch.set_num_threads(1)
        cls.fc, cls.w = forecast, wisp

    def test_guess_splits_one_deck(self):
        tracker = SimpleNamespace(opp_visible=lambda: Counter({92: 1}),
                                  opp_known_hand={6: 96}, opp_known_deck={20: 1},
                                  opp_counts=lambda: (5, 48, 6))
        profile = Counter({92: 2, 96: 4, 1: 54})
        bot = SimpleNamespace(tracker=tracker, profiles=[profile], rng=random.Random(4),
                              _determinize=lambda o: (([], []), []))
        hidden, guessed = self.fc.profile_deal(bot, {})
        self.assertEqual(Counter(guessed), profile)
        self.assertEqual([len(h) for h in hidden[2:]], [48, 6, 5, 0])
        self.assertEqual((hidden[2][0], hidden[4][0]), (1, 96))

    def test_follow_reply_and_own_turn(self):
        def obs(turn, seat, us, foe):
            return dict(current=dict(turn=turn, result=-1, yourIndex=seat,
                                     players=[dict(prize=[None]*us), dict(prize=[None]*foe)]),
                        select=dict(context=0))
        observations = [obs(6, 1, 3, 4), obs(7, 0, 3, 2), obs(8, 1, 1, 2)]
        def state(i):
            return dict(searchId=i, observation=observations[i])
        tracker = SimpleNamespace(update=lambda _: None)
        bot = SimpleNamespace(_sim_trackers=lambda *_: [tracker, tracker], _forced=lambda _: [0])
        with patch.object(self.fc, 'search_step_raw', lambda i, a: state(i+1)):
            self.assertEqual(self.fc.follow(bot, state(0), 0, [], 5, float('inf')), 1)

    def test_verified_finish_preempts_forecast(self):
        obs = dive(target(92, 40))
        bot = SimpleNamespace(changes=Counter(), mode='full')
        actions = [(('finish',), 1)]
        with patch.multiple(self.fc, profile_deal=lambda *_: ([], []),
                            search_begin_raw=lambda *_: {}, search_end=lambda: None,
                            evaluate_targets=lambda *_: [((True, 2), 1, {}, actions)]):
            self.assertEqual(self.fc.forecast(bot, obs, [0], None, False), actions)
        self.assertEqual(bot.changes['verified_win'], 1)

    def test_setup_uses_actual_attachment_and_evolution_options(self):
        obs = dive(target(92, 40))
        us = obs['current']['players'][0]
        us['bench'] = [target(120, 90, 5)]
        us['hand'] = [dict(id=cid, serial=i) for i, cid in enumerate((5, 2, 121))]
        obs['select'] = dict(context=0, maxCount=1, option=[
            dict(type=t, inPlayArea=5, inPlayIndex=0, index=i)
            for i, t in enumerate((8, 8, 9))])
        self.assertEqual(list(self.fc.setup_moves(obs)), [1, 2])

    def test_gust_rejected_when_reply_loses_the_game(self):
        obs = dive(target(92, 40))
        branches = [((False, 0, True, 0, 0), None, 'current', []),
                    ((False, 1, False, 70, 1), 1, 'other', [('switch', 1)])]
        bot = SimpleNamespace(changes=Counter(), searched=False, lookahead=True, mode='full')
        with patch.multiple(self.fc, profile_deal=lambda *_: ([], []),
                            search_begin_raw=lambda *_: {}, search_end=lambda: None,
                            follow=lambda _, node, *args: 0 if node == 'current' else -10,
                            evaluate_targets=lambda *_: branches):
            self.assertEqual(self.fc.forecast(bot, obs, [1], 1, True), [])
        self.assertEqual(bot.changes['kept_after_reply'], 1)

    def test_signature_invalidates_line_and_reset_clears_state(self):
        bot = self.w.Wisp(RUNTIME, BOT/'deck.csv')
        self.assertEqual(bot.deck, list(map(int,(ROOT/'decks/canopy/petit.csv').read_text().split())))
        obs = dive(target(92, 40))
        bot.line = [(self.fc.signature(obs), 0)]
        obs['current']['players'][1]['bench'][0]['hp'] = 20
        self.assertIsNone(bot.planned(obs, [0]))
        self.assertFalse(bot.line)
        bot.searched, bot.moved = True, 3
        bot.reset()
        self.assertFalse(bot.searched)
        self.assertEqual(bot.moved, 0)
