"""Regression tests for the Gale v3 training and search paths."""
from collections import Counter
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT/'build/canopy/runtime'
BOT = ROOT/'bots/gale_v3'


class GaleV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT/'vendor/cg').is_dir() or not (RUNTIME/'model.pt').exists():
            raise unittest.SkipTest('restore simulator and PPO runtime')
        with patch.object(sys, 'path', [str(ROOT/'tools'), str(BOT), *sys.path]):
            import gale_replay
            import gale_v3
            import gale_train
            import gale_extract
            import gale_features
        cls.game, cls.train, cls.replay = gale_v3, gale_train, gale_replay
        cls.extract, cls.feat = gale_extract, gale_features
        gale_replay.torch.set_num_threads(1)

    def test_round_outcome_is_not_match_outcome(self):
        def step(r, wins):
            cur = dict(round=r, players=[dict(win=w) for w in wins])
            return [dict(status='ACTIVE', observation=dict(current=cur))]
        episode = dict(steps=[step(1, [0, 0]), step(2, [0, 1]), step(3, [1, 1])],
                       rewards=[1, -1])
        self.assertEqual(self.extract.winners(episode), {1: 1, 2: 0, 3: 0})

    def test_profile_respects_revealed_cards(self):
        profile = Counter({1: 4, 2: 56})
        revealed = Counter({1: 4, 2: 2, 3: 1})
        pool = self.game.complete_profile([profile], revealed, random.Random(1))
        self.assertEqual(Counter(pool), Counter({2: 53}))

    def test_reply_requires_consensus(self):
        self.assertFalse(self.game.improvement([.6, -.1]))
        self.assertFalse(self.game.improvement([.8]))
        self.assertFalse(self.game.improvement([.07, .08]))
        self.assertTrue(self.game.improvement([.3, .15]))

    def test_cached_forward_matches_full_policy(self):
        torch = self.train.torch
        source = next(self.extract.CACHE.glob('*.npz'), None)
        if source is None:
            self.skipTest('optional extracted positions missing')
        policy = self.feat.model()
        with torch.inference_mode(), tempfile.TemporaryDirectory() as d:
            buf = self.feat.capture(policy)
            dest = Path(d)/'test.npz'
            self.feat.process(policy, buf, source, dest)
            t = self.train.read([dest])
            b = self.train.batch(t, torch.arange(len(t['y'])))
            logits, v = self.train.forward(policy, b)
            # Hidden activations in the cache are stored at half precision.
            self.assertLess((logits[b['mask']]-b['base']).abs().mean().item(), .025)
            self.assertLess((v-b['value']).abs().mean().item(), .005)

    def test_final_boss_sequence(self):
        if not (BOT/'policy.npz').exists():
            self.skipTest('install trained checkpoint')
        try:
            episode = self.replay.load(ROOT/'replays/gale_v2', 131109769)
        except FileNotFoundError:
            self.skipTest('optional Kaggle replay missing')
        bot = self.game.GaleV3(RUNTIME, BOT/'deck.csv')
        outcome, trace = self.replay.branch(bot, episode, 326)
        self.assertTrue(outcome[0])
        self.assertEqual(trace[0][2], 1182)
        self.assertEqual((bot.failures, bot.search_errors, bot.rescues), (0, 0, 0))
        self.assertFalse(bot.specialist)

    def test_froslass_pivot_and_round_reset(self):
        if not (BOT/'policy.npz').exists():
            self.skipTest('install trained checkpoint')
        try:
            episode = self.replay.load(ROOT/'replays/gale_v2', 131079654)
        except FileNotFoundError:
            self.skipTest('optional Kaggle replay missing')
        bot = self.game.GaleV3(RUNTIME, BOT/'deck.csv')
        outcome, trace = self.replay.branch(bot, episode, 76)
        self.assertEqual(outcome, (False, 5, 330, 80))
        self.assertEqual(trace[0][2], 1225)
        self.assertTrue(bot.specialist)
        bot.reset()
        self.assertFalse(bot.specialist)
        self.assertIsNone(bot.pivot_turn)
        self.assertFalse(bot.searched)
