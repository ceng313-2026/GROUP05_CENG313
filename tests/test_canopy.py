"""Unit tests for the Canopy runtime and best-of-three reset behavior."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'vendor'), str(ROOT/'tools')]


class CanopyTest(unittest.TestCase):
    def setUp(self):
        if not (ROOT/'vendor/cg').is_dir():
            self.skipTest('local simulator missing')

    def test_final_prizes_are_resolved(self):
        spec = importlib.util.spec_from_file_location('canopy_finish', ROOT/'bots/canopy/finish.py')
        finish = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(finish)
        def state(result, context, options):
            cur = SimpleNamespace(turn=8, yourIndex=0, result=result,
                                  players=[SimpleNamespace(prize=[None,None]), None])
            sel = SimpleNamespace(context=context, option=options, maxCount=len(options))
            return SimpleNamespace(searchId=context,
                                   observation=SimpleNamespace(current=cur, select=sel))
        attacks = [dict(type=13,attackId=120)]
        root = state(-1,0,[SimpleNamespace(**attacks[0])])
        prize = state(-1,7,[SimpleNamespace(area=6),SimpleNamespace(area=6)])
        obs = dict(search_begin_input='sample', select={'option':attacks},
                   current=dict(turn=8,yourIndex=0,players=[
                       dict(active=[{}],prize=[None,None]),dict(active=[{}],bench=[{}])]))
        bot = SimpleNamespace(_determinize=lambda obs:([],None))
        with patch.object(finish.api,'to_observation_class'), \
             patch.object(finish.api,'search_begin',return_value=root), \
             patch.object(finish.api,'search_step',side_effect=[prize,state(0,7,[])]) as step, \
             patch.object(finish.api,'search_end') as end:
            line = finish.find_finish(bot,obs,[0])
            self.assertEqual(line,[(finish.signature(8,0,attacks),0)])
            step.assert_called_with(7,[0,1])
            end.assert_called_once()

    def test_gale_attack_selection(self):
        if not (ROOT/'build/canopy/runtime/model.pt').exists():
            self.skipTest('restore the Canopy runtime to test inference')
        with patch.object(sys, 'path', [str(ROOT/'bots/gale'), str(ROOT/'bots/canopy'),
                                        str(ROOT/'build/canopy/runtime'), *sys.path]):
            import gale
        ours = dict(active=[dict(serial=1, id=849, hp=330, energies=[11, 11])],
                    bench=[], hand=[], prize=[None, None], confused=False, asleep=False)
        target = dict(serial=2, id=140, hp=210, energies=[])
        cur = dict(players=[ours, dict(active=[target], bench=[])], turn=6, yourIndex=0, result=-1)
        sel = dict(context=0, option=[dict(type=13, attackId=i) for i in (1225, 1226)])
        obs = dict(current=cur, select=sel, search_begin_input='stub')
        root = dict(observation=obs, searchId=0)
        ko = dict(observation=dict(current=cur, select=dict(
            context=7, option=[dict(area=6), dict(area=6)], maxCount=2)))
        miss = dict(observation=dict(current=dict(cur, players=[
            ours, dict(active=[dict(target, hp=50)], bench=[])]), select=None))
        ai = SimpleNamespace(_determinize=lambda obs: ([], None))
        for winning in (0, 1):
            with self.subTest(winning=winning), patch.multiple(
                    gale, search_begin_raw=lambda *_: root,
                    search_step_raw=lambda _, action: ko if action == [winning] else miss,
                    search_end=lambda: None):
                line = gale.plan(ai, obs, [1-winning])
                self.assertEqual(line, [(gale.key(obs), winning)])

    def test_local_match(self):
        for name in ('canopy', 'gale', 'gale_v2'):
            with self.subTest(bot=name):
                self.check_match(name)

    def check_match(self, name):
        if not (ROOT/'build/canopy/runtime/model.pt').exists():
            self.skipTest('restore the Canopy runtime to test inference')
        from arena import load_bot, play_match, random_agent
        from random import Random
        bot = load_bot(ROOT/'bots'/name)
        self.assertEqual(bot.agent({'select':None}),bot.deck)
        self.assertEqual(len(bot.deck),60)
        r = play_match(bot.agent,random_agent(Random(313)),bot.deck,bot.deck,bo3=True)
        self.assertIsNone(r['error'])
        policy = bot.agent.__globals__['_BOT']
        self.assertGreater(policy.evals,0)
        self.assertEqual((policy.failures,policy.search_errors),(0,0))
        bot.agent.reset()
        self.assertFalse(policy.line)
        self.assertIsNone(policy.round)
