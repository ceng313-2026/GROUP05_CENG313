"""Canopy policy. The only persistent state is the player's own observation history."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from ptcg.rl.search_agent import SearchAgent, encode
from finish import find_finish, signature
from ptcg.tracker import InfoTracker


class Adjustment(nn.Module):
    """Replay-trained residual on top of the public PPO option scorer."""

    def __init__(self):
        super().__init__()
        self.register_buffer('center', torch.zeros(960))
        self.register_buffer('scale', torch.ones(960))
        self.layers = nn.Sequential(nn.Linear(960, 192), nn.SiLU(), nn.Dropout(.20),
                                    nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 1))

    def forward(self, x):
        return self.layers(((x - self.center) * self.scale).clamp(-6, 6))


class Score(nn.Module):
    def __init__(self, original, path, strength):
        super().__init__()
        self.original = original
        self.adjustment = Adjustment()
        with np.load(path, allow_pickle=False) as data:
            self.adjustment.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files})
        self.strength = strength
        self.eval()

    def forward(self, x):
        return self.original(x) * .23 + self.strength * self.adjustment(x)


class Canopy(SearchAgent):
    def __init__(self, runtime, deck, weights=None, strength=1., tactics=True):
        super().__init__(Path(runtime)/'model.pt', deck, temp=0., heads=8)
        if weights is not None:
            self.policy.score_mlp = Score(self.policy.score_mlp, weights, strength)
        self.tactics = tactics
        self.failures = self.rescues = self.finishes = self.search_errors = 0
        self.reset()

    def reset(self):
        self.tracker = InfoTracker(self.deck)
        self.forced_run = 0
        self.round = None
        self.previous = None
        self.tried = set()
        self.line = []

    @torch.inference_mode()
    def _logits(self, obs, picked, stop_ok, forced_run, tracker):
        encode(self.row[0], obs, picked, stop_ok, forced_run, tracker=tracker)
        self.evals += 1
        return self.policy.forward_policy(torch.from_numpy(self.row))[0], 0.

    def _fallback(self, sel):
        n = len(sel['option'])
        for k in range(max(1, sel['minCount']), min(n, sel['maxCount']) + 1):
            for i in range(n):
                answer = sorted((i + x) % n for x in range(k))
                if tuple(answer) not in self.tried:
                    return answer
        return list(range(sel['minCount']))

    def __call__(self, obs):
        if not isinstance(obs, dict) or obs.get('select') is None:
            self.reset()
            return self.deck.copy()
        sel, cur = obs['select'], obs['current']
        if self.round != cur.get('round'):
            self.reset()
            self.round = cur.get('round')
        decision = (cur['turn'], cur.get('turnActionCount'), sel, obs.get('logs'))
        if decision != self.previous:
            self.tried.clear()
        self.previous = decision
        try:
            remaining = obs.get('remainingOverageTime')
            if remaining is not None and remaining < 15:
                answer = self._fallback(sel)
            else:
                answer = super().agent(obs)
                if sel['context'] == 41:
                    answer = [next(i for i, o in enumerate(sel['option']) if o['type'] == 1)]
                elif self.tactics:
                    answer = self.tactical(obs, answer)
            if (not sel['minCount'] <= len(answer) <= sel['maxCount']
                    or len(set(answer)) != len(answer)
                    or any(not 0 <= i < len(sel['option']) for i in answer)):
                raise ValueError('invalid selection')
        except Exception:
            self.failures += 1
            answer = self._fallback(sel)
        if tuple(answer) in self.tried:
            answer = self._fallback(sel)
            self.rescues += 1
        self.tried.add(tuple(answer))
        return answer

    def tactical(self, obs, answer):
        sel = obs['select']
        sig = signature(obs['current']['turn'], sel['context'], sel['option'])
        if self.line and self.line[0][0] != sig:
            self.line.clear()
        if not self.line and sel['context'] == 0:
            try:
                self.line = find_finish(self, obs, answer)
            except (RuntimeError, ValueError, KeyError, IndexError, TypeError):
                self.search_errors += 1
                return answer
        if self.line and self.line[0][0] == sig:
            choice = [self.line.pop(0)[1]]
            self.finishes += int(choice != answer)
            return choice
        return answer
