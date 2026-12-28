"""Lopunny specialist with verified wins and short opponent-response simulations."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import time

import torch

from gale import Gale, key, search_begin_raw, search_end, search_step_raw
from gale_v2 import (finish, ATTACK, PASS, RETREAT, MAIN, SWITCH, card, BOSS, DRAW_SUPPORTERS,
                     fan_call, ready_froslass, start_pivot, pivot_step, reduce_exposure,
                     BUNEARY, LOPUNNY, SNORUNT, FROSLASS, ROTOM, TO_HAND)
from ptcg.rl.search_agent import encode
from weights import install

SPECIALISTS = {BUNEARY, LOPUNNY, SNORUNT, FROSLASS, 85, 86, 1387, 1406, 547}
DRAGAPULT = {119, 120, 121}


def complete_profile(profiles, revealed, rng):
    # Choose a plausible public list, keeping every revealed card, even when
    # the opposing player has a slightly different build.
    profile = max(profiles, key=lambda p: sum((p & revealed).values()))
    pool = list((profile - revealed).elements())
    rng.shuffle(pool)
    return pool[:60 - sum(revealed.values())]


def improvement(deltas):
    # Require a positive result from both hidden deals. A move that loses
    # outright on one plausible deal cannot win by averaging.
    return len(deltas) == 2 and min(deltas) > .025 and sum(deltas) > .40


class GaleV3(Gale):
    def __init__(self, runtime, deck, strength='1', mode='adapt', checkpoint=None):
        super().__init__(runtime, deck)
        self.changes = Counter()
        self.adapt = mode == 'adapt'
        self.search = mode != 'plain'
        if mode not in ('adapt', 'search', 'plain'):
            raise ValueError(mode)
        folder = Path(deck).parent
        if self.search:
            self.opponent = deepcopy(self.policy)
            directory = folder/'profiles'
            if not directory.exists():
                directory = folder.parents[1]/'decks/canopy'
            self.profiles = [Counter(map(int, p.read_text().split()))
                             for p in sorted(directory.glob('*.csv'))]
            if not self.profiles or any(sum(p.values()) != 60 for p in self.profiles):
                raise ValueError('invalid deck profiles')
        install(self.policy, checkpoint or folder/'policy.npz', float(strength))

    def reset(self):
        super().reset()
        self.searched = False
        self.root_logits = None
        self.reply = False
        self.specialist = False
        self.pivot_turn = None

    @torch.inference_mode()
    def _logits(self, obs, picked, stop_ok, forced_run, tracker):
        if self.adapt and tracker is self.tracker and not self.specialist:
            if SPECIALISTS.intersection(tracker.opp_revealed()):
                self.specialist = True
                self.changes['specialist_rounds'] += 1
        if self.reply or (self.adapt and not self.specialist):
            encode(self.row[0], obs, picked, stop_ok, forced_run, tracker=tracker)
            self.evals += 1
            return self.opponent.forward_policy(torch.from_numpy(self.row))[0], 0.
        logits, _ = super()._logits(obs, picked, stop_ok, forced_run, tracker)
        if tracker is self.tracker and not picked:
            self.root_logits = logits
        return logits, 0.

    def deal(self, obs):
        hidden, _ = self._determinize(obs)
        tr = self.tracker
        visible = tr.opp_visible()
        nh, nd, np = tr.opp_counts()
        hand = list(tr.opp_known_hand.values())
        deck = list(tr.opp_known_deck.values())
        # Shuffles can leave stale serials in the tracker. If that happens,
        # reconstruct the uncertain zone from the public board instead.
        if len(hand) > nh:
            hand = []
        if len(deck) > nd:
            deck = []
        revealed = visible + Counter(hand) + Counter(deck)
        pool = complete_profile(self.profiles, revealed, self.rng)
        if len(pool)+len(hand)+len(deck) != nh+nd+np:
            return None
        split = nh-len(hand)
        hand.extend(pool[:split])
        deck.extend(pool[split:len(pool)-np])
        prizes = pool[len(pool)-np:]
        guess = list(visible.elements()) + deck + prizes + hand
        return (*hidden[:2], deck, prizes, hand, []), guess

    @torch.inference_mode()
    def continuation(self, state, me, guess, turn, deadline):
        trackers = self._sim_trackers(me, guess)
        forced = [0, 0]
        for _ in range(46):
            obs = state['observation']
            c = obs['current']
            if c['result'] != -1:
                return .5 if c['result'] == 2 else float(c['result'] == me)
            if time.monotonic() >= deadline or not obs.get('select'):
                return None
            seat = c['yourIndex']
            tracker = trackers[seat]
            tracker.update(obs)
            # Only evaluate an own-seat leaf once the opponent has played.
            if seat == me and c['turn'] >= turn+2 and obs['select']['context'] == MAIN:
                encode(self.row[0], obs, [], False, forced[seat], tracker=tracker)
                data = self.policy._core(torch.from_numpy(self.row))
                self.evals += 1
                rg = torch.cat([data['r'], data['g']], -1)
                return self.policy.value_mlp(rg).sigmoid().item()
            answer = self._forced(obs['select'])
            if answer is None:
                self.reply = seat != me
                try:
                    answer = self._decompose(obs, tracker, forced[seat], sample=False)
                finally:
                    self.reply = False
                forced[seat] = 0
            else:
                forced[seat] += 1
            state = search_step_raw(state['searchId'], answer)
        return None

    def compare(self, obs, answer):
        c, s = obs['current'], obs['select']
        me = c['yourIndex']
        options = s['option']
        if (self.searched or not self.search or not obs.get('search_begin_input')
                or self.root_logits is None or len(options) < 2 or len(answer) != 1
                or s['minCount'] != 1 or s['maxCount'] != 1 or c['turn'] < 4
                or (obs.get('remainingOverageTime') or 600) < 90
                or min(len(p['prize']) for p in c['players']) > 3):
            return answer
        i = answer[0]
        if s['context'] == MAIN:
            us = c['players'][me]
            if (options[i]['type'] not in (ATTACK, RETREAT, PASS)
                    and card(us, options[i]) not in DRAW_SUPPORTERS+(BOSS,)):
                return answer
        elif s['context'] != SWITCH:
            return answer
        logits = self.root_logits[:len(options)]
        other = next((j for j in logits.argsort(descending=True).tolist() if j != i), None)
        if other is None or logits[other] < logits[i]-7.5 or logits[other] < -1e6:
            return answer
        self.searched = True
        self.changes['attempts'] += 1
        deadline = time.monotonic()+2.
        deltas = []
        for _ in range(2):
            deal = self.deal(obs)
            if not deal:
                self.changes['incomplete_deal'] += 1
                return answer
            hidden, guess = deal
            try:
                root = search_begin_raw(obs, *hidden)
                scores = []
                for move in (i, other):
                    state = search_step_raw(root['searchId'], [move])
                    v = self.continuation(state, me, guess, c['turn'], deadline)
                    if v is None:
                        self.changes['cutoff'] += 1
                        return answer
                    scores.append(v)
                deltas.append(scores[1]-scores[0])
            finally:
                search_end()
        self.changes['comparisons'] += 1
        if improvement(deltas):
            self.changes['reply_change'] += 1
            return [other]
        return answer

    def tactical(self, obs, answer):
        c, s = obs['current'], obs['select']
        us = c['players'][c['yourIndex']]
        enemy = c['players'][1-c['yourIndex']]
        if not us['active'] or not enemy['active'] or not us['active'][0] or not enemy['active'][0]:
            self.line.clear()
            return answer
        if self.line and self.line[0][0] != key(obs):
            self.line.clear()
        if self.adapt and not self.line:
            if (s['context'] == TO_HAND and (s.get('effect') or {}).get('id') == ROTOM
                    and DRAGAPULT.intersection(self.tracker.opp_revealed())):
                revised = fan_call(s, us, answer)
                if revised != answer:
                    self.changes['second_buneary'] += 1
                    return revised
            if self.pivot_turn == c['turn'] and ready_froslass(enemy):
                choice = pivot_step(us, s, c['retreated'])
                if choice is not None:
                    return super().tactical(obs, choice)
                if s['context'] != 30:
                    self.pivot_turn = None
        if self.line or not answer or s['context'] not in (MAIN, SWITCH):
            return super().tactical(obs, answer)
        try:
            if (s['context'] == MAIN and (len(us['prize']) <= 3 or not enemy['bench'])
                    and any(x['type'] in (ATTACK, RETREAT) for x in s['option'])):
                self.line = finish(self, obs)
                if self.line:
                    self.changes['win'] += 1
                    return super().tactical(obs, answer)
            if self.adapt and not self.specialist:
                return super().tactical(obs, answer)
            if self.adapt and s['context'] == MAIN and ready_froslass(enemy):
                hilda = start_pivot(us, s, answer, self.tracker)
                if hilda is not None:
                    self.pivot_turn = c['turn']
                    self.changes['pivot'] += 1
                    return [hilda]
                spare = reduce_exposure(self, obs, answer)
                if spare != answer:
                    self.changes['safe_attach'] += 1
                    return spare
            answer = self.compare(obs, answer)
        except (RuntimeError, ValueError, KeyError, IndexError, TypeError):
            self.search_errors += 1
        return super().tactical(obs, answer)
