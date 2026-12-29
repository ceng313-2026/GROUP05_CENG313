"""Wisp — Dragapult ex, with planned damage counters and prize races."""
from collections import Counter
from pathlib import Path

from canopy_policy import Canopy
from forecast import MAIN, SWITCH, COUNTERS, ATTACK, PASS, choice, find_dive, forecast, signature
from spread import (counter_choice, redirect, stadium, BATTLE_CAGE, FOREST, MUNKIDORI,
                    BOSS, DRAGAPULT, DIVE)


def playable(us, options, ids):
    return next((j for j, op in enumerate(options)
                 if op['type'] == 7 and us['hand'][op['index']]['id'] in ids), None)


def remove_stadium(c, us, options):
    """Replace a counter shield before attacking or cut off Grass evolution."""
    if stadium(c) in (BATTLE_CAGE, FOREST):
        return playable(us, options, (1260, 1256))
    return None


class Wisp(Canopy):
    def __init__(self, runtime, deck, mode='selective'):
        super().__init__(runtime, deck)
        if mode not in ('full', 'spread', 'greedy', 'balanced', 'selective'):
            raise ValueError(mode)
        self.mode = mode
        self.lookahead = mode in ('full', 'balanced', 'selective')
        self.changes = Counter()
        self.fire = 791 in self.deck
        directory = Path(deck).parent/'profiles'
        if not directory.exists():
            directory = Path(deck).resolve().parents[2]/'decks/canopy'
        self.profiles = [Counter(map(int, p.read_text().split()))
                         for p in sorted(directory.glob('*.csv'))]
        if not self.profiles or any(sum(p.values()) != 60 for p in self.profiles):
            raise ValueError('Invalid opponent profiles')

    def reset(self):
        super().reset()
        self.searched = False
        self.moved = 0

    def planned(self, obs, answer):
        if self.line and self.line[0][0] == signature(obs):
            j = self.line.pop(0)[1]
            self.finishes += int([j] != answer)
            return [j]
        self.line.clear()
        return None

    def tactical(self, obs, answer):
        c, s = obs['current'], obs['select']
        me = c['yourIndex']
        us, foe = c['players'][me], c['players'][1-me]
        if not us['active'] or not us['active'][0] or not foe['active'] or not foe['active'][0]:
            self.line.clear()
            return answer
        if self.line:
            planned = self.planned(obs, answer)
            if planned is not None:
                return planned
        ctx, options = s['context'], s['option']
        effect = (s.get('effect') or {}).get('id')
        if ctx == COUNTERS and effect == DRAGAPULT and answer:
            target = counter_choice(obs, self._prize_risk, answer[0],
                                    self.mode in ('balanced', 'selective'))
            if target != answer[0]:
                self.changes['spread'] += 1
                return [target]
        if effect == MUNKIDORI:
            if ctx == 16:
                self.moved = 0
            elif ctx == 40 and answer:
                self.moved = options[answer[0]]['number']
            elif ctx == 13 and answer and self.moved:
                j = redirect(obs, answer[0], self.moved, self._prize_risk,
                             ko_only=self.mode == 'selective')
                self.moved = 0
                if j != answer[0]:
                    self.changes['redirect'] += 1
                    return [j]
        if self.mode == 'spread' or not answer or ctx not in (MAIN, SWITCH):
            return answer
        remaining = obs.get('remainingOverageTime')
        can_search = obs.get('search_begin_input') and (remaining is None or remaining >= 65)
        op = options[answer[0]]
        if self.fire and ctx == MAIN and can_search:
            from ember import plan as fire_plan
            try:
                self.line = fire_plan(self, obs, op)
                if self.line:
                    action = self.planned(obs, answer)
                    if action is not None:
                        self.changes['fire'] += 1
                        return action
            except (RuntimeError, ValueError, IndexError, KeyError, TypeError):
                self.search_errors += 1
        if (self.mode in ('balanced', 'selective') and ctx == MAIN and op['type'] in (ATTACK, PASS)
                and op.get('attackId') != DIVE and choice(s, ATTACK, DIVE) is None and can_search):
            try:
                self.line = find_dive(self, obs, require_prize=op['type'] == ATTACK
                                      or self.mode == 'selective')
                if self.line:
                    self.changes['setup_dive'] += 1
                    return self.planned(obs, answer) or answer
            except (RuntimeError, ValueError, IndexError, KeyError, TypeError):
                self.search_errors += 1
        if us.get('confused') or us.get('asleep') or us['active'][0]['id'] != DRAGAPULT:
            return answer
        if ctx == MAIN:
            dive = choice(s, ATTACK, DIVE)
            if dive is None:
                return answer
            committed = op['type'] in (ATTACK, PASS)
            if committed:
                replace = remove_stadium(c, us, options)
                if replace is not None:
                    self.changes['stadium'] += 1
                    return [replace]
                if answer != [dive] and self.mode != 'selective':
                    self.changes['dive'] += 1
                    answer = [dive]
            elif (len(us['prize']) > 3 or op['type'] != 7
                  or us['hand'][op['index']]['id'] not in (1213, 1227, 1198, 1080, 1182)):
                return answer
            boss = playable(us, options, (BOSS,))
            if boss is None or not foe['bench']:
                return answer
        elif op.get('playerIndex') == 1-me and effect == BOSS:
            boss, committed = None, True
        else:
            return answer
        if not can_search:
            return answer
        try:
            self.line = forecast(self, obs, answer, boss, committed)
            return self.planned(obs, answer) or answer
        except (RuntimeError, ValueError, IndexError, KeyError, TypeError):
            self.search_errors += 1
            self.line.clear()
            return answer
