"""Short attack sequences for the Lopunny / Froslass deck."""
from canopy_policy import Canopy
from ptcg.rl.search_agent import search_begin_raw, search_end, search_step_raw

LOPUNNY, FROSLASS = 849, 861
BOSS, BALLOON = 1182, 1174
# Only simulate attacks without their own random flips, searches or draws.
ATTACKS = {1225, 1226, 1240, 1241, 1224, 1239}


def key(obs):
    """Reject the rest of a plan if the board or available moves change."""
    c, s = obs['current'], obs['select']
    board = tuple((m['serial'], m['hp'], tuple(m['energies']))
                  for p in c['players'] for m in p['active'] + p['bench'] if m)
    fields = ('type', 'area', 'index', 'inPlayArea', 'inPlayIndex', 'attackId',
              'playerIndex', 'energyIndex')
    return (c['turn'], s['context'], board,
            tuple(tuple(o.get(f) for f in fields) for o in s['option']))


def candidates(obs, planned):
    """Enumerate direct attacks before branches that consume more cards."""
    c, s = obs['current'], obs['select']
    p = c['players'][c['yourIndex']]
    options = list(enumerate(s['option']))
    if s['context'] == 0:
        for i, o in options:
            if o['type'] == 13 and o['attackId'] in ATTACKS:
                yield i
        seen = set()
        for kind in (12, 7, 9, 8):
            for i, o in options:
                if o['type'] != kind:
                    continue
                if kind == 12:
                    if any(m['id'] in (LOPUNNY, FROSLASS) and m['energies'] for m in p['bench']):
                        yield i
                    continue
                card = p['hand'][o['index']]['id']
                target = (card, o.get('inPlayArea'), o.get('inPlayIndex'))
                if target in seen:
                    continue
                seen.add(target)
                if kind == 7 and card == BOSS:
                    yield i
                elif kind == 9 and card in (LOPUNNY, FROSLASS):
                    yield i
                elif kind == 8 and o['inPlayArea'] == 4 and card in (3, 11, BALLOON):
                    yield i
    elif s['context'] in (3, 4) and s['maxCount'] == 1:
        for i, o in sorted(options, key=lambda pair: pair[0] != planned):
            if o.get('playerIndex') != c['yourIndex'] or p['bench'][o['index']]['id'] in (LOPUNNY, FROSLASS):
                yield i
    elif s['context'] == 30 and s['minCount'] == s['maxCount'] == 1:
        # During a paid retreat, preserve Mist Energy when possible.
        energies = p['active'][0]['energyCards']
        yield min(options, key=lambda pair: energies[pair[1]['energyIndex']]['id'] == 11)[0]


def plan(bot, obs, answer):
    c, s = obs['current'], obs['select']
    me = c['yourIndex']
    p, enemy = c['players'][me], c['players'][1-me]
    if not answer or not obs.get('search_begin_input') or not enemy['active'] or not p['active']:
        return []
    chosen = s['option'][answer[0]]
    if s['context'] == 0:
        if chosen['type'] not in (13, 14):
            return []
    elif s['context'] != 3 or chosen.get('playerIndex') != 1-me:
        return []
    if p['confused'] or p['asleep'] or not any(
            m['id'] in (LOPUNNY, FROSLASS) for m in p['active'] + p['bench'] + p['hand']):
        return []

    # Prize counts dominate. Prefer the policy on equal outcomes. For a
    # direct attack with no KO, maximize actual damage to the same target.
    best, line, nodes = (0, 0, 0, 0), [], 0
    def visit(state, path):
        nonlocal nodes, best, line
        o = state['observation']
        cur, sel = o['current'], o['select']
        if (not sel or cur['yourIndex'] != me or cur['turn'] != c['turn']
                or len(path) >= 6 or cur['result'] != -1):
            return
        sig = key(o)
        for j in candidates(o, answer[0] if not path else -1):
            if nodes >= 48 or best[0] == 10:
                return
            nodes += 1
            op = sel['option'][j]
            child = search_step_raw(state['searchId'], [j])
            seq = path + [(sig, j)]
            if op['type'] != 13:
                visit(child, seq)
                continue
            after = child['observation']
            end, prompt = after['current'], after['select']
            prizes, damage = 0, 0
            if end['result'] == me:
                prizes = 10
            elif (end['yourIndex'] == me and prompt and prompt['context'] == 7
                  and prompt['option'] and all(x.get('area') == 6 for x in prompt['option'])):
                prizes = prompt['maxCount']
                if prizes == len(p['prize']):
                    prizes = 10
            elif not path and chosen.get('attackId') in ATTACKS:
                remaining = end['players'][1-me]['active']
                target = enemy['active'][0]
                if remaining and remaining[0] and remaining[0]['serial'] == target['serial']:
                    damage = max(0, target['hp'] - remaining[0]['hp'])
            if not prizes and not damage:
                continue
            score = (prizes, damage, int(seq[0][1] == answer[0]), -len(seq))
            if score > best:
                best, line = score, seq

    hidden, _ = bot._determinize(obs)
    try:
        visit(search_begin_raw(obs, *hidden), [])
    finally:
        search_end()
    # At a forced gust selection keep control of subsequent setup plays.
    if s['context'] == 3:
        return line[:1]
    return line


class Gale(Canopy):
    def tactical(self, obs, answer):
        if obs['select']['context'] not in (0, 3, 4, 30):
            self.line.clear()
            return answer
        sig = key(obs)
        if self.line and self.line[0][0] != sig:
            self.line.clear()
        if not self.line:
            try:
                self.line = plan(self, obs, answer)
            except (RuntimeError, ValueError, KeyError, IndexError, TypeError):
                self.search_errors += 1
                return answer
        if self.line and self.line[0][0] == sig:
            action = [self.line.pop(0)[1]]
            self.finishes += int(action != answer)
            return action
        return answer
