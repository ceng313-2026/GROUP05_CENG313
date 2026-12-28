"""Excadrill benchmark pilot. Only uses the public decision and its own hand."""
from canopy_policy import Canopy


def take(options, wanted, limit):
    picks = []
    for card in wanted:
        if len(picks) >= limit:
            break
        j = next((i for i, x in enumerate(options) if x == card and i not in picks), None)
        if j is not None:
            picks.append(j)
    return picks


def metal_choice(obs, default):
    c, s = obs['current'], obs['select']
    p = c['players'][c['yourIndex']]
    ctx, opts = s['context'], s['option']
    effect = (s.get('effect') or {}).get('id')
    hand = [x['id'] for x in p['hand']]
    mons = [x for x in p['active'] + p['bench'] if x]
    ids = [m['id'] for m in mons]
    need_drill = not any(x in ids for x in (1387, 1406))
    if ctx in (1, 2):
        cards = [hand[x['index']] for x in opts]
        order = [1387, 85, 547] if ctx == 1 else [85, 547, 1387, 85, 85]
        return take(cards, order, s['maxCount']) or default
    if ctx in (5, 7) and s.get('deck') and all(o.get('area') == 1 for o in opts):
        cards = [s['deck'][o['index']]['id'] for o in opts]
        if effect == 1219:  # Petrel
            order = [1126, 1086, 1182] if c['turn'] <= 4 else [1182, 1413, 1086]
        elif effect in (1086, 1126):
            order = ([1387] if need_drill else []) + ([547] if 547 not in ids else [])
            order += [85, 85, 1387, 85, 140, 547, 85]
        elif effect == 547:  # Metallic Signal
            order = [1406] if 1406 not in ids + hand else []
            order += [86, 86, 1406]
        else:
            return default
        return take(cards, order, s['maxCount']) or default
    if ctx == 22 and effect == 86:
        return list(range(s['maxCount']))
    if ctx in (3, 4, 21) and opts and all(
            o.get('playerIndex') == c['yourIndex'] and o.get('area') in (4, 5)
            for o in opts):
        if ctx == 21 and effect != 86:
            return default
        def priority(i):
            o = opts[i]
            m = (p['bench'] if o['area'] == 5 else p['active'])[o['index']]
            value = {1406: 8, 1387: 6, 547: 2}.get(m['id'], 0)
            n = len(m['energies'])
            if ctx == 21 and n >= 5:
                value = -1
            return value, n
        return [max(range(len(opts)), key=priority)]
    if ctx != 0:
        return default

    def rank(op):
        t = op['type']
        if t == 7:
            card = hand[op['index']]
            if card == 1126:
                return 100
            if c['turn'] <= 4 and 1126 not in hand and len(ids) < 5:
                if card == 1219:
                    return 98
                if card == 1134 and 1219 not in hand and not c['supporterPlayed']:
                    return 97
            if card == 1387 and need_drill:
                return 96
            if card == 547 and 547 not in ids:
                return 95
            if card == 1086 and len(ids) < 5:
                return 94
            if card == 85 and ids.count(85) + ids.count(86) < 3:
                return 90
        if t == 10:
            m = (p['bench'] if op['area'] == 5 else p['active'])[op['index']]
            return {547: 89, 86: 84}.get(m['id'], 0)
        if t == 9:
            return {1406: 88, 86: 87}.get(hand[op['index']], 0)
        if t == 8 and hand[op['index']] == 8:
            m = (p['bench'] if op['inPlayArea'] == 5 else p['active'])[op['inPlayIndex']]
            if m['id'] in (1387, 1406) and len(m['energies']) < 5:
                return 80 if op['inPlayArea'] == 4 else 79
        if t == 12 and ids[0] not in (1387, 1406) and any(
                m['id'] == 1406 and len(m['energies']) >= 2 for m in p['bench']):
            return 70
        if t == 13 and op['attackId'] == 1748 and len(mons[0]['energies']) >= 5:
            return 65
        return 0

    i = max(range(len(opts)), key=lambda j: rank(opts[j]))
    return [i] if rank(opts[i]) else default


class FastExcadrill(Canopy):
    def __init__(self, *args):
        super().__init__(*args)
        self.makers = self.drills = self.rounds = 0

    def reset(self):
        super().reset()
        self.started = self.drilled = False

    def tactical(self, obs, answer):
        s, c = obs['select'], obs['current']
        if not self.started:
            self.started = True
            self.rounds += 1
        choice = metal_choice(obs, answer)
        if choice and s['context'] == 0:
            op = s['option'][choice[0]]
            p = c['players'][c['yourIndex']]
            if op['type'] == 10 and c['turn'] <= 4:
                m = (p['bench'] if op['area'] == 5 else p['active'])[op['index']]
                self.makers += int(m['id'] == 86)
            if (op.get('attackId') == 1748 and c['turn'] <= 6 and not self.drilled
                    and len(p['active'][0]['energies']) >= 5):
                self.drilled = True
                self.drills += 1
        return choice
