"""Find legal one-energy knockouts with Moltres, including Boss and retreat costs."""
from forecast import (MAIN, SWITCH, ATTACK, PASS, BOSS, DIVE, signature, choice,
                      attack_line, step, search_begin_raw, search_end)

MOLTRES, WINGS, FIRE = 791, 1143, 2
# Teal Mask Ogerpon, Hydrapple, Genesect and Mega Excadrill are weak to Fire.
WEAK = {96, 150, 547, 1406}


def prey(mon, values):
    return values.get(mon['id'], 1) > 1 and mon['hp'] <= (220 if mon['id'] in WEAK else 110)


def plan(bot, obs, proposed):
    c, s = obs['current'], obs['select']
    me = c['yourIndex']
    us, foe = c['players'][me], c['players'][1-me]
    if (c['turn'] < 2 or us['asleep'] or us['confused'] or us['paralyzed']
            or choice(s, ATTACK, DIVE) is not None):
        return []
    hand = [card['id'] for card in us['hand']]
    attack_now = proposed['type'] in (ATTACK, PASS)
    if (not attack_now and proposed['type'] not in (8, 12)
            and not (proposed['type'] == 7 and hand[proposed['index']] in (1182, 1198, 1213, 1227))):
        return []
    active = us['active'][0]
    birds = [m for m in us['active']+us['bench'] if m['id'] == MOLTRES]
    if not birds and MOLTRES not in hand:
        return []
    if not any(FIRE in m['energies'] for m in birds) and (c['energyAttached'] or FIRE not in hand):
        return []
    if active['id'] != MOLTRES and choice(s, 12) is None and us['bench']:
        return []
    if not prey(foe['active'][0], bot._prize_risk):
        if c['supporterPlayed'] or BOSS not in hand or not any(
                prey(m, bot._prize_risk) for m in foe['bench']):
            return []
    hidden, _ = bot._determinize(obs)
    try:
        state = search_begin_raw(obs, *hidden)
        path = []
        for _ in range(10):
            node = state['observation']
            cur, sel = node['current'], node.get('select')
            if (not sel or cur['turn'] != c['turn'] or cur['result'] != -1
                    or cur['yourIndex'] != me or sel['maxCount'] != 1):
                return []
            p, enemy = cur['players'][me], cur['players'][1-me]
            options = sel['option']
            ctx = sel['context']
            j = None
            if ctx == MAIN:
                def play(cid):
                    return next((i for i, op in enumerate(options) if op['type'] == 7
                                 and p['hand'][op['index']]['id'] == cid), None)
                if not any(m['id'] == MOLTRES for m in p['active']+p['bench']):
                    j = play(MOLTRES)
                elif not any(m['id'] == MOLTRES and FIRE in m['energies']
                             for m in p['active']+p['bench']):
                    j = next((i for i, op in enumerate(options) if op['type'] == 8
                              and p['hand'][op['index']]['id'] == FIRE
                              and (p['active'] if op['inPlayArea'] == 4 else p['bench'])
                              [op['inPlayIndex']]['id'] == MOLTRES), None)
                elif p['active'][0]['id'] != MOLTRES:
                    j = choice(sel, 12)
                elif not prey(enemy['active'][0], bot._prize_risk):
                    j = play(BOSS)
                else:
                    j = choice(sel, ATTACK, WINGS)
                    if j is None:
                        return []
                    _, finish, take, win = attack_line(bot, state, j, me)
                    if win or take >= 2:
                        # Keep the option to develop the board after benching
                        # or attaching. Recheck the line at the next decision.
                        if path and not win and not attack_now:
                            first = s['option'][path[0][1]]
                            if first['type'] == 8 or (first['type'] == 7 and hand[first['index']] == MOLTRES):
                                return path[:1]
                        return path+finish
                    return []
            elif ctx == 30:
                j = 0
            elif ctx in (SWITCH, 4):
                targets = []
                for i, op in enumerate(options):
                    if op.get('area') != 5:
                        continue
                    if op.get('playerIndex') == me:
                        mon = p['bench'][op['index']]
                        if mon['id'] == MOLTRES and FIRE in mon['energies']:
                            j = i
                    else:
                        mon = enemy['bench'][op['index']]
                        if prey(mon, bot._prize_risk):
                            targets.append((bot._prize_risk[mon['id']], len(mon['energies']), i))
                if targets:
                    j = max(targets)[2]
            if j is None:
                return []
            path.append((signature(node), j))
            state = step(state, j)
        return []
    finally:
        search_end()
