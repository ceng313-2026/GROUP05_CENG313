"""Allocate the whole Phantom Dive budget before choosing the next target."""

DIVE = 154
DRAGAPULT, MUNKIDORI, BOSS = 121, 112, 1182
BATTLE_CAGE, FOREST = 1264, 1261
# Relative value of removing a supporting Pokémon or an evolution line.
DENIAL = {
    92: 71, 149: 65, 93: 62, 917: 60, 709: 60, 710: 105, 150: 74,
    85: 48, 86: 77, 1387: 68, 119: 47, 120: 69, 112: 54,
    848: 49, 860: 64, 741: 46, 742: 56, 743: 68, 333: 55, 90: 57,
}


def stadium(c):
    cards = c.get('stadium')
    return cards[0]['id'] if cards else None


def protected(mon):
    # Mist Energy protects from attack effects, not from Adrena-Brain.
    if mon['id'] in (28, 203, 207, 362, 1136):
        return True
    return any(e['id'] == 11 or (e['id'] == 20 and mon['id'] in (333, 675, 676, 678))
               for e in mon.get('energyCards', ()))


def utility(mon, n, prizes, heal=False):
    """Score n counters. Rewards are differences so successive prompts agree."""
    hp = mon['hp']
    after = max(0, hp - 10*n)
    if not n or hp <= 0:
        return 0
    priority = DENIAL.get(mon['id'], 0) + min(3, len(mon.get('energies', ())))*13
    if after == 0:
        return 1000*prizes + priority
    gain = n*(3 + prizes) + n*priority/30
    # With a second Dive, a target can take 200 in front or 60 on the bench.
    if hp > 200 >= after:
        gain += 65*prizes
    if hp > 60 >= after:
        gain += 50*prizes
    if hp > 30 >= after:
        gain += 12*prizes
    if hp > 120 >= after:
        gain += 8*prizes
    # Ripening Charge can undo exactly three counters on a Grass attachment.
    if heal and hp > 170 >= after and prizes > 1:
        gain += 24*prizes
    return gain


def allocation(obs, values, preferred=None):
    """Bounded knapsack over legal options. Return target indices in play order."""
    c, sel = obs['current'], obs['select']
    budget = sel['remainDamageCounter']
    if not 1 <= budget <= 6 or stadium(c) == BATTLE_CAGE:
        return []
    foe = 1-c['yourIndex']
    enemy = c['players'][foe]
    heal = any(m and m['id'] == 150 for m in enemy['active'] + enemy['bench'])
    # dp[spent] is the best distribution over targets visited so far.
    dp = {0: (0, ())}
    indices = sorted(range(len(sel['option'])), key=lambda i: i != preferred)
    for i in indices:
        op = sel['option'][i]
        if op.get('area') != 5 or op.get('playerIndex') != foe:
            continue
        mon = enemy['bench'][op['index']]
        if mon['hp'] <= 0 or protected(mon):
            continue
        cap = min(budget, (mon['hp']+9)//10)
        gains = [utility(mon, k, values.get(mon['id'], 1), heal) for k in range(cap+1)]
        new = dp.copy()
        for used, (score, path) in dp.items():
            for k in range(1, min(cap, budget-used)+1):
                result = score+gains[k]
                if used+k not in new or result > new[used+k][0]:
                    new[used+k] = result, path+(i,)*k
        dp = new
    return list(dp[max(dp)][1])


def counter_choice(obs, values, proposed, conservative):
    """Keep a legal policy setup unless a prize or protection calls for a change."""
    plan = allocation(obs, values, proposed)
    if not plan:
        return proposed
    if not conservative:
        return plan[0]
    if proposed in plan:
        return proposed
    c, s = obs['current'], obs['select']
    bench = c['players'][1-c['yourIndex']]['bench']
    def target(i):
        return bench[s['option'][i]['index']]
    if protected(target(proposed)) or target(proposed)['hp'] <= 0:
        return plan[0]
    for j in dict.fromkeys(plan):
        if target(j)['hp'] <= 10*plan.count(j):
            return j
    return proposed


def redirect(obs, proposed, count, values, ko_only=False):
    """Only move Adrena-Brain off the policy target for a KO or a 200 HP setup."""
    c, sel = obs['current'], obs['select']
    foe = 1-c['yourIndex']
    enemy = c['players'][foe]
    best = (0, 0, 0)
    answer = proposed
    for j, op in enumerate(sel['option']):
        if op.get('playerIndex') != foe or op.get('area') not in (4, 5):
            continue
        if op['area'] == 5 and stadium(c) == BATTLE_CAGE:
            continue
        mon = (enemy['active'] if op['area'] == 4 else enemy['bench'])[op['index']]
        hp = mon['hp']
        prize = values.get(mon['id'], 1)
        score = (prize if 0 < hp <= 10*count else 0,
                 int(200 < hp <= 200+10*count)*prize, int(j == proposed))
        if score > best:
            best, answer = score, j
    return answer if best[0] or (best[1] and not ko_only) else proposed
