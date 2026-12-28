"""Short tactical lines and public-information simulations of one prize race."""
from collections import Counter
from time import monotonic

from ptcg.rl.search_agent import search_begin_raw, search_step_raw, search_end
from spread import allocation, BOSS, DIVE, DRAGAPULT, BATTLE_CAGE, stadium, DENIAL

MAIN, SWITCH, PRIZES, COUNTERS = 0, 3, 7, 14
ATTACK, PASS = 13, 14


def signature(obs):
    """Bind saved choices to real Pokémon, hand slots, costs and legal options."""
    c, s = obs['current'], obs['select']
    board = tuple((m['serial'], m['hp'], tuple(m['energies']))
                  for p in c['players'] for m in p['active']+p['bench'] if m)
    fields = ('type', 'area', 'index', 'playerIndex', 'inPlayArea', 'inPlayIndex',
              'attackId', 'energyIndex', 'number')
    return (c['turn'], c['yourIndex'], board, stadium(c), s['context'],
            s.get('remainDamageCounter'), tuple(x['serial'] for x in c['players'][c['yourIndex']]['hand']),
            tuple(tuple(o.get(k) for k in fields) for o in s['option']))


def choice(sel, kind, attack=None):
    return next((i for i, op in enumerate(sel['option']) if op['type'] == kind
                 and (attack is None or op.get('attackId') == attack)), None)


def profile_deal(bot, obs):
    """Respect visible cards and split a single unseen pool without replacement."""
    tracker = bot.tracker
    visible = tracker.opp_visible()
    hand_size, deck_size, prizes = tracker.opp_counts()
    hand = list(tracker.opp_known_hand.values())
    deck = list(tracker.opp_known_deck.values())
    if len(hand) > hand_size:
        hand = []
    if len(deck) > deck_size:
        deck = []
    known = visible + Counter(hand) + Counter(deck)
    template = max(bot.profiles, key=lambda p: sum((known & p).values()))
    pool = list((template-known).elements())
    bot.rng.shuffle(pool)
    n, m = hand_size-len(hand), deck_size-len(deck)
    if n+m+prizes != 60-sum(known.values()) or len(pool) < n+m+prizes:
        return None
    hand.extend(pool[:n])
    deck.extend(pool[n:n+m])
    prize = pool[n+m:n+m+prizes]
    guess = list(visible.elements()) + deck + prize + hand
    hidden, _ = bot._determinize(obs)
    return (*hidden[:2], deck, prize, hand, []), guess


def step(state, j):
    return search_step_raw(state['searchId'], [j])


def prize_count(obs):
    s = obs.get('select')
    if (s and s['context'] == PRIZES and s['option']
            and all(op.get('area') == 6 for op in s['option'])):
        return s['maxCount']
    return 0


def attack_line(bot, state, j, me):
    """Apply the attack and counter choices. Stop before any hidden draw."""
    line = [(signature(state['observation']), j)]
    state = step(state, j)
    for _ in range(6):
        obs = state['observation']
        c, s = obs['current'], obs.get('select')
        if (c['result'] != -1 or c['yourIndex'] != me or not s
                or s['context'] != COUNTERS):
            break
        plan = allocation(obs, bot._prize_risk)
        j = plan[0] if plan else 0
        line.append((signature(obs), j))
        state = step(state, j)
    obs = state['observation']
    c = obs['current']
    take = prize_count(obs) if c['yourIndex'] == me and c['result'] == -1 else 0
    won = c['result'] == me
    if take and take == len(c['players'][me]['prize']):
        taken = search_step_raw(state['searchId'], list(range(take)))
        won = taken['observation']['current']['result'] == me
    return state, line, take, won


def follow(bot, state, me, guess, turn, deadline):
    """Play through the opposing response and our next turn with isolated trackers."""
    trackers = bot._sim_trackers(me, guess)
    forced = [0, 0]
    for _ in range(66):
        obs = state['observation']
        c, s = obs['current'], obs.get('select')
        if c['result'] != -1:
            return 0 if c['result'] == 2 else (10 if c['result'] == me else -10)
        if c['turn'] >= turn+3:
            us, foe = c['players'][me], c['players'][1-me]
            return len(foe['prize'])-len(us['prize'])
        if not s or monotonic() >= deadline:
            return None
        seat = c['yourIndex']
        tracker = trackers[seat]
        tracker.update(obs)
        answer = bot._forced(s)
        if answer is not None:
            forced[seat] += 1
        else:
            if s['context'] == COUNTERS and (s.get('effect') or {}).get('id') == DRAGAPULT:
                plan = allocation(obs, bot._prize_risk)
                answer = [plan[0]] if plan else None
            if answer is None:
                answer = bot._decompose(obs, tracker, forced[seat], sample=False)
            forced[seat] = 0
        state = search_step_raw(state['searchId'], answer)
    return None


def evaluate_targets(bot, root, boss, proposed, me):
    """Explore legal gust targets, including a direct Dive if Boss is optional."""
    options = []
    prefix = []
    if boss is not None:
        obs = root['observation']
        dive = choice(obs['select'], ATTACK, DIVE)
        if dive is None:
            return []
        options.append((None, root, dive))
        prefix = [(signature(obs), boss)]
        root = step(root, boss)
    obs = root['observation']
    c, s = obs['current'], obs.get('select')
    if not s or s['context'] != SWITCH or c['yourIndex'] != me:
        return []
    foe = c['players'][1-me]
    for j, op in enumerate(s['option']):
        if op.get('playerIndex') != 1-me or op.get('area') != 5:
            continue
        target = foe['bench'][op['index']]
        if boss is not None and target['hp'] > 200 and not DENIAL.get(target['id']):
            continue
        child = step(root, j)
        sel = child['observation'].get('select')
        if sel and sel['context'] == MAIN:
            dive = choice(sel, ATTACK, DIVE)
            if dive is not None:
                options.append((j, child, dive))
    branches = []
    for j, node, attack in options:
        curr = node['observation']['current']
        target = curr['players'][1-me]['active'][0]
        state, path, take, won = attack_line(bot, node, attack, me)
        if j is not None:
            path = prefix+[(signature(obs), j)]+path
        # A verified win outranks every projection. Preserve the policy on ties.
        deny = DENIAL.get(target['id'], 0) if target['hp'] <= 200 else 0
        rank = (won, take, j == proposed, deny, len(target['energies']))
        branches.append((rank, j, state, path))
        if won:
            break
    return branches


def forecast(bot, obs, answer, boss, committed):
    """Compare keeping and spending Boss, or two legal targets after playing it."""
    c = obs['current']
    me = c['yourIndex']
    proposed = None if boss is not None else answer[0]
    deadline = monotonic() + (3.5 if bot.mode in ('balanced', 'selective') else 1.8)
    deal = profile_deal(bot, obs)
    hidden, guess = deal or bot._determinize(obs)
    try:
        root = search_begin_raw(obs, *hidden)
        branches = evaluate_targets(bot, root, boss, proposed, me)
        if not branches:
            return []
        best = max(branches, key=lambda b:b[0])
        if best[0][0]:
            bot.changes['verified_win'] += 1
            return best[3]
        if not committed:
            return []
        current = next((b for b in branches if b[1] == proposed), None)
        if current is None:
            return []
        # A spare gust can remove the engine behind the next attack. At
        # equal prizes require evidence from the reply before spending it.
        tie = best[1] == proposed
        if tie:
            alternative = max((b for b in branches if b[1] != proposed
                               and b[0][1] == current[0][1] and b[0][3] >= 60
                               and b[0][3] > current[0][3]),
                              key=lambda b:b[0], default=None)
            if alternative is None:
                return []
            best = alternative
        prefer_alternative = not tie and bot.mode != 'selective'
        if deal and bot.lookahead and not bot.searched and monotonic() < deadline:
            bot.searched = True
            bot.changes['forecasts'] += 1
            results = [follow(bot, b[2], me, guess, c['turn'], deadline)
                       for b in (current, best)]
            if None not in results:
                bot.changes['completed'] += 1
                if results[0] > results[1]:
                    bot.changes['kept_after_reply'] += 1
                    return []
                if not tie and results[1] >= results[0]:
                    prefer_alternative = True
                elif tie and results[1] >= results[0]+2:
                    bot.changes['denial_after_reply'] += 1
                    prefer_alternative = True
            else:
                bot.changes['cutoff'] += 1
        if not prefer_alternative:
            return []
        # At a mandatory gust prompt keep control of subsequent setup actions.
        bot.changes['prize_gust'] += 1
        return best[3] if boss is not None else best[3][:1]
    finally:
        search_end()


def setup_moves(obs):
    """Restrict preparation to revealed evolutions, basic attachments and retreats."""
    c, s = obs['current'], obs['select']
    me = c['yourIndex']
    us = c['players'][me]
    for i, op in enumerate(s['option']):
        if s['context'] == MAIN:
            if op['type'] == 12:
                yield i
            elif op['type'] in (8, 9):
                cid = us['hand'][op['index']]['id']
                zone = us['active'] if op['inPlayArea'] == 4 else us['bench']
                unit = zone[op['inPlayIndex']]
                if unit['id'] not in (120, DRAGAPULT):
                    continue
                if cid == DRAGAPULT or (cid in (2, 5) and cid not in unit['energies']):
                    yield i
        elif s['maxCount'] == 1 and s['context'] in (SWITCH, 4):
            if (op.get('playerIndex') == me and op.get('area') == 5
                    and us['bench'][op['index']]['id'] in (120, DRAGAPULT)):
                yield i
        elif s['context'] == 30 and s['maxCount'] == 1:
            yield i


def find_dive(bot, obs, require_prize):
    """Try a short setup only at the point of passing or using a weaker attack."""
    c = obs['current']
    me = c['yourIndex']
    us = c['players'][me]
    if (us.get('confused') or us.get('asleep') or not obs.get('search_begin_input')
            or not any(m['id'] in (120, DRAGAPULT) and m['energies']
                       for m in us['active']+us['bench'])):
        return []
    if not any(op['type'] in (8, 9, 12) for op in obs['select']['option']):
        return []
    hidden, _ = bot._determinize(obs)
    budget = 28
    try:
        frontier = [(search_begin_raw(obs, *hidden), [])]
        while frontier:
            state, path = frontier.pop()
            node = state['observation']
            cur, sel = node['current'], node.get('select')
            if (not sel or cur['turn'] != c['turn'] or cur['yourIndex'] != me
                    or cur['result'] != -1):
                continue
            if sel['context'] == MAIN:
                dive = choice(sel, ATTACK, DIVE)
                if dive is not None:
                    _, finish, prizes, won = attack_line(bot, state, dive, me)
                    if won or prizes or not require_prize:
                        return path+finish
                    continue
            if len(path) >= 5:
                continue
            key = signature(node)
            for j in setup_moves(node):
                if budget <= 0:
                    break
                budget -= 1
                frontier.append((step(state, j), path+[(key, j)]))
        return []
    finally:
        search_end()
