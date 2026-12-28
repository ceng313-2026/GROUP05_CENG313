"""Gale v2. Decisions use the acting player's public board and tracked deck."""
from collections import Counter, deque

from gale import (Gale, LOPUNNY, FROSLASS, BOSS, BALLOON, candidates, key,
                  search_begin_raw, search_step_raw, search_end)

BUNEARY, SNORUNT, ROTOM = 848, 860, 174
DUNSPARCE, DUDUNSPARCE = 305, 66
HILDA, WALLY, LILLIE = 1225, 1229, 1227
MIST, WATER, ENRICHING = 11, 3, 13
MAIN, SWITCH, TO_HAND = 0, 3, 7
PLAY, ATTACH, EVOLVE, ABILITY, RETREAT, ATTACK, PASS = 7, 8, 9, 10, 12, 13, 14
DRAW_SUPPORTERS = (HILDA, LILLIE, WALLY)


def board(player):
    return player['active'] + player['bench']


def card(player, op):
    if op['type'] in (PLAY, ATTACH, EVOLVE):
        return player['hand'][op['index']]['id']
    if op['type'] == ABILITY:
        zone = player['active'] if op['area'] == 4 else player['bench']
        return zone[op['index']]['id']
    return None


def first_index(options, predicate):
    return next((i for i, op in enumerate(options) if predicate(op)), None)


def disruption_target(enemy):
    """Find a unique early evolution source on the opposing bench."""
    ids = [m['id'] for m in board(enemy)]
    for basic, evolution in ((1387, 1406), (333, 678), (85, 86)):
        if evolution not in ids and ids.count(basic) == 1 and basic in ids[1:]:
            return basic
    return None


def finish(bot, obs, budget=32, target=None):
    """Search breadth first so Boss targets compete before long setup lines.

    Require a terminal result or a prize prompt for the specified target.
    No hidden draws, opponent moves or deck searches are part of a sequence.
    """
    c = obs['current']
    me = c['yourIndex']
    us = c['players'][me]
    if not obs.get('search_begin_input') or us['confused'] or us['asleep']:
        return []
    hidden, _ = bot._determinize(obs)
    try:
        root = search_begin_raw(obs, *hidden)
        queue = deque([(root, [])])
        while queue and budget:
            state, path = queue.popleft()
            o = state['observation']
            cur, sel = o['current'], o['select']
            if (len(path) >= 6 or not sel or cur['turn'] != c['turn']
                    or cur['yourIndex'] != me or cur['result'] != -1):
                continue
            moves = list(candidates(o, -1))
            if target and sel['context'] == SWITCH:
                foe = cur['players'][1-me]
                moves = [i for i in moves if sel['option'][i].get('playerIndex') == me
                         or foe['bench'][sel['option'][i]['index']]['id'] == target]
            if sel['context'] == MAIN:
                moves.sort(key=lambda i: {ATTACK: 0, PLAY: 1, RETREAT: 2}.get(
                    sel['option'][i]['type'], 3))
                if target and cur['players'][1-me]['active'][0]['id'] != target:
                    moves = [i for i in moves if sel['option'][i]['type'] == PLAY]
                elif cur['stadium']:
                    moves.extend(i for i, x in enumerate(sel['option']) if x.get('attackId') == 230)
                elif cur['players'][me]['active'][0]['id'] == ROTOM:
                    moves.extend(i for i, x in enumerate(sel['option']) if x['type'] == PLAY
                                 and card(cur['players'][me], x) == 1264)
            sig = key(o)
            for j in moves:
                if not budget:
                    break
                budget -= 1
                child = search_step_raw(state['searchId'], [j])
                after = child['observation']
                end, prompt = after['current'], after['select']
                seq = path + [(sig, j)]
                prize_prompt = (prompt and end['result'] == -1 and end['yourIndex'] == me
                                and prompt['context'] == TO_HAND and prompt['option']
                                and all(x.get('area') == 6 for x in prompt['option']))
                if (target and prize_prompt and sel['option'][j]['type'] == ATTACK
                        and cur['players'][1-me]['active'][0]['id'] == target):
                    return seq
                if prize_prompt and prompt['maxCount'] == len(us['prize']):
                    # All remaining prizes are taken, independent of their IDs.
                    taken = search_step_raw(child['searchId'], list(range(prompt['maxCount'])))
                    end = taken['observation']['current']
                if end['result'] == me:
                    return seq
                if sel['option'][j]['type'] != ATTACK:
                    queue.append((child, seq))
        return []
    finally:
        search_end()


def fan_call(sel, us, answer):
    """Trade one excess Dunsparce for a second Buneary, preserving two draws."""
    if not sel.get('deck') or not answer:
        return answer
    ids = [sel['deck'][opt['index']]['id'] for opt in sel['option']]
    counts = Counter(x['id'] for x in board(us) + us['hand'])
    counts.update(ids[j] for j in answer)
    if counts[BUNEARY] != 1 or counts[DUNSPARCE] < 3 or len(board(us)) >= us['benchMax'] + 1:
        return answer
    extra = next((i for i, cid in enumerate(ids) if cid == BUNEARY and i not in answer), None)
    drop = next((j for j in answer if ids[j] == DUNSPARCE), None)
    if extra is None or drop is None:
        return answer
    return [extra if j == drop else j for j in answer]


def ready_froslass(enemy):
    return any(m['id'] == FROSLASS and WATER in m['energies'] for m in board(enemy))


def exposed(us, projected):
    # Include benched Pokémon vulnerable to Boss or Pokémon Catcher.
    return any(m['id'] in (LOPUNNY, FROSLASS) and m['hp'] <= 50 * projected
               for m in board(us))


def reduce_exposure(bot, obs, answer):
    """Spend spare attachments before a hit if prize draws would expose a Mega."""
    c, opts = obs['current'], obs['select']['option']
    me = c['yourIndex']
    us = c['players'][me]
    if (not answer or opts[answer[0]]['type'] != ATTACK or not obs.get('search_begin_input')
            or us['confused'] or not exposed(us, us['handCount'] + 3)):
        return answer
    spare = []
    for j, op in enumerate(opts):
        if op['type'] != ATTACH or card(us, op) not in (MIST, WATER, BALLOON):
            continue
        zone = us['bench'] if op['inPlayArea'] == 5 else us['active']
        m = zone[op['inPlayIndex']]
        cid = card(us, op)
        if cid == MIST and m['id'] in (FROSLASS, SNORUNT):
            continue
        if cid == WATER and m['id'] not in (FROSLASS, SNORUNT):
            continue
        if m['id'] in (DUNSPARCE, DUDUNSPARCE):
            continue
        score = (m['id'] in (LOPUNNY, FROSLASS, BUNEARY, SNORUNT),
                 not m['energies'], cid == BALLOON)
        spare.append((score, j))
    if not spare:
        return answer
    hidden, _ = bot._determinize(obs)
    try:
        root = search_begin_raw(obs, *hidden)
        after = search_step_raw(root['searchId'], answer)['observation']
        end, sel = after['current'], after['select']
        if end['result'] != -1:
            return answer
        take = 0
        if (end['yourIndex'] == me and sel and sel['context'] == TO_HAND
                and sel['option'] and all(x.get('area') == 6 for x in sel['option'])):
            take = sel['maxCount']
        if take >= len(us['prize']):
            return answer
        total = us['handCount'] + take
        # Leave the attack alone if spending available cards cannot help.
        if any(m['id'] in (LOPUNNY, FROSLASS) and 50*(total-1) < m['hp'] <= 50*total
               for m in board(us)):
            return [max(spare)[1]]
        return answer
    finally:
        search_end()


def drawable(us, op):
    cid = card(us, op)
    return ((op['type'] == ABILITY and cid == DUDUNSPARCE)
            or (op['type'] == ATTACH and cid == ENRICHING)
            or (op['type'] == PLAY and cid == LILLIE))


def start_pivot(us, sel, answer, tracker):
    """Use Hilda instead of drawing when a powered Buneary can take over."""
    if not answer or not 5 <= us['handCount'] <= 7:
        return None
    opts = sel['option']
    chosen = opts[answer[0]]
    if (chosen['type'] != ABILITY or chosen['area'] != 5 or card(us, chosen) != DUDUNSPARCE
            or not any(x['type'] == RETREAT for x in opts)
            or us['active'][0]['hp'] > 50 * us['handCount']
            or not any(x['id'] == BUNEARY and not x['appearThisTurn'] and x['energies']
                       for x in us['bench'])):
        return None
    # Do not commit the Supporter based on a guessed deck or unseen prizes.
    if (tracker.my_prize_known is None
            or tracker.my_unseen()[LOPUNNY] <= tracker.my_prize_known[LOPUNNY]
            or any(x['id'] == LOPUNNY for x in us['hand'])):
        return None
    return first_index(opts, lambda x: x['type'] == PLAY and card(us, x) == HILDA)


def pivot_step(us, sel, retreated):
    """Resolve actual search prompts, including an optional empty Energy pick."""
    opts = sel['option']
    if sel['context'] == TO_HAND:
        if ((sel.get('effect') or {}).get('id') != HILDA or not sel.get('deck')
                or not opts or not all(o.get('area') == 1 for o in opts)):
            return None
        available = [sel['deck'][x['index']]['id'] for x in opts]
        if LOPUNNY in available:
            return [available.index(LOPUNNY)]
        if not sel['minCount'] and all(i in (MIST, WATER, ENRICHING) for i in available):
            return []
    if sel['context'] == SWITCH:
        targets = [(us['bench'][x['index']]['hp'], j) for j, x in enumerate(opts)
                   if x['area'] == 5 and us['bench'][x['index']]['id'] == LOPUNNY
                   and us['bench'][x['index']]['energies']]
        if targets:
            return [max(targets)[1]]
    if sel['context'] == MAIN:
        if retreated:
            attack = first_index(opts, lambda x: x.get('attackId') == 1225)
            return [attack] if attack is not None else None
        evolve = first_index(opts, lambda x: x['type'] == EVOLVE and card(us, x) == LOPUNNY
                             and x['inPlayArea'] == 5 and us['bench'][x['inPlayIndex']]['energies'])
        if evolve is not None:
            return [evolve]
        if not any(m['id'] == LOPUNNY and m['energies'] for m in us['bench']):
            return None
        attach = first_index(opts, lambda x: x['type'] == ATTACH and x['inPlayArea'] == 4
                             and card(us, x) in (MIST, WATER))
        if attach is not None and us['handCount'] >= 5:
            return [attach]
        retreat = first_index(opts, lambda x: x['type'] == RETREAT)
        if retreat is not None:
            return [retreat]
    return None


class GaleV2(Gale):
    def __init__(self, runtime, deck, variant=''):
        if variant not in ('', 'no_hand', 'no_finish', 'extra_bunny', 'no_target'):
            raise ValueError(variant)
        self.variant = variant
        self.changes = Counter()
        super().__init__(runtime, deck)

    def reset(self):
        super().reset()
        self.pivot_turn = None

    def tactical(self, obs, answer):
        s, c = obs['select'], obs['current']
        me = c['yourIndex']
        us, enemy = c['players'][me], c['players'][1-me]
        ctx, opts = s['context'], s['option']
        if ctx not in (MAIN, SWITCH, 4, 30, TO_HAND) or not us['active'] or not enemy['active']:
            self.line.clear()
            return answer
        if self.line and self.line[0][0] != key(obs):
            self.line.clear()
        if self.line:
            return super().tactical(obs, answer)
        if ctx == MAIN and answer and self.variant != 'no_finish':
            chosen = opts[answer[0]]
            if ((len(us['prize']) <= 3 or not enemy['bench']) and
                    (chosen['type'] == RETREAT or drawable(us, chosen)
                     or card(us, chosen) in DRAW_SUPPORTERS + (BOSS,)) and
                    any(x['type'] in (ATTACK, RETREAT) for x in opts)):
                try:
                    self.line = finish(self, obs)
                except (RuntimeError, ValueError, KeyError, IndexError, TypeError):
                    self.search_errors += 1
                if self.line:
                    self.changes['win'] += 1
                    return super().tactical(obs, answer)

        if (ctx == MAIN and answer and self.variant != 'no_target' and 2 <= c['turn'] <= 5
                and any(o['type'] == PLAY and card(us, o) == BOSS for o in opts)):
            target = disruption_target(enemy)
            chosen = opts[answer[0]]
            if target and (chosen['type'] in (ATTACK, PASS) or
                           (target in (1387, 333) and card(us, chosen) in DRAW_SUPPORTERS)):
                try:
                    self.line = finish(self, obs, budget=20, target=target)
                except (RuntimeError, ValueError, KeyError, IndexError, TypeError):
                    self.search_errors += 1
                if self.line:
                    self.changes['disrupt'] += 1
                    return super().tactical(obs, answer)

        proposed = answer
        if self.variant != 'no_hand' and ready_froslass(enemy):
            if self.pivot_turn == c['turn']:
                choice = pivot_step(us, s, c['retreated'])
                if choice is not None:
                    proposed = choice
                elif ctx != 30:
                    self.pivot_turn = None
            elif ctx == MAIN:
                hilda = start_pivot(us, s, answer, self.tracker)
                if hilda is not None:
                    self.pivot_turn = c['turn']
                    proposed = [hilda]
            if proposed != answer:
                self.changes['hand'] += 1
        if (ctx == TO_HAND and self.variant == 'extra_bunny'
                and (s.get('effect') or {}).get('id') == ROTOM
                and any(m['id'] in (119, 120, 121) for m in board(enemy))
                and any(x['id'] == DUNSPARCE for x in board(us))):
            proposed = fan_call(s, us, answer)
            if proposed != answer:
                self.changes['setup'] += 1
        if (ctx == SWITCH and self.variant != 'no_target' and c['turn'] <= 5
                and answer and opts[answer[0]].get('playerIndex') == 1-me):
            basic = disruption_target(enemy)
            if basic:
                target = first_index(opts, lambda x: x.get('area') == 5 and
                                     enemy['bench'][x['index']]['id'] == basic)
                if target is not None:
                    proposed = [target]
                    self.changes['target'] += int(proposed != answer)
        action = super().tactical(obs, proposed)
        if (ctx == MAIN and self.variant != 'no_hand' and not self.line
                and ready_froslass(enemy)):
            try:
                safer = reduce_exposure(self, obs, action)
            except (RuntimeError, ValueError, KeyError, IndexError, TypeError):
                self.search_errors += 1
                return action
            if safer != action:
                self.changes['pre_attack'] += 1
                return safer
        return action
