"""Short, engine-checked lines to take the final prize or clear the board."""
from cg import api


def signature(turn, context, options):
    # A simulated line is only followed while the real legal choices match.
    return (turn, int(context), tuple((o.get('type'), o.get('area'), o.get('index'),
                                       o.get('attackId'), o.get('playerIndex')) for o in options))


def find_finish(bot, obs, planned):
    cur = obs['current']
    me = cur['yourIndex']
    mine, opp = cur['players'][me], cur['players'][1-me]
    options = obs['select']['option']
    if not obs.get('search_begin_input') or not planned or not opp['active']:
        return []
    # Limit the search to the point of committing to an attack or passing.
    if options[planned[0]]['type'] not in (13, 14):
        return []
    if len(mine['prize']) > 3 and opp['bench']:
        return []
    if mine.get('confused') or not mine['active']:
        return []
    if not any(o['type'] in (12, 13) for o in options):
        return []

    steps = 0
    def explore(state, setup, depth):
        nonlocal steps
        o = state.observation
        c, s = o.current, o.select
        if c.result != -1:
            return [] if c.result == me else None
        if not s or c.yourIndex != me or c.turn != cur['turn'] or depth >= 5:
            return None
        # The engine waits for the prize selection before declaring victory.
        # When every remaining prize is taken its identity cannot change the line.
        if (s.context == 7 and s.option and all(op.area == 6 for op in s.option)
                and s.maxCount == len(c.players[me].prize)):
            child = api.search_step(state.searchId, list(range(s.maxCount)))
            return [] if child.observation.current.result == me else None
        choices = []
        if s.context == 46:
            # Do not depend on winning a coin flip (Rapid-Fire Combo).
            choices = [(j, setup) for j, op in enumerate(s.option) if op.type == 2]
        elif s.context == 0:
            choices = [(j, False) for j, op in enumerate(s.option)
                       if op.type == 13 and op.attackId != 19]
            if setup:
                for j, op in enumerate(s.option):
                    if op.type == 12 or (op.type == 7 and c.players[me].hand[op.index].id == 1182):
                        choices.append((j, False))
                    elif op.type == 8 and op.inPlayArea == 4:
                        choices.append((j, False))
        elif s.maxCount == 1 and s.context in (3, 4, 15, 25, 43):
            choices = [(j, False) for j in range(len(s.option))]
        for j, further in choices:
            if steps >= 24:
                break
            steps += 1
            child = api.search_step(state.searchId, [j])
            tail = explore(child, further, depth+1)
            if tail is not None:
                if s.context == 46:
                    return tail
                sig = signature(c.turn,s.context,[vars(opt) for opt in s.option])
                return [(sig, j)] + tail
        return None

    hidden, _ = bot._determinize(obs)
    try:
        root = api.search_begin(api.to_observation_class(obs), *hidden, manual_coin=True)
        return explore(root, True, 0) or []
    finally:
        api.search_end()
