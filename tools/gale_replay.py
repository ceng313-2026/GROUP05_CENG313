"""Run Gale variants from two public decision points in the engine."""
import argparse
import gzip
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from canopy_bench import ROOT, RUNTIME
sys.path[:0] = [str(ROOT / p) for p in ('vendor', 'bots/gale_v2', 'bots/gale', 'bots/canopy')]
sys.path.insert(0, str(RUNTIME))
import torch
from cg import api
from gale_v2 import GaleV2
from gale import Gale

CASES = {131079654: 76, 131109769: 326}


def load(folder, episode):
    compressed = folder / f'r{episode}.gz'
    if compressed.exists():
        with gzip.open(compressed) as f:
            return json.load(f)
    return json.loads((folder / f'episode-{episode}-replay.json').read_text())


def branch(bot, episode, index):
    """Restore tracker from the seat's own history, then play to turn end."""
    steps = episode['steps']
    seat = next(i for i, x in enumerate(steps[index]) if x['status'] == 'ACTIVE')
    obs = steps[index][seat]['observation']
    turn, rd = obs['current']['turn'], obs['current']['round']
    bot.reset()
    bot.round = rd
    for step in steps[:index]:
        player = step[seat]
        o = player['observation']
        if player['status'] == 'ACTIVE' and o.get('select') and o['current']['round'] == rd:
            bot.tracker.update(o)
            bot.forced_run = bot.forced_run + 1 if bot._forced(o['select']) is not None else 0
    choice = bot(obs)
    # Use the candidate's public deck estimate when available. The base
    # simulator fills unknown opposing zones with our own Basic Pokemon,
    # which can falsely identify a mirror during a replay branch.
    deal = bot.deal(obs) if getattr(bot, 'search', False) else None
    hidden, _ = deal or bot._determinize(obs)
    trace = []
    try:
        # The SDK's typed simulator uses a different pointer from Gale's
        # private search, so inference cannot invalidate the outer scenario.
        state = api.search_begin(api.to_observation_class(obs), *hidden)
        for _ in range(60):
            s = state.observation.select
            c = state.observation.current
            if c.result != -1 or c.turn != turn or c.yourIndex != seat or not s:
                break
            if trace:
                o = asdict(state.observation)
                o['current']['round'] = rd
                choice = bot(o)
            op = s.option[choice[0]] if choice else None
            card = None
            if op and op.type in (7, 8, 9):
                card = c.players[seat].hand[op.index].id
            trace.append((int(s.context), int(op.type) if op else None, card,
                          op.attackId if op else None, c.players[seat].handCount))
            state = api.search_step(state.searchId, choice)
        else:
            raise RuntimeError('scenario exceeded 60 actions')
        us, them = c.players[seat], c.players[1-seat]
        hp = lambda p: p.active[0].hp if p.active and p.active[0] else 0
        return (c.result == seat, us.handCount, hp(us), hp(them)), trace
    finally:
        api.search_end()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=ROOT/'replays/gale_v2')
    parser.add_argument('--samples', type=int, default=20)
    parser.add_argument('--v1', action='store_true')
    parser.add_argument('--v3', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    variants = [Gale, GaleV2] if args.v1 else [GaleV2]
    if args.v3:
        sys.path.insert(0, str(ROOT/'bots/gale_v3'))
        from gale_v3 import GaleV3
        variants.append(GaleV3)
    for cls in variants:
        bot = cls(RUNTIME, ROOT/'bots'/cls.__module__/'deck.csv')
        for eid, idx in CASES.items():
            ep = load(args.folder, eid)
            assert ep['info']['EpisodeId'] == eid
            results = Counter()
            for seed in range(args.samples):
                bot.rng.seed(seed)
                outcome, trace = branch(bot, ep, idx)
                if not seed:
                    print(cls.__name__, eid, trace)
                results[outcome] += 1
            print('won round, hand, own HP, opposing HP', results)
        print('failures, search errors, retries', bot.failures, bot.search_errors, bot.rescues)
        assert not bot.failures and not bot.search_errors and not bot.rescues
