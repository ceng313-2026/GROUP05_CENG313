"""BO3 benchmark with separate recent and top-team weightings.

The PPO opponents simulate deck lists, not the original Kaggle players.
Each worker gets an isolated simulator, model cache and trackers.
"""
import argparse
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'build/canopy'
RUNTIME = WORK / 'runtime'
BOT = ROOT / 'bots/canopy'
# LAD's Dec 12-18 sample, restricted to covered archetypes. Divide
# the 56 Dragapult observations between distinct pilots and variants.
RECENT = dict(lad=18, petit=19, blaziken=19, lopunny=50, alakazam=44,
              hydrapple=8, lucario=8, excadrill=13, banette=3)
# Top 16 best entries, plus two high-rated secondary submissions.
HIGH = dict(kangaskhan=6, petit=1, blaziken=3, alakazam=2, banette=2,
            lucario=1, excadrill=1, hydrapple=1, lopunny=1)
DECKS = dict(petit=57699225, blaziken=59798330, lopunny=58957556, lucario=59048722,
             hydrapple=59391461, banette=60009893, alakazam=58161343,
             kangaskhan=59253705, excadrill=59978870, double_froslass=59399315,
             festival=58071982)
# 101 of Gale's first 113 matches. Split out the frequently seen second
# Froslass and keep the original Excadrill control in the older scorecards.
GALE_MIX = dict(petit=25, blaziken=6, double_froslass=22, lopunny=7,
                alakazam=17, lucario=9, fast_excadrill=6, festival=9)


def worker(jobs):
    sys.path[:0] = [str(ROOT/'vendor'), str(RUNTIME), str(BOT), str(ROOT/'bots/gale'),
                    str(ROOT/'bots/gale_v2'), str(ROOT/'bots/gale_v3'), str(ROOT/'bots/wisp')]
    import torch
    import arena
    from canopy_policy import Canopy
    torch.set_num_threads(1)
    cache = {}

    def load(name, seat):
        key = (name, seat)
        if key not in cache:
            if name == 'lad':
                b = arena.load_bot(ROOT/'bots/student2_lad')
                cache[key] = b.agent, b.deck
            elif name.split(':')[0] == 'wisp':
                from wisp import Wisp
                _, _, config = name.partition(':')
                mode, _, custom = config.partition(':')
                deck = Path(custom) if custom else ROOT/'bots/wisp/deck.csv'
                ai = Wisp(RUNTIME, deck, mode or 'selective')
                cache[key] = ai, ai.deck
            elif name == 'gale':
                from gale import Gale
                ai = Gale(RUNTIME, ROOT/'bots/gale/deck.csv')
                cache[key] = ai, ai.deck
            elif name == 'fast_excadrill':
                from gale_opponents import FastExcadrill
                ai = FastExcadrill(RUNTIME, ROOT/'decks/canopy/excadrill.csv')
                cache[key] = ai, ai.deck
            elif name.split(':')[0] == 'gale_v3':
                from gale_v3 import GaleV3
                ai = GaleV3(RUNTIME, ROOT/'bots/gale_v3/deck.csv', *name.split(':')[1:])
                cache[key] = ai, ai.deck
            elif name.split(':')[0] == 'gale_v2':
                from gale_v2 import GaleV2
                _, _, config = name.partition(':')
                variant, _, deck_override = config.partition(':')
                deck = Path(deck_override) if deck_override else ROOT/'bots/gale_v2/deck.csv'
                ai = GaleV2(RUNTIME, deck, variant=variant)
                cache[key] = ai, ai.deck
            else:
                deck = ROOT/'decks/canopy'/f'{name}.csv' if name in DECKS else BOT/'deck.csv'
                if name in DECKS or name == 'base':
                    ai = Canopy(RUNTIME, deck, tactics=False)
                else:
                    file, strength, tactical = name.split(':')
                    ai = Canopy(RUNTIME, deck, Path(file), float(strength), bool(int(tactical)))
                cache[key] = ai, ai.deck
        return cache[key]

    for name, opponent, i in jobs:
        a, da = load(name, 0)
        b, db = load(opponent, 1)
        before = [getattr(a, k, 0) for k in ('failures','rescues','finishes','search_errors')]
        previous = getattr(a, 'changes', Counter()).copy()
        opp_errors = getattr(b, 'failures', 0)
        metrics = ('rounds', 'makers', 'drills')
        timing = [getattr(b, k, 0) for k in metrics]
        match = arena.play_match(a, b, da, db, bo3=True, reverse_first=bool(i % 2))
        delta = [getattr(a, k, 0)-v for k,v in zip(('failures','rescues','finishes','search_errors'), before)]
        errors = [x['error'] for x in match['rounds'] if x['error']]
        if getattr(b, 'failures', 0) != opp_errors:
            errors.append('opponent fallback')
        row = [name,opponent,i,match['winner'],match['wins'],*delta]
        if opponent == 'fast_excadrill' or hasattr(a, 'changes'):
            stats = [getattr(b,k)-v for k,v in zip(metrics,timing)] if opponent == 'fast_excadrill' else []
            row += [errors, stats, getattr(a, 'changes', Counter()) - previous]
        elif errors:
            row.append(errors)
        print(json.dumps(row), flush=True)


def summarize(rows):
    data = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if len(r) > 9 and r[9]:
            print('Excluded invalid match', r[:3], r[9])
    rows = [r for r in rows if len(r) <= 9 or not r[9]]
    for name,opp,_,winner,*_ in rows:
        data[name][opp].append({0:1.,1:0.,2:.5}[winner])
    for name, scores in data.items():
        rates = {opp:sum(w)/len(w) for opp,w in scores.items()}
        print(name, ' '.join(f'{k}={sum(v):g}/{len(v)}' for k,v in sorted(scores.items())))
        own = [r for r in rows if r[0] == name]
        wins, losses, draws = [sum(r[3] == i for r in own) for i in range(3)]
        print(f'  BO3 W/L/D {wins}/{losses}/{draws}')
        for seat in (0, 1):
            games = [r for r in own if r[2] % 2 == seat]
            if games:
                print(f'  reverse_first={bool(seat)} wins {sum(r[3] == 0 for r in games)}/{len(games)}')
        changes = Counter()
        for r in own:
            if len(r) > 11:
                changes.update(r[11])
        if changes:
            print('  tactical decisions', dict(changes))
        timings = [r[10] for r in own if len(r) > 10 and r[10]]
        if timings:
            print('  Excadrill rounds, Metal Maker by T4, powered Drill by T6',
                  *map(sum, zip(*timings)))
        for key,weights in [('recent',RECENT),('high',HIGH),('Gale mix', GALE_MIX)]:
            if set(weights) <= rates.keys():
                rate = sum(rates[k]*w for k,w in weights.items())/sum(weights.values())
                print(f'  {key} {rate:.1%}')
        labels = ('exceptions', 'retries', 'tactical overrides', 'search errors')
        for j, label in enumerate(labels, 5):
            if all(len(r) > j for r in own):
                print(f'  {label} {sum(r[j] for r in own)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bots', nargs='+', default=['gale','lopunny','lad'])
    parser.add_argument('--opps', nargs='+', default=['lad',*DECKS,'fast_excadrill'])
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--matches',type=int,default=12)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.matches < 1 or args.workers < 1:
        parser.error('matches and workers must both be positive')
    jobs=[(c,o,i) for i in range(args.matches) for o in args.opps for c in args.bots]
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    def run(index):
        batch = jobs[index::args.workers]
        path = args.out.with_suffix(f'.{index}.jsonl')
        with path.open('w') as out:
            p=subprocess.run([sys.executable,__file__,'--worker'],input=json.dumps(batch),
                             text=True,stdout=out,stderr=subprocess.PIPE,env=env)
        if p.returncode:
            raise RuntimeError(p.stderr[-2000:])
        return [json.loads(line) for line in path.read_text().splitlines()]
    with ThreadPoolExecutor(args.workers) as pool:
        batches=pool.map(run,range(args.workers))
        rows=[r for batch in batches for r in batch]
    assert len(rows)==len(jobs)
    args.out.write_text(json.dumps(rows))
    summarize(rows)
    if any(len(r) > 9 and r[9] for r in rows):
        raise SystemExit('Invalid matches saved for review. See exclusions above.')


if __name__=='__main__':
    if sys.argv[1:]==['--worker']:
        worker(json.load(sys.stdin))
    else:
        main()
