"""Compare independent BO3 samples, stratified by opposing deck."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from canopy_bench import GALE_MIX

# Additional check using 210 of Gale's first 233 public opponents.
DEC20 = dict(petit=43, blaziken=10, double_froslass=44, lopunny=10,
             alakazam=54, lucario=17, fast_excadrill=13, festival=19)


def samples(path, opponents=GALE_MIX):
    rows = json.loads(path.read_text())
    assert len({r[0] for r in rows}) == 1
    assert len({(r[1], r[2]) for r in rows}) == len(rows)
    ok = [r for r in rows if r[3] in (0, 1, 2) and not (len(r)>9 and r[9])]
    print(path.name, 'valid', len(ok), 'excluded', len(rows)-len(ok),
          'rounds', np.sum([r[4] for r in ok], axis=0).tolist())
    print('errors, retries, overrides, search errors', np.sum([r[5:9] for r in ok], axis=0).tolist())
    print('events', sum((Counter(r[11]) for r in ok if len(r)>11), Counter()))
    return {opp: np.array([{0: 1., 1: 0., 2: .5}[r[3]] for r in ok if r[1]==opp])
            for opp in opponents}


def compare(a, b, weights, rng):
    # Resample whole matches, independently for each bot and opposing pilot.
    # The simulator does not offer paired shuffles.
    delta = np.zeros(20000)
    rates = np.zeros(2)
    for opp, weight in weights.items():
        w = weight/sum(weights.values())
        for j, scores in enumerate([a[opp], b[opp]]):
            rates[j] += w*scores.mean()
            support, counts = np.unique(scores, return_counts=True)
            boot = rng.multinomial(len(scores), counts/len(scores), len(delta))
            delta += (2*j-1)*w*(boot @ support)/len(scores)
    lo, hi = np.quantile(delta, [.025, .975])
    print(f'{rates[0]:.2%} to {rates[1]:.2%}, change {(rates[1]-rates[0])*100:+.2f} pp, '
          f'95% bootstrap interval [{lo*100:+.2f}, {hi*100:+.2f}] pp')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('control', type=Path)
    p.add_argument('candidate', type=Path)
    args = p.parse_args()
    a, b = samples(args.control), samples(args.candidate)
    rng = np.random.default_rng(830)
    for opp in GALE_MIX:
        print(opp, f'{a[opp].sum():g}/{len(a[opp])}', f'{b[opp].sum():g}/{len(b[opp])}')
    print('Equal mix', end=' ')
    compare(a, b, dict.fromkeys(GALE_MIX, 1), rng)
    print('Gale mix', end=' ')
    compare(a, b, GALE_MIX, rng)
    print('Dec 20 mix', end=' ')
    compare(a, b, DEC20, rng)


if __name__ == '__main__':
    main()
