"""Compare Wisp against the original Dragapult pilot on three observed fields."""
import argparse
from pathlib import Path
import numpy as np

from canopy_bench import HIGH
from gale_compare import DEC20, compare, samples

# Gale v3 faced these archetypes in 74 of the first 79 completed BO3s.
START = dict(hydrapple=38, alakazam=12, kangaskhan=8, lucario=7, petit=6,
             double_froslass=2, festival=1)
# Keep Canopy's top team counts but use the fast Excadrill proxy.
UPPER = {('fast_excadrill' if k == 'excadrill' else k): v for k, v in HIGH.items()}
OPPONENTS = tuple(START | DEC20 | UPPER)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline', type=Path)
    p.add_argument('candidate', type=Path)
    args = p.parse_args()
    a, b = [samples(path, OPPONENTS) for path in (args.baseline, args.candidate)]
    rng = np.random.default_rng(154)
    for opp in OPPONENTS:
        if not len(a[opp]) or not len(b[opp]):
            p.error(f'Missing opponent {opp}')
        print(opp, f'{a[opp].sum():g}/{len(a[opp])}', f'{b[opp].sum():g}/{len(b[opp])}')
    for name, weights in [('Equal', dict.fromkeys(OPPONENTS, 1)), ('V3 opening field', START),
                          ('V1 field', DEC20), ('Upper field', UPPER)]:
        print(name, end=' ')
        compare(a, b, weights, rng)


if __name__ == '__main__':
    main()
