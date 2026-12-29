"""Cache legal choices and round outcomes from a pilot's own observations."""
import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

from canopy_extract import decisions, ROOT, OBS_SIZE

WORK = ROOT/'build/gale_v3'
DATA = ROOT/'replays/gale_v3'
CACHE = WORK/'choices'
DECK = sorted(map(int, (ROOT/'bots/gale/deck.csv').read_text().split()))


def winners(episode):
    scores = {}
    for step in episode['steps']:
        for player in step:
            if player['status'] == 'ACTIVE' and player['observation'].get('current'):
                c = player['observation']['current']
                scores.setdefault(c['round'], [p['win'] for p in c['players']])
    # A later round can only start once the preceding round has ended.
    out = {}
    rounds = sorted(scores)
    for a, b in zip(rounds, rounds[1:]):
        delta = [y-x for x, y in zip(scores[a], scores[b])]
        out[a] = delta.index(1) if sum(delta) == 1 else -1
    rewards = episode['rewards']
    out[rounds[-1]] = rewards.index(1) if 1 in rewards else -1
    return out


def save(episode, seat, dest):
    outcomes = winners(episode)
    items = list(decisions(episode, seat, expected_deck=DECK, with_round=True))
    if not items:
        raise ValueError('empty replay')
    rows, labels, context, rounds = zip(*items)
    targets = [float(outcomes[r] == seat) if outcomes[r] >= 0 else .5 for r in rounds]
    # Positions are sparse. Keep float32 values and reconstruct each minibatch losslessly.
    x = np.stack(rows).reshape(-1)
    idx = np.flatnonzero(x).astype(np.int32)
    temp = dest.with_suffix('.part')
    with temp.open('wb') as stream:
        np.savez(stream, idx=idx, data=x[idx], labels=labels, context=context,
                 target=np.float32(targets), rounds=rounds)
    temp.replace(dest)
    return len(items)


def restore(path):
    with np.load(path, allow_pickle=False) as z:
        y = z['labels']
        x = np.zeros((len(y), OBS_SIZE), np.float32)
        x.ravel()[z['idx']] = z['data']
        return x, y, z['context'], z['target']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', type=int, default=0)
    parser.add_argument('--pilots', type=int, nargs='+', default=[58957556])
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    start = last = time.monotonic()
    count = total = 0
    while True:
        for manifest in sorted(DATA.glob('*.json')):
            for record in json.loads(manifest.read_text()):
                path = DATA / f"{record['id']}.json.gz"
                if not path.exists():
                    continue
                for a in record['agents']:
                    if a['submissionId'] not in args.pilots:
                        continue
                    dest = CACHE / f"{a['submissionId']}_{record['id']}_{a['index']}.npz"
                    if dest.exists():
                        continue
                    with gzip.open(path) as f:
                        episode = json.load(f)
                    assert episode['info']['EpisodeId'] == record['id']
                    total += save(episode, a['index'], dest)
                    del episode
                    count += 1
                    last = time.monotonic()
                    if count == 1 or count % 20 == 0:
                        print(f'{count} seats, {total} decisions, {last-start:.1f}s', flush=True)
        if time.monotonic() - last >= args.watch:
            break
        time.sleep(3)


if __name__ == '__main__':
    main()
