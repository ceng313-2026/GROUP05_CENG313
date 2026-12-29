"""Cache frozen PPO option representations from public BO3 replays."""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'build/canopy/runtime'
DATA = ROOT / 'replays/canopy'
CACHE = ROOT / 'build/canopy/features'
sys.path[:0] = [str(RUN), str(ROOT / 'vendor')]
from ptcg.rl.search_agent import SearchAgent, InfoTracker, encode
from ptcg.rl.buffers import OBS_SIZE, OFFSETS, STOP, OPT_INT, MAX_OPTIONS

PILOTS = (59253705, 59928585, 59943459, 57697887, 59748389)


def decisions(episode, seat, *, expected_deck=None, with_round=False):
    deck = episode['steps'][0][0]['visualize'][0]['action'][seat]
    if expected_deck is None:
        assert 756 in deck and 96 in deck and len(deck) == 60
    elif sorted(deck) != sorted(expected_deck):
        raise ValueError('Unexpected replay deck')
    prev, forced = None, 0
    steps = episode['steps']
    for step, nxt in zip(steps, steps[1:]):
        player = step[seat]
        if player.get('status') != 'ACTIVE':
            continue
        obs = player['observation']
        sel = obs.get('select')
        if not sel:
            continue
        rd = obs['current']['round']
        if rd != prev:
            prev, tracker, forced = rd, InfoTracker(deck), 0
        tracker.update(obs)
        if SearchAgent._forced(sel) is not None:
            forced += 1
            continue
        answer = nxt[seat]['action']
        if isinstance(answer, dict):
            answer = answer['action']
        picked = []
        for choice in [*answer, STOP]:
            if len(picked) == sel['maxCount']:
                break
            stop_ok = len(picked) >= sel['minCount'] and (sel['maxCount'] > 1 or not sel['minCount'])
            row = np.zeros(OBS_SIZE, np.float32)
            encode(row, obs, picked, stop_ok, forced, tracker=tracker)
            mask = row[slice(*OFFSETS['opt_mask'])]
            if choice >= MAX_OPTIONS or (choice == STOP and not stop_ok):
                break
            label = choice
            if not mask[label]:
                # The encoder merges identical cards. Remap the replay index
                # to the representative for the same card and action.
                opts = row[slice(*OFFSETS['opt_int'])].reshape(MAX_OPTIONS, OPT_INT)
                equal = np.all(opts == opts[choice], axis=1)
                matches = np.flatnonzero(equal & (mask > 0))
                if not len(matches):
                    break
                label = int(matches[0])
            if mask.sum() > 1 and sel['context'] != 41:
                item = row, label, sel['context']
                yield (*item, rd) if with_round else item
            picked.append(choice)
        forced = 0


@torch.inference_mode()
def cache(policy, features, episode, seat, dest):
    rows, labels, ctx = zip(*decisions(episode, seat))
    rows = torch.from_numpy(np.stack(rows))
    mask = rows[:, slice(*OFFSETS['opt_mask'])].bool()
    counts = mask.sum(1).numpy()
    labels = np.array([int(m[:i].sum()) for m, i in zip(mask, labels)])
    feat, pred = [], []
    for offset in range(0, len(rows), 48):
        sl = slice(offset, offset + 48)
        logits = policy.forward_policy(rows[sl])
        valid = mask[sl]
        feat.append(features[0][valid].half().numpy())
        pred.append(logits[valid].numpy())
    temp = dest.with_suffix('.tmp')
    with temp.open('wb') as out:
        np.savez(out, x=np.concatenate(feat), logits=np.concatenate(pred),
                 n=counts, y=labels, ctx=ctx)
    temp.replace(dest)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch', type=int, default=0, help='stop after this many idle seconds')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    CACHE.mkdir(parents=True, exist_ok=True)
    sa = SearchAgent(RUN/'model.pt', ROOT/'bots/canopy/deck.csv', temp=0)
    features = []
    def capture(_module, inputs):
        features[:] = [inputs[0]]
    sa.policy.score_mlp.register_forward_pre_hook(capture)
    records = json.loads((DATA/'matches.json').read_text())
    start = last = time.monotonic()
    total = count = 0
    while True:
        for e in records:
            path = DATA / f"{e['id']}.json.gz"
            if not path.is_file():
                continue
            for a in e['agents']:
                if a['submissionId'] not in PILOTS:
                    continue
                dest = CACHE / f"{e['id']}_{a['index']}.npz"
                if dest.exists():
                    continue
                with gzip.open(path) as f:
                    episode = json.load(f)
                assert episode['info']['EpisodeId'] == e['id']
                total += cache(sa.policy, features, episode, a['index'], dest)
                count += 1
                last = time.monotonic()
                if count == 1 or count % 10 == 0:
                    print(f'{count} seats, {total} decisions, {last-start:.1f}s', flush=True)
        if time.monotonic() - last >= args.watch:
            break
        time.sleep(2)


if __name__ == '__main__':
    main()
