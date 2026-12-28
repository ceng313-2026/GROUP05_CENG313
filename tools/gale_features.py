"""Cache the frozen attention trunk, keeping only tokens used by legal moves."""
import argparse
import time

import numpy as np
import torch

from gale_extract import CACHE, ROOT, WORK, restore
from canopy_extract import SearchAgent, RUN, MAX_OPTIONS, OPT_INT, OFFSETS

FEATURES = WORK/'features'


def model():
    return SearchAgent(RUN/'model.pt', ROOT/'bots/gale/deck.csv', temp=0.).policy


def capture(policy):
    buf = {}
    for layer, name in [(policy.blocks[-1].ln2, 'tokens'), (policy.q_mlp, 'q'),
                        (policy.score_mlp, 'score')]:
        def hook(_module, inputs, key=name):
            buf[key] = inputs[0]
        layer.register_forward_pre_hook(hook)
    return buf


@torch.inference_mode()
def features(policy, buf, rows):
    b = len(rows)
    c = policy._core(rows)
    mask = rows[:, slice(*OFFSETS['opt_mask'])].bool()
    state, action = mask.nonzero(as_tuple=True)
    opts = rows[:, slice(*OFFSETS['opt_int'])].view(b, MAX_OPTIONS, OPT_INT)
    ptr = opts[state, action, 1:3].long()
    # Token zero has two meanings. It holds the readout for a state and
    # is replaced by an all-zero vector for an absent option pointer.
    tok = buf['tokens']
    d = policy.d
    length = tok.shape[1]
    assert ptr.max() < length
    keys = torch.cat([torch.arange(b)*length, (state[:, None]*length+ptr).flatten()])
    ids, index = torch.unique(keys, return_inverse=True)
    q = buf['q'][mask]
    g = c['g']
    value = policy.value_mlp(torch.cat([c['r'], g], -1)).squeeze(1)
    return dict(x=tok.flatten(0, 1)[ids].half(), read=index[:b].int(),
                ptr=index[b:].view(-1, 2).masked_fill(ptr == 0, -1).int(),
                q=torch.cat([q[:, :16], q[:, 16+2*d:]], 1).half(),
                extra=buf['score'][:, 0, 2*d:-d].half(), n=mask.sum(1).int(),
                logits=c['logits'][mask], base_value=value)


@torch.inference_mode()
def process(policy, buf, source, dest):
    x, y, context, target = restore(source)
    rows = torch.from_numpy(x)
    mask = rows[:, slice(*OFFSETS['opt_mask'])].bool()
    y = ((mask.cumsum(1)-1)[torch.arange(len(rows)), y]).numpy()
    chunks = []
    offset = 0
    for batch in rows.split(48):
        f = features(policy, buf, batch)
        f['read'] += offset
        f['ptr'][f['ptr'] >= 0] += offset
        offset += len(f['x'])
        chunks.append(f)
    arrays = {k: torch.cat([f[k] for f in chunks]).numpy() for k in chunks[0]}
    temp = dest.with_suffix('.part')
    with temp.open('wb') as stream:
        np.savez(stream, y=y, context=context, target=target, **arrays)
    temp.replace(dest)
    return len(y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--watch', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    policy = model()
    buf = capture(policy)
    FEATURES.mkdir(parents=True, exist_ok=True)
    start = last = time.monotonic()
    total = count = 0
    while True:
        for path in sorted(CACHE.glob('*.npz')):
            dest = FEATURES/path.name
            if dest.exists():
                continue
            total += process(policy, buf, path, dest)
            count += 1
            last = time.monotonic()
            if count == 1 or count % 20 == 0:
                print(f'{count} seats, {total} decisions, {last-start:.1f}s', flush=True)
        if time.monotonic()-last >= args.watch:
            break
        time.sleep(3)


if __name__ == '__main__':
    main()
