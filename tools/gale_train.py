"""Fine-tune Gale's last transformer feed-forward layer, policy and blind value head."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from gale_extract import ROOT, DATA, WORK
from gale_features import FEATURES, model

sys.path.insert(0, str(ROOT/'bots/gale_v3'))
from weights import trainable

TEMP = 5.


def partition():
    result = {}
    for path in sorted(DATA.glob('*.json')):
        episodes = sorted(json.loads(path.read_text()), key=lambda x: x['endTime'], reverse=True)
        # Keep an entire episode on one side of each split, including both mirror seats.
        for i, e in enumerate(episodes):
            pct = i / len(episodes)
            result[e['id']] = 'test' if pct < .05 else 'val' if pct < .10 else 'train'
    return result


def read(paths):
    data = defaultdict(list)
    offset = 0
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            for key in z.files:
                v = z[key]
                if key in ('ptr', 'read'):
                    v[v >= 0] += offset
                data[key].append(v)
            offset += len(data['x'][-1])
    t = {}
    for key in list(data):
        t[key] = torch.from_numpy(np.concatenate(data.pop(key)))
    t['start'] = t['n'].cumsum(0)-t['n']
    return t


def batch(t, idx):
    n = t['n'][idx]
    k = torch.arange(int(n.max()))
    mask = k[None, :] < n[:, None]
    state, choice = mask.nonzero(as_tuple=True)
    act = t['start'][idx][state]+choice
    ptr = t['ptr'][act]
    refs = torch.cat([t['read'][idx], ptr.flatten()])
    ids, back = refs.unique(return_inverse=True)
    x = t['x'][ids].float()
    return dict(x=x, back=back, state=state, mask=mask, ptr=ptr, q=t['q'][act].float(),
                extra=t['extra'][idx].float(), y=t['y'][idx], context=t['context'][idx],
                base=t['logits'][act], target=t['target'][idx], value=t['base_value'][idx])


def forward(policy, b):
    # Feed-forward, normalization and option scoring all operate token-wise.
    # Avoid computing them on padding, irrelevant cards or duplicate pointers.
    block = policy.blocks[-1]
    x, state = b['x'], b['state']
    h = policy.ln_f(x + block.ffn(block.ln2(x)))
    size = len(b['y'])
    r = h[b['back'][:size]]
    p = h[b['back'][size:]].view(-1, 2, policy.d)
    p = p.masked_fill((b['ptr'] == -1).unsqueeze(-1), 0).flatten(1)
    fixed = b['q']
    q = policy.q_mlp(torch.cat([fixed[:, :16], p, fixed[:, 16:]], -1))
    rr = r[state]
    score = policy.score_mlp(torch.cat([q, rr, b['extra'][state], q*rr], -1))
    logits = torch.full(b['mask'].shape, -1e9).masked_scatter(b['mask'], score.flatten())
    v = policy.value_mlp(torch.cat([r.detach(), b['extra'][:, :128]], -1)).squeeze(1)
    return logits, v


@torch.no_grad()
def evaluate(policy, t, base=False):
    stats = []
    for idx in torch.arange(len(t['y'])).split(384):
        b = batch(t, idx)
        if base:
            logits = torch.full(b['mask'].shape, -1e9).masked_scatter(b['mask'], b['base'])
            pr = ((b['value']+1)*.5).clamp(0, 1)
        else:
            logits, v = forward(policy, b)
            pr = v.sigmoid()
        ce = F.cross_entropy(logits/TEMP, b['y'], reduction='none')
        stats.append(torch.stack([ce, logits.argmax(1)==b['y'], b['context']==0,
                                  (pr-b['target']).square(), pr, b['target']], 1))
    ce, hit, main, brier, pr, target = torch.cat(stats).T
    return dict(ce=round(ce.mean().item(), 5), top1=round(hit.mean().item(), 5),
                main=round(hit[main.bool()].mean().item(), 5),
                brier=round(brier.mean().item(), 5), pred=round(pr.mean().item(), 4),
                observed=round(target.mean().item(), 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=WORK/'fit')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=407)
    parser.add_argument('--lr', type=float, default=.0001)
    parser.add_argument('--test', type=Path)
    parser.add_argument('--combine', type=Path, metavar='DEST',
                        help='use the third policy and first value head for the release')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.combine:
        with np.load(args.out/'epoch1.npz', allow_pickle=False) as early, \
                np.load(args.out/'epoch3.npz', allow_pickle=False) as late:
            np.savez(args.combine, **{k: (early if k.startswith('value_mlp.') else late)[k]
                                      for k in late.files})
        return
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    start = time.monotonic()
    policy = model()
    files = sorted(FEATURES.glob('*.npz'))
    split = partition()
    groups = defaultdict(list)
    for path in files:
        with np.load(path, allow_pickle=False) as z:
            if len(z['y']) > 600:
                print('Excluded unusually long match', path.name, len(z['y']))
                continue
        groups[split[int(path.stem.split('_')[1])]].append(path)
    if args.smoke:
        groups = dict(train=files[5:45], val=files[:5])
    if args.test:
        from weights import install
        test = read(groups['test'])
        print('test', len(groups['test']), len(test['y']), 'baseline', evaluate(policy, test, True))
        install(policy, args.test)
        print('test', args.test, evaluate(policy, test))
        return
    assert groups['train'] and groups['val']
    val = read(groups['val'])
    train = read(groups['train'])
    size = len(train['y'])
    print('train', len(groups['train']), size, 'val', len(groups['val']), len(val['y']))
    print('baseline', evaluate(policy, val, True))
    params = trainable(policy)
    policy.requires_grad_(False)
    for p in params.values():
        p.requires_grad_(True)
    optimizer = torch.optim.AdamW([
        dict(params=[v for k, v in params.items() if not k.startswith('value_mlp.')], lr=args.lr),
        dict(params=policy.value_mlp.parameters(), lr=.00055)], weight_decay=.01)
    args.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        for i, idx in enumerate(torch.randperm(size).split(256)):
            b = batch(train, idx)
            logits, value = forward(policy, b)
            # Soften the overconfident PPO scores, retain a small prior on rare decisions.
            old = torch.full_like(logits, -1e9).masked_scatter(b['mask'], b['base'])
            ce = F.cross_entropy(logits/TEMP, b['y'])
            prior = F.kl_div((logits/TEMP).log_softmax(1), (old/TEMP).softmax(1), reduction='batchmean')
            loss = ce + .08*prior + F.binary_cross_entropy_with_logits(value, b['target'])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 2., error_if_nonfinite=True)
            optimizer.step()
            if i % 100 == 0:
                print(epoch+1, i, round(ce.item(), 4), round(time.monotonic()-start, 1))
        print(epoch+1, evaluate(policy, val), round(time.monotonic()-start, 1))
        np.savez(args.out/f'epoch{epoch+1}.npz', **{k: v.detach().numpy() for k,v in params.items()})
        for group in optimizer.param_groups:
            group['lr'] *= .7


if __name__ == '__main__':
    main()
