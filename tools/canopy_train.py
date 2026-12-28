"""Fit the Canopy residual with variable-length legal action sets on CPU."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from canopy_extract import DATA, CACHE, ROOT, PILOTS
sys.path.insert(0, str(ROOT/'bots/canopy'))
from canopy_policy import Adjustment


def dataset():
    games = {e['id']: e for e in json.loads((DATA/'matches.json').read_text())}
    pathlist = sorted(CACHE.glob('*.npz'))
    latest_day = max(e['createTime'][:10] for e in games.values())
    segments, counts, targets, logits, contexts, split, weights = [], [], [], [], [], [], []
    for path in pathlist:
        k, seat = map(int, path.stem.split('_'))
        e = games[k]
        a = next(agent for agent in e['agents'] if agent['index'] == seat)
        assert a['submissionId'] in PILOTS
        # Withhold the most recent day plus the #3 opponent's entire history.
        held = (e['createTime'][:10] == latest_day or
                any(x['submissionId'] == 59798330 for x in e['agents']))
        with np.load(path) as d:
            n = d['n']
            segments.append(d['x'])
            counts.append(n)
            targets.append(d['y'])
            logits.append(d['logits'])
            contexts.append(d['ctx'])
        split.extend([held]*len(n))
        weight = (1.35 if a['submissionId']==59253705 else 1.) * (1. if a['reward']==1 else .85)
        weights.extend([weight]*len(n))
    x = torch.from_numpy(np.concatenate(segments))
    segments.clear()
    sizes = torch.from_numpy(np.concatenate(counts))
    offsets = sizes.cumsum(0) - sizes
    target = torch.from_numpy(np.concatenate(targets)).long()
    old = torch.from_numpy(np.concatenate(logits))
    assert torch.isfinite(x.amax()) and torch.isfinite(x.amin()) and torch.all(target<sizes)
    is_val = torch.tensor(split)
    print(f'{len(pathlist)} seats, {len(set(p.stem.split("_")[0] for p in pathlist))} matches, '
          f'{len(target)} decisions, {int(is_val.sum())} validation')
    return x, sizes, offsets, target, old, torch.tensor(weights), is_val, torch.from_numpy(np.concatenate(contexts))


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    x, sizes, offsets, target, old, weight, is_val, ctx = dataset()
    tr = torch.where(~is_val)[0]
    va = torch.where(is_val)[0]
    if not len(va) or not len(tr):
        raise RuntimeError('need both training and validation episodes')
    model = Adjustment()
    sample = x[offsets[tr[torch.randperm(len(tr))[:16000]]]].float()
    model.center.copy_(sample.mean(0))
    model.scale.copy_(sample.std(0).clamp_min(.05).reciprocal())
    opt = torch.optim.AdamW(model.parameters(), lr=.0018, weight_decay=.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.00012)

    def batch(ids):
        ns = sizes[ids]
        ar = torch.arange(int(ns.max()))
        take = ar[None,:] < ns[:,None]
        idx = (offsets[ids,None]+ar)[take]
        z = old[idx]*.23
        correction = model(x[idx].float()).squeeze(-1)
        pred = torch.full(take.shape, -1e8)
        pred[take] = z + correction
        baseline = torch.full_like(pred,-1e8)
        baseline[take] = z
        return pred, baseline, correction

    best = float('inf')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    for epoch in range(1,args.epochs+1):
        model.train()
        for ids in tr[torch.randperm(len(tr))].split(384):
            pred,_,diff = batch(ids)
            loss = (F.cross_entropy(pred,target[ids],reduction='none')*weight[ids]).mean()
            loss = loss + .002 * diff.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            losses, correct, base = [], [], []
            for ids in va.split(512):
                pred, prior, _ = batch(ids)
                losses.append(F.cross_entropy(pred,target[ids],reduction='none'))
                correct.append(pred.argmax(1)==target[ids])
                base.append(prior.argmax(1)==target[ids])
            ce = torch.cat(losses).mean().item()
            acc = torch.cat(correct).float()
            main = ctx[va]==0
            print(f'epoch {epoch} val CE {ce:.4f}, top1 {acc.mean():.3f} '
                  f'(base {torch.cat(base).float().mean():.3f}), MAIN {acc[main].mean():.3f}',flush=True)
            if ce < best:
                best = ce
                np.savez(args.out,**{k:v.numpy() for k,v in model.state_dict().items()})
    print(f'best CE {best:.4f}: {args.out}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--seed',type=int,default=313)
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--out',type=Path,default=ROOT/'bots/canopy/adapter.npz')
    train(p.parse_args())
