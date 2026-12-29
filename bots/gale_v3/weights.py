"""Trainable portion of the pinned policy. Keep card and attack embeddings frozen."""
import numpy as np
import torch


def trainable(policy):
    last = f'blocks.{len(policy.blocks) - 1}.'
    prefixes = (last+'ln2.', last+'ffn.', 'ln_f.', 'q_mlp.', 'score_mlp.', 'value_mlp.')
    return {k: v for k, v in policy.named_parameters() if k.startswith(prefixes)}


@torch.no_grad()
def install(policy, path, strength=1.):
    params = trainable(policy)
    if not 0 <= strength <= 1:
        raise ValueError('invalid policy strength')
    with np.load(path, allow_pickle=False) as data:
        if set(params) != set(data.files):
            raise ValueError('incompatible checkpoint')
        for name, param in params.items():
            weight = torch.from_numpy(data[name])
            if weight.shape != param.shape or not weight.isfinite().all():
                raise ValueError(name)
            param.lerp_(weight, 1. if name.startswith('value_mlp.') else strength)
