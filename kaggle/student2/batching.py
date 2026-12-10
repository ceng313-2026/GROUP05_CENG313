"""Torch batching for the v2 student agent.

``collate(feats)`` turns a list of ``featurize`` outputs into the padded batch
dict the network consumes; ``FlatData`` does the same for saved shards.

Batch dict (STOP is always the **last** column):

* ``g``       float32[B, G_DIM]
* ``ctx``     int64[B, 8]
* ``pk_i``    int64[B, Pmax, 4], ``pk_f`` float32[B, Pmax, PK_F],
  ``pk_mask`` bool[B, Pmax]
* ``cd_i``    int64[B, Cmax, 3], ``cd_mask`` bool[B, Cmax]
* ``op_i``    int64[B, Nmax, 6], ``op_f`` float32[B, Nmax, OP_F]
* ``mask``    bool[B, Nmax + 1]
* ``target``  float32[B, Nmax + 1]   (FlatData only)
* ``won``     float32[B]             (FlatData only, 0/1 win label)

Options keep their order at columns ``0 .. n-1``; STOP moves to the batch's
last column.  Pointers are remapped so they still address the right padded
token (``pk`` rows first, then ``cd`` rows).
"""

from __future__ import annotations

import numpy as np
import torch

try:  # package import
    from . import featurizer as F
except ImportError:  # pragma: no cover - flat import with the dir on sys.path
    import featurizer as F

__all__ = ["FlatData", "collate"]

_INT_KEYS = ("pk_i", "cd_i", "op_i")
_FLOAT_KEYS = ("g", "pk_f", "op_f", "op_target", "stop_target")
_BOOL_KEYS = ("op_mask", "stop_ok")


def _as_device(device):
    return device if isinstance(device, torch.device) else torch.device(device)


def _make_source(packed, device, compact=False):
    """Precompute flat tensors + per-sample counts/offsets.

    ``compact`` keeps the integer features as int16 and the float features as
    float16 (the shard dtypes); ``_pad`` widens each batch.  FlatData uses it
    so a whole run's samples fit in GPU memory.
    """
    device = _as_device(device)
    int_dtype = torch.int16 if compact else torch.long
    float_dtype = torch.float16 if compact else torch.float32
    source = {}
    for key, start_key in (("n_pk", "pk_start"), ("n_cd", "cd_start"), ("n_op", "op_start")):
        counts = torch.as_tensor(np.asarray(packed[key]), dtype=torch.long, device=device)
        source[key] = counts
        source[start_key] = torch.cumsum(counts, dim=0) - counts
    for key in _INT_KEYS:
        source[key] = torch.as_tensor(
            np.asarray(packed[key], np.int64).reshape(-1, packed[key].shape[-1]),
            dtype=int_dtype,
            device=device,
        )
    for key in _FLOAT_KEYS:
        if key in packed:
            dtype = float_dtype if key in ("g", "pk_f", "op_f") else torch.float32
            source[key] = torch.as_tensor(np.asarray(packed[key], np.float32), dtype=dtype, device=device)
    for key in _BOOL_KEYS:
        if key in packed:
            source[key] = torch.as_tensor(np.asarray(packed[key], bool), dtype=torch.bool, device=device)
    if "ctx" in packed:
        source["ctx"] = torch.as_tensor(np.asarray(packed["ctx"], np.int64), dtype=int_dtype, device=device)
    return source


def _pad_sequence(flat, starts, counts, max_len):
    """Gather ``max_len`` rows per sample, zero-filling the tail."""
    batch = int(counts.numel())
    if max_len == 0:
        return flat.new_zeros((batch, 0) + tuple(flat.shape[1:]))
    device = flat.device
    positions = torch.arange(max_len, device=device).view(1, max_len)
    valid = positions < counts.view(batch, 1)
    gather = starts.view(batch, 1) + positions
    gather = torch.where(valid, gather, torch.zeros_like(gather))
    out = flat[gather]
    if flat.dtype == torch.bool:
        return out & valid
    if out.dim() > valid.dim():
        valid = valid.view(valid.shape + (1,) * (out.dim() - valid.dim()))
    return out * valid.to(out.dtype)


def _remap_pointers(ptr, n_pk, pk_max):
    token = ptr - 1
    shift = (pk_max - n_pk).view(-1, 1)
    shifted = token + torch.where(token >= n_pk.view(-1, 1), shift, torch.zeros_like(token))
    return torch.where(token < 0, torch.zeros_like(token), shifted + 1)


def _pad(source, index, include_target):
    """Build the padded batch for the sample ``index`` (1-D long tensor)."""
    device = source["n_pk"].device
    batch = int(index.numel())
    n_pk = source["n_pk"][index]
    n_cd = source["n_cd"][index]
    n_op = source["n_op"][index]
    pk_max = int(n_pk.max().item()) if batch else 0
    cd_max = int(n_cd.max().item()) if batch else 0
    op_max = int(n_op.max().item()) if batch else 0

    pk_i = _pad_sequence(source["pk_i"], source["pk_start"][index], n_pk, pk_max).long()
    pk_f = _pad_sequence(source["pk_f"], source["pk_start"][index], n_pk, pk_max).float()
    pk_mask = (
        torch.arange(pk_max, device=device).view(1, pk_max) < n_pk.view(batch, 1)
        if pk_max
        else torch.zeros((batch, 0), dtype=torch.bool, device=device)
    )
    cd_i = _pad_sequence(source["cd_i"], source["cd_start"][index], n_cd, cd_max).long()
    cd_mask = (
        torch.arange(cd_max, device=device).view(1, cd_max) < n_cd.view(batch, 1)
        if cd_max
        else torch.zeros((batch, 0), dtype=torch.bool, device=device)
    )

    op_i = _pad_sequence(source["op_i"], source["op_start"][index], n_op, op_max).long()
    op_f = _pad_sequence(source["op_f"], source["op_start"][index], n_op, op_max).float()
    if op_max:
        op_i[:, :, 3] = _remap_pointers(op_i[:, :, 3], n_pk, pk_max)
        op_i[:, :, 4] = _remap_pointers(op_i[:, :, 4], n_pk, pk_max)

    mask = torch.zeros((batch, op_max + 1), dtype=torch.bool, device=device)
    if op_max:
        mask[:, :op_max] = _pad_sequence(
            source["op_mask"], source["op_start"][index], n_op, op_max
        )
    mask[:, op_max] = source["stop_ok"][index]

    out = {
        "g": source["g"][index].float(),
        "ctx": source["ctx"][index].long(),
        "pk_i": pk_i,
        "pk_f": pk_f,
        "pk_mask": pk_mask,
        "cd_i": cd_i,
        "cd_mask": cd_mask,
        "op_i": op_i,
        "op_f": op_f,
        "mask": mask,
    }

    if include_target and "op_target" in source:
        target = torch.zeros((batch, op_max + 1), dtype=torch.float32, device=device)
        if op_max:
            target[:, :op_max] = _pad_sequence(
                source["op_target"], source["op_start"][index], n_op, op_max
            )
        target[:, op_max] = source["stop_target"][index]
        out["target"] = target
    if include_target and "won" in source:
        out["won"] = source["won"][index]
    return out


def _check_feat(feat):
    keys = ("g", "ctx", "pk_i", "pk_f", "cd_i", "op_i", "op_f", "mask")
    for key in keys:
        if key not in feat:
            raise KeyError(f"featurize output is missing {key!r}")


def _stack_feats(feats):
    """Concatenate raw (float32) featurize outputs into a packed dict."""
    feats = list(feats)
    if not feats:
        return {
            "n_pk": np.zeros(0, np.int64),
            "n_cd": np.zeros(0, np.int64),
            "n_op": np.zeros(0, np.int64),
            "g": np.zeros((0, F.G_DIM), np.float32),
            "ctx": np.zeros((0, F.CTX_DIM), np.int64),
            "pk_i": np.zeros((0, 4), np.int64),
            "pk_f": np.zeros((0, F.PK_F), np.float32),
            "cd_i": np.zeros((0, 3), np.int64),
            "op_i": np.zeros((0, 6), np.int64),
            "op_f": np.zeros((0, F.OP_F), np.float32),
            "op_mask": np.zeros(0, bool),
            "stop_ok": np.zeros(0, bool),
        }
    for feat in feats:
        _check_feat(feat)
    return {
        "n_pk": np.array([len(f["pk_i"]) for f in feats], np.int64),
        "n_cd": np.array([len(f["cd_i"]) for f in feats], np.int64),
        "n_op": np.array([len(f["op_i"]) for f in feats], np.int64),
        "g": np.stack([np.asarray(f["g"], np.float32) for f in feats]),
        "ctx": np.stack([np.asarray(f["ctx"], np.int64) for f in feats]),
        "pk_i": np.concatenate([np.asarray(f["pk_i"], np.int64).reshape(-1, 4) for f in feats]),
        "pk_f": np.concatenate([np.asarray(f["pk_f"], np.float32).reshape(-1, F.PK_F) for f in feats]),
        "cd_i": np.concatenate([np.asarray(f["cd_i"], np.int64).reshape(-1, 3) for f in feats]),
        "op_i": np.concatenate([np.asarray(f["op_i"], np.int64).reshape(-1, 6) for f in feats]),
        "op_f": np.concatenate([np.asarray(f["op_f"], np.float32).reshape(-1, F.OP_F) for f in feats]),
        "op_mask": np.concatenate([np.asarray(f["mask"], bool)[:-1] for f in feats]),
        "stop_ok": np.array([bool(f["mask"][-1]) for f in feats], bool),
    }


def collate(feats, device="cpu"):
    """Pad a list of ``featurize`` outputs into one batch dict."""
    feats = list(feats)
    device = _as_device(device)
    source = _make_source(_stack_feats(feats), device)
    index = torch.arange(len(feats), dtype=torch.long, device=device)
    return _pad(source, index, include_target=False)


class FlatData:
    """All samples of one or more shards, kept on ``device`` for training."""

    def __init__(self, shard_paths, device="cpu"):
        self.device = _as_device(device)
        paths = list(shard_paths)
        if not paths:
            packed = F.pack([], None)
        else:
            parts = []
            for path in paths:
                with np.load(path, allow_pickle=False) as data:
                    parts.append({key: np.array(data[key]) for key in data.files})
            packed = F.concat(parts)
        samples = int(np.asarray(packed["n_pk"]).shape[0])
        packed.setdefault("won", np.zeros(samples, np.int8))
        packed.setdefault("game", np.zeros(samples, np.int32))
        if "won" in packed:
            packed["won"] = np.asarray(packed["won"], np.float32)
        self._source = _make_source(packed, self.device, compact=True)
        self._source["won"] = torch.as_tensor(
            np.asarray(packed["won"], np.float32), dtype=torch.float32, device=self.device
        )
        self._won = np.asarray(packed["won"], np.float32)
        self._game = np.asarray(packed.get("game", np.zeros(samples, np.int32)))

    def __len__(self):
        return int(self._won.shape[0])

    @property
    def won(self):
        return self._won

    @property
    def game(self):
        return self._game

    def batch(self, idx):
        """Padded batch for the given sample indices (int / list / tensor)."""
        index = torch.as_tensor(idx, dtype=torch.long, device=self.device).reshape(-1)
        return _pad(self._source, index, include_target=True)
