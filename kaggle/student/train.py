"""Train the student policy/value network on DAgger shards.

Each shard is a NPZ written by ``datagen.generate``: featurizer arrays plus
``target`` (teacher probabilities over the 65 slots), ``won`` and ``game``.
Shards are concatenated, split by ``game`` (10% validation), and trained with
a soft cross-entropy on the teacher distribution plus a value BCE.  The
best-validation state is exported both as ``student.pt`` (torch) and
``student.npz`` (NumPy-only inference).
"""

from __future__ import annotations

import copy
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:  # package import
    from . import featurizer as F
    from .policy_net import StudentNet, export_numpy, to_torch
except ImportError:  # pragma: no cover - flat import with the dir on sys.path
    import featurizer as F
    from policy_net import StudentNet, export_numpy, to_torch

__all__ = ["train", "load_shards"]

_FEATURE_KEYS = (
    "g",
    "bags",
    "opt",
    "opt_card",
    "opt_target",
    "opt_attack",
    "mask",
    "n",
)


def load_shards(shards) -> dict:
    """Load and concatenate NPZ shards into one dict of NumPy arrays."""
    paths = [os.fspath(path) for path in shards]
    if not paths:
        raise ValueError("no shards given")
    keys = list(_FEATURE_KEYS) + ["target", "won", "game"]
    # Two passes (shapes first, then fill preallocated arrays) so peak memory
    # stays ~1x the dataset instead of ~2x with np.concatenate.
    shapes, dtypes, sizes = {}, {}, []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            missing = [key for key in keys if key not in data.files]
            if missing:
                raise ValueError(f"{path}: missing array {missing[0]!r}")
            first = data[keys[0]]
            sizes.append(int(first.shape[0]))
            for key in keys:
                arr = data[key] if key != keys[0] else first
                shapes[key] = arr.shape[1:]
                dtypes[key] = np.result_type(dtypes.get(key, arr.dtype), arr.dtype)
    total = sum(sizes)
    merged = {key: np.empty((total,) + shapes[key], dtypes[key]) for key in keys}
    offset = 0
    for path, size in zip(paths, sizes):
        with np.load(path, allow_pickle=False) as data:
            for key in keys:
                merged[key][offset:offset + size] = data[key]
        offset += size
    merged["target"] = merged["target"].astype(np.float32, copy=False)
    merged["won"] = merged["won"].astype(np.float32, copy=False)
    merged["game"] = merged["game"].astype(np.int64, copy=False)
    return merged


def _batch_loss(model, batch_np, value_weight, device):
    import torch

    batch = to_torch(batch_np, device=device)
    logits, value_logit = model(batch)
    target = torch.as_tensor(
        batch_np["target"], dtype=torch.float32, device=device
    )
    won = torch.as_tensor(
        np.asarray(batch_np["won"], np.float32), dtype=torch.float32, device=device
    )
    log_probs = torch.log_softmax(logits, dim=-1)
    soft_ce = -(target * log_probs).sum(dim=-1).mean()
    value_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        value_logit, won
    )
    return soft_ce + value_weight * value_loss, soft_ce, value_loss


def _evaluate(model, arrays, indices, batch_size, value_weight, device):
    import torch

    model.eval()
    total_loss = total_ce = total_value = 0.0
    top1 = top3 = 0
    count = 0
    scores = []
    labels = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            batch_np = {
                key: arrays[key][chunk]
                for key in _FEATURE_KEYS
            }
            batch_np["target"] = arrays["target"][chunk]
            batch_np["won"] = arrays["won"][chunk]
            batch = to_torch(batch_np, device=device)
            logits, value_logit = model(batch)
            target = torch.as_tensor(
                batch_np["target"], dtype=torch.float32, device=device
            )
            won = torch.as_tensor(
                np.asarray(batch_np["won"], np.float32),
                dtype=torch.float32,
                device=device,
            )
            log_probs = torch.log_softmax(logits, dim=-1)
            ce = -(target * log_probs).sum(dim=-1).mean()
            value_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                value_logit, won
            )
            loss = ce + value_weight * value_loss
            gold = target.argmax(dim=-1)
            pred = logits.argmax(dim=-1)
            top1 += int((pred == gold).sum().item())
            if logits.size(-1) >= 3:
                top = logits.topk(3, dim=-1).indices
                top3 += int((top == gold.unsqueeze(1)).any(dim=1).sum().item())
            else:
                top3 += int((pred == gold).sum().item())
            scores.append(torch.sigmoid(value_logit).cpu().numpy())
            labels.append(np.asarray(batch_np["won"], np.float32))
            n = len(chunk)
            total_loss += float(loss.item()) * n
            total_ce += float(ce.item()) * n
            total_value += float(value_loss.item()) * n
            count += n

    count = max(count, 1)
    auc = None
    if scores:
        all_scores = np.concatenate(scores)
        all_labels = np.concatenate(labels)
        try:
            from sklearn.metrics import roc_auc_score

            if len(np.unique(all_labels)) > 1:
                auc = float(roc_auc_score(all_labels, all_scores))
        except Exception:  # noqa: BLE001 - sklearn is optional
            auc = None
    return {
        "loss": total_loss / count,
        "ce": total_ce / count,
        "value_loss": total_value / count,
        "top1": top1 / count,
        "top3": top3 / count,
        "auc": auc,
    }


def _build_model(init_state, hidden, device):
    import torch

    ctor = {"hidden": int(hidden)}
    state = None
    if init_state:
        payload = torch.load(init_state, map_location="cpu")
        if isinstance(payload, dict) and "state_dict" in payload:
            state = payload["state_dict"]
            saved_ctor = payload.get("ctor")
            if isinstance(saved_ctor, dict):
                ctor = dict(saved_ctor)
        else:
            state = payload
    model = StudentNet(**ctor).to(device)
    if state is not None:
        model.load_state_dict(state)
    return model, ctor


def train(
    shards,
    out_dir,
    *,
    epochs: int = 8,
    batch: int = 1024,
    lr: float = 1e-3,
    device=None,
    value_weight: float = 0.5,
    init_state=None,
    seed: int = 0,
    hidden: int = 128,
) -> dict:
    """Train on ``shards`` and write student.pt / student.npz / metrics.json."""
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    arrays = load_shards(shards)
    total = int(arrays["target"].shape[0])
    if total == 0:
        raise ValueError("shards contain no samples")

    games = np.unique(arrays["game"])
    rng.shuffle(games)
    n_val_games = int(round(0.1 * len(games)))
    if len(games) > 1:
        n_val_games = max(1, min(n_val_games, len(games) - 1))
    else:
        n_val_games = 0
    val_games = set(int(g) for g in games[:n_val_games])
    if val_games:
        is_val = np.isin(arrays["game"], list(val_games))
    else:
        is_val = np.zeros(total, bool)
    train_idx = np.flatnonzero(~is_val)
    val_idx = np.flatnonzero(is_val)
    if len(val_idx) == 0:
        val_idx = train_idx
    if len(train_idx) == 0:
        train_idx = val_idx

    model, ctor = _build_model(init_state, hidden, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(epochs))
    )

    history = []
    best_state = None
    best_loss = float("inf")
    best_epoch = -1
    best_val_loss = float("nan")
    os.makedirs(out_dir, exist_ok=True)

    print(
        f"train: {total} samples / {len(games)} games "
        f"({len(train_idx)} train, {len(val_idx)} val), device={device}",
        flush=True,
    )

    for epoch in range(int(epochs)):
        model.train()
        order = rng.permutation(train_idx)
        running = 0.0
        seen = 0
        for start in range(0, len(order), batch):
            chunk = order[start : start + batch]
            batch_np = {key: arrays[key][chunk] for key in _FEATURE_KEYS}
            batch_np["target"] = arrays["target"][chunk]
            batch_np["won"] = arrays["won"][chunk]
            loss, _ce, _value = _batch_loss(
                model, batch_np, value_weight, device
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * len(chunk)
            seen += len(chunk)
        scheduler.step()
        train_loss = running / max(seen, 1)
        val = _evaluate(model, arrays, val_idx, batch, value_weight, device)
        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_ce": val["ce"],
            "val_value_loss": val["value_loss"],
            "val_top1": val["top1"],
            "val_top3": val["top3"],
            "val_auc": val["auc"],
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)
        auc_text = "n/a" if val["auc"] is None else f"{val['auc']:.3f}"
        print(
            f"  epoch {epoch + 1}/{epochs}  train={train_loss:.4f}  "
            f"val={val['loss']:.4f}  top1={val['top1']:.1%}  "
            f"top3={val['top3']:.1%}  auc={auc_text}",
            flush=True,
        )
        # Select by teacher agreement (what matters in play), not by loss: the
        # soft-target/value loss starts rising early while top-1 keeps improving.
        score = -float(val["top1"])
        if score < best_loss:
            best_loss = score
            best_val_loss = float(val["loss"])
            best_epoch = epoch + 1
            best_state = copy.deepcopy(
                {key: value.detach().cpu() for key, value in model.state_dict().items()}
            )

    if best_state is None:
        best_state = {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        }
    model.load_state_dict(best_state)
    model.cpu()

    state_path = os.path.join(out_dir, "student.pt")
    npz_path = os.path.join(out_dir, "student.npz")
    torch.save({"state_dict": model.state_dict(), "ctor": ctor}, state_path)
    export_numpy(model, npz_path)

    best_record = history[best_epoch - 1] if 0 < best_epoch <= len(history) else {}
    metrics = {
        "samples": total,
        "games": int(len(games)),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "epochs": int(epochs),
        "hidden": int(ctor.get("hidden", hidden)),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss if best_epoch > 0 else None,
        "val_top1": best_record.get("val_top1"),
        "val_top3": best_record.get("val_top3"),
        "val_auc": best_record.get("val_auc"),
        "history": history,
        "student_pt": state_path,
        "student_npz": npz_path,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    print(
        f"train: best epoch {best_epoch} val_loss={best_val_loss:.4f} -> "
        f"{state_path}, {npz_path}",
        flush=True,
    )
    return metrics
