"""Train the student v2 policy/value network on DAgger shards.

Shards are NPZ files written by ``datagen.generate`` (the ``featurizer.pack``
layout plus ``won``, ``game``, ``beta``).  ``batching.FlatData`` loads them
onto the device once; every batch is a random-access gather there.  Training
uses AMP (float16 autocast + GradScaler) on CUDA, AdamW with a 3% linear
warmup followed by a cosine decay to zero per step, gradient clipping at 1.0,
soft cross-entropy plus 0.25 * value BCE, and an EMA (0.999) of the weights.
The EMA is evaluated every epoch and the best-validation-top1 EMA is exported
as ``student.pt`` / ``student.npz`` (plus ``metrics.json``).

The 5% validation split is a fixed hash bucket of the game id, so a game never
moves between train and validation as rounds add shards.  If the GPU cannot
hold the flat dataset, it stays on the CPU and batches are moved per step.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import struct
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:  # package import
    from .batching import FlatData
    from .policy_net import StudentNet, export_numpy
except ImportError:  # pragma: no cover - flat import with the dir on sys.path
    from batching import FlatData
    from policy_net import StudentNet, export_numpy

__all__ = ["train", "validation_mask"]

_VAL_BUCKETS = 20  # one bucket in 20 games = 5%
_VAL_SALT = b"student2-val-v1"


def _game_bucket(game_id) -> int:
    digest = hashlib.blake2b(
        _VAL_SALT + struct.pack("<q", int(game_id)), digest_size=8
    ).digest()
    return int.from_bytes(digest, "little") % _VAL_BUCKETS


def validation_mask(game: np.ndarray) -> np.ndarray:
    """Boolean per-sample validation mask, fixed by a hash of the game id."""
    game = np.asarray(game).reshape(-1)
    unique = np.unique(game)
    if unique.size == 0:
        return np.zeros(game.shape[0], bool)
    chosen = {int(g) for g in unique if _game_bucket(g) == 0}
    if not chosen and unique.size > 1:
        # Tiny smoke datasets can miss the bucket; keep a deterministic game.
        chosen = {int(min(unique, key=_game_bucket))}
    return np.isin(game, list(chosen)) if chosen else np.zeros(game.shape[0], bool)


def _move(batch: dict, device) -> dict:
    import torch

    if device.type != "cuda":
        return batch
    out = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(device, non_blocking=True)
        else:
            out[key] = value
    return out


def _losses(model, batch, value_weight: float, device):
    import torch

    logits, value_logit = model(batch)
    logits = logits.float()
    value_logit = value_logit.float().reshape(-1)
    target = batch["target"].float()
    won = batch["won"].float().reshape(-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    ce = -(target * log_probs).sum(dim=-1).mean()
    value_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        value_logit, won
    )
    return logits, target, value_logit, ce, value_loss


def _evaluate(model, data, indices, batch_size, value_weight, device) -> dict:
    import torch

    model.eval()
    total_loss = total_ce = total_kl = total_value = 0.0
    top1 = top3 = 0
    count = 0
    scores = []
    labels = []
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            batch = _move(data.batch(chunk), device)
            logits, target, value_logit, ce, value_loss = _losses(
                model, batch, value_weight, device
            )
            loss = ce + value_weight * value_loss
            entropy = -(
                target * torch.log(target.clamp_min(1e-12))
            ).sum(dim=-1).mean()
            gold = target.argmax(dim=-1)
            pred = logits.argmax(dim=-1)
            top1 += int((pred == gold).sum().item())
            if logits.size(-1) >= 3:
                top = logits.topk(3, dim=-1).indices
                top3 += int((top == gold.unsqueeze(1)).any(dim=1).sum().item())
            else:
                top3 += int((pred == gold).sum().item())
            scores.append(torch.sigmoid(value_logit).cpu().numpy())
            labels.append(batch["won"].float().cpu().numpy().reshape(-1))
            n = len(chunk)
            total_loss += float(loss.item()) * n
            total_ce += float(ce.item()) * n
            total_kl += float((ce - entropy).item()) * n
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
        "kl": total_kl / count,
        "value_loss": total_value / count,
        "top1": top1 / count,
        "top3": top3 / count,
        "auc": auc,
        "n": count,
    }


def _build_model(init_state, d, layers, device):
    import torch

    ctor = {"d": int(d), "layers": int(layers)}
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


def _lr_at(step: int, total_steps: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = (step - warmup) / float(max(1, total_steps - warmup))
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def train(
    shards,
    out_dir,
    *,
    epochs: int = 8,
    batch: int = 1024,
    lr: float = 6e-4,
    device=None,
    value_weight: float = 0.25,
    init_state=None,
    seed: int = 0,
    d: int = 192,
    layers: int = 3,
    ema_decay: float = 0.999,
    grad_clip: float = 1.0,
) -> dict:
    """Train on ``shards`` and write student.pt / student.npz / metrics.json."""
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    torch.manual_seed(seed)

    paths = [os.fspath(path) for path in shards]
    if not paths:
        raise ValueError("no shards given")

    try:
        data = FlatData(paths, device)
    except (RuntimeError, MemoryError) as exc:  # pragma: no cover - GPU memory
        if device.type != "cuda":
            raise
        print(f"train: flat data on GPU failed ({exc}); keeping it on CPU",
              flush=True)
        torch.cuda.empty_cache()
        data = FlatData(paths, torch.device("cpu"))

    total = len(data)
    if total == 0:
        raise ValueError("shards contain no samples")
    game = np.asarray(data.game).reshape(-1)
    n_games = int(np.unique(game).size)

    is_val = validation_mask(game)
    train_idx = np.flatnonzero(~is_val)
    val_idx = np.flatnonzero(is_val)
    if len(val_idx) == 0:
        val_idx = train_idx
    if len(train_idx) == 0:
        train_idx = val_idx
    n_train = int(len(train_idx))

    model, ctor = _build_model(init_state, d, layers, device)
    ema = copy.deepcopy(model)
    ema.eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.01
    )
    use_amp = device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except AttributeError:  # pragma: no cover - older torch
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    steps_per_epoch = max(1, math.ceil(n_train / batch))
    total_steps = max(1, int(epochs) * steps_per_epoch)
    warmup = max(1, int(0.03 * total_steps))
    gen = torch.Generator(device=device.type)
    gen.manual_seed(int(seed))

    os.makedirs(out_dir, exist_ok=True)
    history = []
    best_state = None
    best_top1 = -1.0
    best_epoch = -1
    step = 0
    print(
        f"train: {total} samples / {n_games} games "
        f"({n_train} train, {len(val_idx)} val), device={device}, "
        f"amp={use_amp}, ctor={ctor}",
        flush=True,
    )

    for epoch in range(int(epochs)):
        model.train()
        running = 0.0
        seen = 0
        permutation = torch.randperm(n_train, device=device, generator=gen)
        for start in range(0, n_train, batch):
            chunk = permutation[start : start + batch].cpu().numpy()
            batch_dict = _move(data.batch(train_idx[chunk]), device)
            lr_now = _lr_at(step, total_steps, warmup, lr)
            for group in optimizer.param_groups:
                group["lr"] = lr_now
            with torch.autocast(
                device_type="cuda" if use_amp else "cpu",
                dtype=torch.float16,
                enabled=use_amp,
            ):
                _logits, _target, _value, ce, value_loss = _losses(
                    model, batch_dict, value_weight, device
                )
                loss = ce + value_weight * value_loss
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                for ema_parameter, parameter in zip(
                    ema.parameters(), model.parameters()
                ):
                    ema_parameter.mul_(ema_decay).add_(
                        parameter.detach(), alpha=1.0 - ema_decay
                    )
                for ema_buffer, buffer in zip(ema.buffers(), model.buffers()):
                    ema_buffer.copy_(buffer)
            running += float(loss.item()) * len(chunk)
            seen += len(chunk)
            step += 1

        train_loss = running / max(seen, 1)
        val = _evaluate(ema, data, val_idx, batch, value_weight, device)
        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val["loss"],
            "val_ce": val["ce"],
            "val_kl": val["kl"],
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
            f"val={val['loss']:.4f}  ce={val['ce']:.4f}  kl={val['kl']:.4f}  "
            f"top1={val['top1']:.1%}  top3={val['top3']:.1%}  auc={auc_text}",
            flush=True,
        )
        if val["top1"] > best_top1:
            best_top1 = float(val["top1"])
            best_epoch = epoch + 1
            best_state = copy.deepcopy(
                {
                    key: value.detach().cpu()
                    for key, value in ema.state_dict().items()
                }
            )

    if best_state is None:
        best_state = {
            key: value.detach().cpu() for key, value in ema.state_dict().items()
        }
    ema.load_state_dict(best_state)
    ema.cpu()
    ema.eval()

    state_path = os.path.join(out_dir, "student.pt")
    npz_path = os.path.join(out_dir, "student.npz")
    torch.save({"state_dict": ema.state_dict(), "ctor": ctor}, state_path)
    export_numpy(ema, npz_path)

    best_record = history[best_epoch - 1] if 0 < best_epoch <= len(history) else {}
    metrics = {
        "samples": total,
        "games": n_games,
        "train_samples": n_train,
        "val_samples": int(len(val_idx)),
        "epochs": int(epochs),
        "d": int(ctor.get("d", d)),
        "layers": int(ctor.get("layers", layers)),
        "ctor": ctor,
        "best_epoch": best_epoch,
        "best_val_loss": best_record.get("val_loss"),
        "val_top1": best_record.get("val_top1"),
        "val_top3": best_record.get("val_top3"),
        "val_kl": best_record.get("val_kl"),
        "val_auc": best_record.get("val_auc"),
        "history": history,
        "student_pt": state_path,
        "student_npz": npz_path,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    top1_text = (
        "n/a" if metrics["val_top1"] is None else f"{metrics['val_top1']:.1%}"
    )
    kl_text = "n/a" if metrics["val_kl"] is None else f"{metrics['val_kl']:.4f}"
    print(
        f"train: best epoch {best_epoch} top1={top1_text} kl={kl_text} -> "
        f"{state_path}, {npz_path}",
        flush=True,
    )
    return metrics
