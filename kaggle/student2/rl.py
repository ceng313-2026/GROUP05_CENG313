"""Self-contained policy-gradient fine-tuning for the v2 student agent.

The student was distilled from a teacher and now matches it; this module pushes
it further with REINFORCE on game outcomes, regularised by a KL penalty towards
the frozen starting model.

Three stages:

* ``decide_record`` -- the play-time decision rule of ``decide.decide``, but it
  also records ``(feat, slot)`` for every sampled pick so the same forward pass
  can be turned into an on-policy training sample.
* ``generate_rl`` -- plays the current NumPy student against the kit's
  opponents and writes one flat shard (``featurizer.pack`` layout plus ``won``
  and ``game``) that ``batching.FlatData`` loads unchanged.
* ``rl_train`` -- one or more epochs of REINFORCE + KL + value BCE from a
  checkpoint, writing ``student.pt`` / ``student.npz`` / ``metrics.json``.

``main`` ties them into a resumable iteration loop (artefacts on disk decide
what runs).  Worker processes pin single-threaded BLAS before numpy is
imported, exactly like ``datagen``.
"""

from __future__ import annotations

import os

# BLAS oversubscription cost v1 a ~5x slowdown: pin single-threaded BLAS here,
# before numpy/torch are imported in this process and its spawned workers.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np

try:  # package import
    from . import featurizer as F
    from .datagen import (
        _arena,
        _bootstrap_paths,
        _game_id,
        _merge,
        _opponent,
        _pool_context,
        _reset,
        _write_atomic,
    )
    from .decide import (
        _is_first_answer,
        _legal_random,
        _legalize,
        _sample_index,
        forced_answer,
    )
    from .ppo_agents import load_deck
    from .run_pipeline import discover_kit, setup_paths
    from .tracker import Tracker
except ImportError:  # pragma: no cover - flat import with the dir on sys.path
    import featurizer as F
    from datagen import (
        _arena,
        _bootstrap_paths,
        _game_id,
        _merge,
        _opponent,
        _pool_context,
        _reset,
        _write_atomic,
    )
    from decide import (
        _is_first_answer,
        _legal_random,
        _legalize,
        _sample_index,
        forced_answer,
    )
    from ppo_agents import load_deck
    from run_pipeline import discover_kit, setup_paths
    from tracker import Tracker

__all__ = ["decide_record", "generate_rl", "rl_train", "main"]

MAX_ERROR_RATE = 0.05


# ---------------------------------------------------------------------------
# Recording decision rule
# ---------------------------------------------------------------------------


def decide_record(policy, obs: dict, tracker, temp: float = 1.0, rng=None):
    """Return ``(answer, steps)`` for ``obs`` using ``policy`` (a NumpyPolicy).

    Mirrors ``decide.decide`` (forced selects, IS_FIRST, STOP, ``maxCount == 1``)
    but records ``(feat, slot)`` at every non-forced pick step, where ``slot`` is
    a featurized option index or ``len(feat["mask"]) - 1`` for STOP.  Forced
    selects and selects with fewer than two options record nothing.  The caller
    has already called ``tracker.update(obs)``.
    """
    if not isinstance(obs, dict) or obs.get("select") is None:
        return [], []
    select = obs["select"]
    options = select.get("option") or []
    n = len(options)
    min_count = int(select.get("minCount", 0) or 0)
    max_count = int(select.get("maxCount", 0) or 0)

    forced = forced_answer(select)
    if forced is not None:
        return _legalize(_is_first_answer(select, forced), select, rng), []
    if n <= 0 or max_count <= 0:
        return _legalize(_is_first_answer(select, []), select, rng), []

    picked: list[int] = []
    steps: list[tuple[dict, int]] = []
    while True:
        stop_ok = bool(len(picked) >= min_count and (max_count > 1 or min_count == 0))
        feat = F.featurize(obs, picked, stop_ok, tracker)
        logits = np.asarray(policy.logits(feat), np.float32)
        mask = np.asarray(feat["mask"], bool)
        legal = np.flatnonzero(mask)
        if legal.size == 0:
            answer = _is_first_answer(select, _legal_random(select, rng))
            return _legalize(answer, select, rng), steps

        if temp is not None and temp > 0:
            scores = logits[legal].astype(np.float64) / float(temp)
            scores -= scores.max()
            probs = np.exp(scores)
            probs /= probs.sum()
            action = _sample_index(legal, probs, rng)
        else:
            action = int(legal[int(np.argmax(logits[legal]))])

        # Forced selects short-circuit above; a select with fewer than two
        # options offers no real choice, so only genuine picks are recorded.
        if n >= 2:
            steps.append((feat, int(action)))

        stop_index = int(mask.shape[0] - 1)
        if action == stop_index:
            return _legalize(_is_first_answer(select, picked), select, rng), steps
        if max_count == 1:
            return _legalize(_is_first_answer(select, [action]), select, rng), steps
        picked.append(action)
        if len(picked) >= max_count:
            return _legalize(_is_first_answer(select, picked), select, rng), steps


# ---------------------------------------------------------------------------
# On-policy data generation
# ---------------------------------------------------------------------------

_W = {}


def _worker_init(
    teacher_dir,
    my_deck,
    opp_paths,
    student_npz,
    temp,
    seed,
    max_steps,
):
    import torch

    torch.set_num_threads(1)
    _bootstrap_paths()
    _arena()  # load vendor/cg before the bundle's own copy wins the import
    from policy_np import NumpyPolicy

    # datagen's ``_opponent``/``_reset`` read datagen's own worker state; point
    # them at the kit's opponents and give them a private agent cache.
    _datagen = sys.modules[_opponent.__module__]

    _datagen._W.update(
        {
            "teacher_dir": os.fspath(teacher_dir),
            "opp_paths": {str(key): os.fspath(value) for key, value in opp_paths.items()},
            "opps": {},
        }
    )

    _W.clear()
    _W.update(
        {
            "my_deck": load_deck(my_deck),
            "policy": NumpyPolicy(student_npz),
            "temp": float(temp),
            "seed": int(seed),
            "max_steps": int(max_steps),
        }
    )


def _run_game(task):
    game_index, opp_name = task
    try:
        return _play_game(game_index, opp_name)
    except Exception:  # noqa: BLE001 - one bad game must not kill the shard
        return {
            "game": int(game_index),
            "ok": False,
            "error": traceback.format_exc(limit=4),
            "samples": 0,
            "won": None,
            "packed": None,
        }


def _play_game(game_index, opp_name):
    arena = _arena()
    opponent = _opponent(opp_name)
    my_deck = list(_W["my_deck"])
    opp_deck = list(opponent.deck)
    policy = _W["policy"]
    temp = _W["temp"]
    max_steps = _W["max_steps"]

    game_id = _game_id(_W["seed"], game_index)
    rng = random.Random(game_id)
    tracker = Tracker(my_deck)

    feats = []
    targets = []

    def our_agent(obs):
        if not isinstance(obs, dict) or obs.get("select") is None:
            tracker.reset()
            return list(my_deck)
        # Exactly once per observation of our seat, before featurize/decide.
        tracker.update(obs)
        answer, steps = decide_record(policy, obs, tracker, temp=temp, rng=rng)
        for feat, slot in steps:
            target = np.zeros(len(feat["mask"]), np.float32)
            target[int(slot)] = 1.0
            feats.append(feat)
            targets.append(target)
        return answer

    _reset(opponent)
    # Randomise which engine seat is ours and who picks the turn order.
    our_seat = 0 if rng.random() < 0.5 else 1
    reverse = rng.random() < 0.5
    if our_seat == 0:
        result = arena.play_game(our_agent, opponent, my_deck, opp_deck, reverse, max_steps)
    else:
        result = arena.play_game(opponent, our_agent, opp_deck, my_deck, reverse, max_steps)

    winner = result.get("winner")
    error = result.get("error")
    if winner is None or error is not None:
        return {
            "game": int(game_index),
            "ok": False,
            "error": str(error),
            "samples": 0,
            "won": None,
            "packed": None,
        }
    won = int(int(winner) == our_seat)

    packed = F.pack(feats, targets)
    count = len(feats)
    packed["won"] = np.full((count,), won, np.int8)
    packed["game"] = np.full((count,), game_id, np.int32)
    return {
        "game": int(game_index),
        "ok": True,
        "error": str(error) if error is not None else None,
        "samples": count,
        "won": won,
        "packed": packed,
    }


def generate_rl(
    out_path,
    *,
    kit,
    student_npz,
    games: int,
    temp: float,
    workers,
    seed: int,
    max_steps: int = 5000,
) -> dict:
    """Generate one on-policy REINFORCE shard; return run statistics."""
    _bootstrap_paths()
    if games < 0:
        raise ValueError("games must be >= 0")
    if not student_npz:
        raise ValueError("student_npz is required")
    opponents, _eval_opponents, student_deck, teacher_dir = discover_kit(Path(kit))
    if not opponents:
        raise ValueError("kit has no opponents")
    if workers is None:
        workers = os.cpu_count() or 1
    workers = max(1, int(workers))

    opp_items = [(str(name), os.fspath(path)) for name, path in opponents.items()]
    names = [name for name, _path in opp_items]
    tasks = [(index, names[index % len(names)]) for index in range(games)]

    start = time.perf_counter()
    results = []
    if tasks:
        context = _pool_context()
        init_args = (
            os.fspath(teacher_dir),
            os.fspath(student_deck),
            dict(opp_items),
            os.fspath(student_npz),
            float(temp),
            int(seed),
            int(max_steps),
        )
        with context.Pool(
            processes=min(workers, len(tasks)),
            initializer=_worker_init,
            initargs=init_args,
        ) as pool:
            done = 0
            step = max(1, games // 10)
            next_report = step
            completed = 0
            won_games = 0
            total_samples = 0
            iterator = pool.imap_unordered(_run_game, tasks, chunksize=1)
            while True:
                try:
                    result = iterator.next()
                except StopIteration:
                    break
                done += 1
                results.append(result)
                if result["ok"]:
                    completed += 1
                    won_games += int(bool(result["won"]))
                    total_samples += result["samples"]
                if done >= next_report or done == games:
                    elapsed = time.perf_counter() - start
                    rate = (won_games / completed) if completed else 0.0
                    print(
                        f"  rl-gen {done}/{games} games  "
                        f"samples={total_samples}  "
                        f"win={rate:.1%}  {elapsed:.1f}s",
                        flush=True,
                    )
                    while next_report <= done:
                        next_report += step

    merged = _merge([result.get("packed") for result in results])
    samples = int(merged["g"].shape[0]) if "g" in merged else 0

    errors = sum(1 for result in results if not result["ok"])
    if errors:
        first = next(result["error"] for result in results if not result["ok"])
        print(f"  rl-gen: {errors}/{games} games failed; first: {first}", flush=True)
    if games and errors > MAX_ERROR_RATE * games:
        # Never leave a shard the next run would happily train on.
        raise RuntimeError(
            f"rl-gen: {errors}/{games} games failed "
            f"(limit {MAX_ERROR_RATE:.0%}); shard not written"
        )
    _write_atomic(out_path, merged)

    seconds = time.perf_counter() - start
    won = sum(int(bool(result["won"])) for result in results if result["ok"])
    win_rate = (won / completed) if completed else 0.0
    stats = {
        "games": completed,
        "samples": samples,
        "win_rate": win_rate,
        "seconds": seconds,
        "errors": errors,
    }
    print(
        f"rl-gen: {stats['games']} games, {stats['samples']} samples, "
        f"win_rate={stats['win_rate']:.1%}, {stats['seconds']:.1f}s -> {out_path}",
        flush=True,
    )
    return stats


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _constant_lr(step: int, warmup: int, base_lr: float) -> float:
    """Linear warmup, then a constant learning rate."""
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    return base_lr


def _rl_losses(
    model, ref, batch, *, kl_coef: float, value_weight: float, adv_clip: float,
    old=None, clip_eps: float = 0.2,
):
    """Clipped policy gradient + KL(anchor) + value BCE (float32 math).

    With ``old`` (the frozen model that generated the shard) the policy term is
    the PPO clipped surrogate on ``ratio = pi(a) / pi_old(a)``; without it, it
    is plain REINFORCE (unbounded: it collapsed the policy in practice).
    """
    import torch

    mask = batch["mask"].bool()
    target = batch["target"].float()
    won = batch["won"].float().reshape(-1)

    logits, value_logit = model(batch)
    logits = logits.float()
    value_logit = value_logit.float().reshape(-1)

    with torch.no_grad():
        ref_logits, ref_value = ref(batch)
        ref_logits = ref_logits.float()
        ref_value = ref_value.float().reshape(-1)
        advantage = torch.clamp(won - torch.sigmoid(ref_value), -adv_clip, adv_clip)

    logp = torch.log_softmax(logits, dim=-1)
    logp_a = (target * logp).sum(dim=-1)
    clip_frac = torch.zeros((), device=logits.device)
    if old is None:
        pg = -(advantage * logp_a).mean()
    else:
        with torch.no_grad():
            old_logits, _old_value = old(batch)
            old_logp_a = (target * torch.log_softmax(old_logits.float(), dim=-1)).sum(dim=-1)
        ratio = torch.exp(logp_a - old_logp_a)
        clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        pg = -torch.min(ratio * advantage, clipped * advantage).mean()
        clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean().detach()

    # KL(ref || policy), summed over legal slots only; illegal slots carry
    # -1e9 in both models and are masked out explicitly so no NaN/inf leaks in.
    ref_masked = ref_logits.masked_fill(~mask, -1e9)
    ref_logp = torch.log_softmax(ref_masked, dim=-1)
    ref_prob = torch.softmax(ref_masked, dim=-1)
    kl_terms = torch.where(
        mask, ref_prob * (ref_logp - logp), torch.zeros_like(ref_logp)
    )
    kl = kl_terms.sum(dim=-1).mean()

    value = torch.nn.functional.binary_cross_entropy_with_logits(value_logit, won)

    loss = pg + kl_coef * kl + value_weight * value

    prob = torch.exp(logp)
    entropy = torch.where(mask, -prob * logp, torch.zeros_like(logp)).sum(dim=-1).mean()

    stats = {
        "loss": loss.detach(),
        "pg": pg.detach(),
        "kl": kl.detach(),
        "value": value.detach(),
        "mean_adv": advantage.mean(),
        "mean_abs_adv": advantage.abs().mean(),
        "entropy": entropy.detach(),
        "clip_frac": clip_frac,
    }
    return loss, stats


def _shard_win_rate(data) -> float:
    """Per-game win rate over unique game ids (sample-weighted fallback)."""
    game = np.asarray(data.game).reshape(-1)
    won = np.asarray(data.won).reshape(-1)
    if won.size == 0:
        return 0.0
    if game.size:
        first = {}
        for index, value in enumerate(game.tolist()):
            first.setdefault(int(value), index)
        if first:
            return float(np.mean([won[index] for index in first.values()]))
    return float(np.mean(won))


def rl_train(
    shards,
    out_dir,
    *,
    init_pt,
    ref_pt,
    epochs: int = 1,
    batch: int = 1024,
    lr: float = 2e-5,
    kl_coef: float = 0.1,
    value_weight: float = 0.25,
    adv_clip: float = 1.0,
    clip_eps: float = 0.2,
    device=None,
    seed: int = 0,
) -> dict:
    """Train the student with REINFORCE + KL and write pt/npz/metrics."""
    import torch

    try:  # package import
        from .batching import FlatData
        from .policy_net import export_numpy
        from .train import _build_model, _move
    except ImportError:  # pragma: no cover - flat import
        from batching import FlatData
        from policy_net import export_numpy
        from train import _build_model, _move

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
        print(f"rl_train: flat data on GPU failed ({exc}); keeping it on CPU", flush=True)
        torch.cuda.empty_cache()
        data = FlatData(paths, torch.device("cpu"))

    total = len(data)
    if total == 0:
        raise ValueError("shards contain no samples")

    model, ctor = _build_model(os.fspath(init_pt), 192, 3, device)
    model.train()
    ref, _ref_ctor = _build_model(os.fspath(ref_pt), 192, 3, device)
    ref.eval()
    for parameter in ref.parameters():
        parameter.requires_grad_(False)
    old = None
    if clip_eps and clip_eps > 0:
        old, _old_ctor = _build_model(os.fspath(init_pt), 192, 3, device)
        old.eval()
        for parameter in old.parameters():
            parameter.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    use_amp = device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except AttributeError:  # pragma: no cover - older torch
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    steps_per_epoch = max(1, math.ceil(total / int(batch)))
    total_steps = max(1, int(epochs) * steps_per_epoch)
    warmup = max(1, int(0.03 * total_steps))

    game = np.asarray(data.game).reshape(-1)
    n_games = int(np.unique(game).size)
    win_rate = _shard_win_rate(data)

    gen = np.random.default_rng(int(seed))
    history = []
    step = 0
    os.makedirs(out_dir, exist_ok=True)
    print(
        f"rl_train: {total} samples / {n_games} games, device={device}, "
        f"amp={use_amp}, ctor={ctor}, lr={lr}, kl={kl_coef}",
        flush=True,
    )

    keys = ("loss", "pg", "kl", "value", "mean_adv", "mean_abs_adv", "entropy", "clip_frac")
    for epoch in range(int(epochs)):
        model.train()
        totals = {key: 0.0 for key in keys}
        seen = 0
        permutation = gen.permutation(total)
        for start in range(0, total, int(batch)):
            chunk = permutation[start : start + int(batch)]
            batch_dict = _move(data.batch(chunk), device)
            lr_now = _constant_lr(step, warmup, lr)
            for group in optimizer.param_groups:
                group["lr"] = lr_now
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda" if use_amp else "cpu",
                dtype=torch.float16,
                enabled=use_amp,
            ):
                loss, stats = _rl_losses(
                    model,
                    ref,
                    batch_dict,
                    kl_coef=kl_coef,
                    value_weight=value_weight,
                    adv_clip=adv_clip,
                    old=old,
                    clip_eps=clip_eps,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            n = len(chunk)
            for key in keys:
                totals[key] += float(stats[key].item()) * n
            seen += n
            step += 1

        record = {"epoch": epoch + 1}
        for key in keys:
            record[key] = totals[key] / max(seen, 1)
        record["value_loss"] = record["value"]
        record["mean_A"] = record["mean_adv"]
        record["mean_abs_A"] = record["mean_abs_adv"]
        record["win_rate"] = win_rate
        history.append(record)
        print(
            f"  epoch {epoch + 1}/{epochs}  loss={record['loss']:.4f}  "
            f"pg={record['pg']:.4f}  kl={record['kl']:.4f}  "
            f"value={record['value']:.4f}  adv={record['mean_adv']:+.4f}  "
            f"|adv|={record['mean_abs_adv']:.4f}  ent={record['entropy']:.4f}  "
            f"clip={record['clip_frac']:.3f}  "
            f"win={win_rate:.1%}",
            flush=True,
        )

    model.cpu()
    model.eval()
    state_path = os.path.join(out_dir, "student.pt")
    npz_path = os.path.join(out_dir, "student.npz")
    torch.save({"state_dict": model.state_dict(), "ctor": ctor}, state_path)
    export_numpy(model, npz_path)

    metrics = {
        "samples": total,
        "games": n_games,
        "epochs": int(epochs),
        "batch": int(batch),
        "lr": float(lr),
        "kl_coef": float(kl_coef),
        "clip_eps": float(clip_eps),
        "value_weight": float(value_weight),
        "adv_clip": float(adv_clip),
        "ctor": ctor,
        "shard_win_rate": win_rate,
        "win_rate": win_rate,
        "history": history,
        "student_pt": state_path,
        "student_npz": npz_path,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    last = history[-1] if history else {"loss": float("nan"), "kl": float("nan")}
    print(
        f"rl_train: {total} samples, {n_games} games -> {state_path}, {npz_path} "
        f"(loss={last['loss']:.4f} kl={last['kl']:.4f})",
        flush=True,
    )
    return metrics


# ---------------------------------------------------------------------------
# Resumable CLI loop
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="REINFORCE + KL fine-tuning of the v2 student with resume.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--kit", required=True, help="kit directory")
    parser.add_argument("--init", required=True, help="starting student.pt")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--iters", type=int, default=8, help="RL iterations")
    parser.add_argument("--games", type=int, default=2400, help="games per iteration")
    parser.add_argument("--temp", type=float, default=1.0, help="sampling temperature")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="pool workers")
    parser.add_argument("--lr", type=float, default=2e-5, help="learning rate")
    parser.add_argument("--kl", type=float, default=0.1, help="KL coefficient")
    parser.add_argument("--clip", type=float, default=0.2,
                        help="PPO ratio clip (0 = plain REINFORCE)")
    parser.add_argument("--epochs", type=int, default=1, help="epochs per iteration")
    parser.add_argument("--batch", type=int, default=1024, help="batch size")
    parser.add_argument("--seed", type=int, default=0, help="base seed")
    parser.add_argument("--eval-matches", type=int, default=0,
                        help="BO3 matches per eval opponent (0 disables)")
    parser.add_argument("--window", type=int, default=1,
                        help="number of recent shards to train on")
    return parser.parse_args(argv)


def _nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _pct(value) -> str:
    return "n/a" if value is None else f"{100.0 * float(value):.1f}%"


def _num(value, digits: int = 4) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def _shard_stats(path: Path) -> dict:
    """Games/samples/win-rate of a written shard (per unique game id)."""
    try:
        with np.load(path, allow_pickle=False) as data:
            files = set(data.files)
            won = np.asarray(data["won"]).reshape(-1) if "won" in files else np.zeros(0)
            game = (
                np.asarray(data["game"]).reshape(-1)
                if "game" in files
                else np.arange(won.size)
            )
    except (OSError, ValueError):
        return {"games": None, "samples": None, "win_rate": None}
    if won.size == 0:
        return {"games": 0, "samples": 0, "win_rate": 0.0}
    first = {}
    for index, value in enumerate(game.tolist()):
        first.setdefault(int(value), index)
    rate = float(np.mean([won[index] for index in first.values()]))
    return {"games": len(first), "samples": int(won.size), "win_rate": rate}


def _eval_rate(report) -> float | None:
    if not isinstance(report, dict):
        return None
    student = report.get("student") or {}
    overall = student.get("overall") or {}
    rate = overall.get("win_rate")
    return float(rate) if isinstance(rate, (int, float)) else None


def main(argv: list[str] | None = None) -> int:
    """Run the RL iteration loop; return 0 on success."""
    started = time.perf_counter()
    args = parse_args(argv)
    kit = Path(args.kit).expanduser().resolve()
    init_pt = Path(args.init).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    init_npz = init_pt.with_suffix(".npz")

    if not init_pt.is_file() or not init_npz.is_file():
        print(
            f"setup error: missing init model {init_pt} / {init_npz}",
            file=sys.stderr,
            flush=True,
        )
        return 1
    out.mkdir(parents=True, exist_ok=True)
    setup_paths(kit)
    try:
        opponents, eval_opponents, student_deck, teacher_dir = discover_kit(kit)
    except Exception as exc:  # noqa: BLE001 - setup errors are fatal and clear
        print(f"setup error: {exc}", file=sys.stderr, flush=True)
        return 1

    print(
        f"rl: kit={kit} out={out} init={init_pt} iters={args.iters} "
        f"games={args.games} workers={args.workers} window={args.window}",
        flush=True,
    )
    print(f"rl: opponents ({len(opponents)}): {', '.join(opponents)}", flush=True)
    print(f"rl: eval opponents ({len(eval_opponents)}): {', '.join(eval_opponents)}",
          flush=True)

    from evaluate import evaluate

    window = max(1, int(args.window))
    for index in range(1, int(args.iters) + 1):
        shard = out / f"shard_{index}.npz"
        iter_dir = out / f"iter_{index}"
        eval_path = out / f"eval_{index}.json"
        seed = int(args.seed) * 100 + index

        if index == 1:
            current_pt, current_npz = init_pt, init_npz
        else:
            previous = out / f"iter_{index - 1}"
            current_pt = previous / "student.pt"
            current_npz = previous / "student.npz"
        if not current_pt.is_file() or not current_npz.is_file():
            print(f"rl: iteration {index}: current model missing "
                  f"({current_pt}); stopping", flush=True)
            break

        # 1. on-policy shard
        if _nonempty(shard):
            shard_stats = _shard_stats(shard)
            print(f"rl: iteration {index}: shard skipped (exists): {shard}", flush=True)
        else:
            shard_stats = generate_rl(
                shard,
                kit=kit,
                student_npz=current_npz,
                games=int(args.games),
                temp=float(args.temp),
                workers=args.workers,
                seed=seed,
            )

        # 2. RL training on the last --window shards
        present = [
            candidate
            for candidate in (
                out / f"shard_{other}.npz"
                for other in range(max(1, index - window + 1), index + 1)
            )
            if _nonempty(candidate)
        ]
        if not present:
            print(f"rl: iteration {index}: no shard to train on; stopping", flush=True)
            break
        if (iter_dir / "student.pt").is_file() and (iter_dir / "student.npz").is_file():
            metrics = _read_json(iter_dir / "metrics.json") or {}
            print(f"rl: iteration {index}: train skipped (exists): {iter_dir}",
                  flush=True)
        else:
            metrics = rl_train(
                present,
                iter_dir,
                init_pt=current_pt,
                ref_pt=init_pt,
                epochs=int(args.epochs),
                batch=int(args.batch),
                lr=float(args.lr),
                kl_coef=float(args.kl),
                clip_eps=float(args.clip),
                seed=seed,
                device=None,
            )

        # 3. optional BO3 evaluation
        eval_rate = None
        if int(args.eval_matches) > 0:
            payload = _read_json(eval_path)
            if isinstance(payload, dict):
                eval_rate = _eval_rate(payload)
                print(f"rl: iteration {index}: eval skipped (exists): {eval_path}",
                      flush=True)
            else:
                report = evaluate(
                    iter_dir / "student.npz",
                    teacher_dir=teacher_dir,
                    my_deck=student_deck,
                    opp_decks=eval_opponents,
                    matches=int(args.eval_matches),
                    workers=args.workers,
                    seed=seed,
                    include_teacher=False,
                    out_json=eval_path,
                )
                eval_rate = _eval_rate(report)

        history = (metrics.get("history") or [{}])[-1]
        hours = (time.perf_counter() - started) / 3600.0
        line = (
            f"iter {index}/{args.iters}  {hours:.2f} h  "
            f"shard_win={_pct(shard_stats.get('win_rate'))}  "
            f"samples={shard_stats.get('samples')}  "
            f"loss={_num(history.get('loss'))}  pg={_num(history.get('pg'))}  "
            f"kl={_num(history.get('kl'))}  value={_num(history.get('value'))}  "
            f"ent={_num(history.get('entropy'))}  "
            f"eval={_pct(eval_rate)}"
        )
        print(line, flush=True)
        with open(out / "progress.md", "a", encoding="utf-8") as handle:
            handle.write(f"- {line}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
