"""DAgger data generation for the student policy.

Plays ``games`` single games with our recorded seat fixed at seat 0, against
cycling public-PPO opponents.  Every decision of our seat first asks the
teacher for labels (one probability target per sequential pick), records a
training sample for each step of a select with >= 2 options, then executes
the teacher answer with probability ``beta`` and the student otherwise.
``beta == 1`` is pure teacher play (behaviour cloning source).

Games run in a spawn-safe ``multiprocessing`` pool; every worker builds the
teacher, the opponents (lazily) and the NumPy student once.  One compressed
NPZ shard is written with the featurizer keys plus ``target``, ``won``,
``game`` and ``beta``.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import random
import sys
import time

import numpy as np

STALL_TIMEOUT = float(os.environ.get("STUDENT_STALL_TIMEOUT", "900"))

try:  # package import
    from . import featurizer as F
except ImportError:  # pragma: no cover - flat import with the dir on sys.path
    import featurizer as F

try:  # package import
    from .decide import decide
    from .ppo_agents import DECK_SELECT_OBS, PPOAgent, Teacher, load_deck
except ImportError:  # pragma: no cover - flat import with the dir on sys.path
    from decide import decide
    from ppo_agents import DECK_SELECT_OBS, PPOAgent, Teacher, load_deck

__all__ = ["generate"]

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_TOOLS = os.path.join(_ROOT, "tools")
_VENDOR = os.path.join(_ROOT, "vendor")


def _bootstrap_paths() -> None:
    """Make the project's ``tools/`` and ``vendor/`` importable."""
    for path in (_HERE, _TOOLS, _VENDOR):
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)


def _arena():
    _bootstrap_paths()
    import arena  # noqa: E402 - path set up above

    return arena


def _pool_context():
    """Pick a start method that works here.

    Worker functions only use their ``initargs`` and module-level state, so
    they are spawn-safe.  A notebook's ``__main__`` has no importable file,
    though, where spawn would re-import a fake path forever; fork is then the
    only usable method.  Scripts (``cli_smoke``) get spawn as intended.
    """
    main_module = sys.modules.get("__main__")
    main_file = getattr(main_module, "__file__", None)
    usable_file = bool(main_file) and not str(main_file).startswith("<") \
        and os.path.exists(str(main_file))
    methods = mp.get_all_start_methods()
    if usable_file and "spawn" in methods:
        return mp.get_context("spawn")
    if "fork" in methods:
        return mp.get_context("fork")
    return mp.get_context()


def _load_policy(path):
    if not path:
        return None
    from policy_np import NumpyPolicy  # flat import; student dir is on sys.path

    return NumpyPolicy(path)


# ---------------------------------------------------------------------------
# Worker state
# ---------------------------------------------------------------------------

_W = {}


def _worker_init(
    teacher_dir,
    my_deck,
    opp_paths,
    student_npz,
    beta,
    temp,
    seed,
    max_steps,
):
    import torch

    torch.set_num_threads(1)
    _bootstrap_paths()
    _arena()  # load vendor/cg before the bundle's own copy wins the import
    _W.clear()
    _W.update(
        {
            "teacher_dir": os.fspath(teacher_dir),
            "opp_paths": {str(k): os.fspath(v) for k, v in opp_paths.items()},
            "opps": {},
            "my_deck": load_deck(my_deck),
            "policy": _load_policy(student_npz),
            "beta": float(beta),
            "temp": float(temp),
            "seed": int(seed),
            "max_steps": int(max_steps),
        }
    )
    _W["teacher"] = Teacher(teacher_dir, my_deck, seed=0)


def _opponent(name: str):
    agent = _W["opps"].get(name)
    if agent is None:
        agent = PPOAgent(_W["teacher_dir"], _W["opp_paths"][name], seed=0)
        _W["opps"][name] = agent
    return agent


def _reset(agent) -> None:
    try:
        agent.agent(DECK_SELECT_OBS)
    except Exception:  # noqa: BLE001 - reset must never kill the game
        pass


def _run_game(task):
    arena = _arena()
    game_index, opp_name = task
    teacher = _W["teacher"]
    opponent = _opponent(opp_name)
    my_deck = list(_W["my_deck"])
    opp_deck = list(opponent.deck)
    beta = _W["beta"]
    policy = _W["policy"]

    game_id = int(_W["seed"]) * 1_000_000 + int(game_index)
    game_id = game_id % int(np.iinfo(np.int32).max)
    rng = random.Random(game_id)

    feats = []
    targets = []

    def our_agent(obs):
        if not isinstance(obs, dict) or obs.get("select") is None:
            teacher.agent(obs)
            return list(my_deck)
        answer, steps = teacher.label(obs)
        option_count = len(obs["select"].get("option") or [])
        if option_count >= 2:
            for step in steps:
                feats.append(
                    F.featurize(obs, step["picked"], step["stop_ok"])
                )
                targets.append(step["probs"])
        if beta >= 1.0 or policy is None:
            return answer
        if rng.random() < beta:
            return answer
        return decide(policy, obs, _W["temp"], rng=rng)

    _reset(teacher)
    _reset(opponent)
    reverse = bool(int(game_index) % 2)
    result = arena.play_game(
        our_agent,
        opponent,
        my_deck,
        opp_deck,
        reverse,
        _W["max_steps"],
    )

    winner = result.get("winner")
    error = result.get("error")
    if winner is None or error is not None:
        return {
            "game": int(game_index),
            "ok": False,
            "error": str(error),
            "samples": 0,
            "won": None,
            "batch": None,
        }

    if not feats:
        return {
            "game": int(game_index),
            "ok": True,
            "error": None,
            "samples": 0,
            "won": int(winner == 0),
            "batch": None,
        }

    batch = F.stack(feats)
    # Option features dominate memory (MAX_OPTIONS x O_DIM per sample): keep
    # them as float16 (values are small, scaled counts); to_torch() casts back.
    batch["opt"] = batch["opt"].astype(np.float16)
    batch["target"] = np.stack(targets).astype(np.float32)
    won = int(winner == 0)
    batch["won"] = np.full((len(feats),), won, np.int8)
    batch["game"] = np.full((len(feats),), game_id, np.int32)
    return {
        "game": int(game_index),
        "ok": True,
        "error": None,
        "samples": len(feats),
        "won": won,
        "batch": batch,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_KEYS = (
    "g",
    "bags",
    "opt",
    "opt_card",
    "opt_target",
    "opt_attack",
    "mask",
    "n",
    "target",
    "won",
    "game",
)


def generate(
    out_path,
    *,
    teacher_dir,
    my_deck,
    opp_decks: dict,
    games: int,
    beta: float,
    student_npz=None,
    workers=None,
    seed: int = 0,
    max_steps: int = 5000,
    temp: float = 0.0,
) -> dict:
    """Generate one DAgger shard and return ``{games, samples, win_rate, seconds}``."""
    _bootstrap_paths()
    if games < 0:
        raise ValueError("games must be >= 0")
    if beta < 1.0 and not student_npz:
        raise ValueError("student_npz is required when beta < 1")
    if not opp_decks:
        raise ValueError("opp_decks must not be empty")
    if workers is None:
        workers = os.cpu_count() or 1
    workers = max(1, int(workers))

    opp_items = [(str(name), os.fspath(path)) for name, path in opp_decks.items()]
    tasks = [(index, opp_items[index % len(opp_items)][0]) for index in range(games)]

    start = time.perf_counter()
    results = []
    if tasks:
        context = _pool_context()
        init_args = (
            os.fspath(teacher_dir),
            my_deck,
            dict(opp_items),
            os.fspath(student_npz) if student_npz else None,
            float(beta),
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
            step = max(1, games // 20)
            next_report = step
            won_games = 0
            completed = 0
            total_samples = 0
            # Watchdog: if no game finishes for STALL_TIMEOUT seconds the pool is
            # assumed stuck; keep what we have instead of hanging the whole run.
            iterator = pool.imap_unordered(_run_game, tasks, chunksize=1)
            while True:
                try:
                    result = iterator.next(timeout=STALL_TIMEOUT)
                except StopIteration:
                    break
                except mp.TimeoutError:
                    print(f"  WARNING: no result for {STALL_TIMEOUT}s; "
                          f"terminating pool and keeping completed work", flush=True)
                    pool.terminate()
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
                        f"  datagen {done}/{games} games  "
                        f"samples={total_samples}  "
                        f"win={rate:.1%}  {elapsed:.1f}s",
                        flush=True,
                    )
                    while next_report <= done:
                        next_report += step

    batches = [
        result["batch"]
        for result in results
        if result.get("batch") is not None and result.get("samples", 0)
    ]
    if batches:
        merged = {
            key: np.concatenate([batch[key] for batch in batches])
            for key in _KEYS
        }
    else:
        empty = F.stack([])
        merged = {key: empty[key] for key in empty}
        merged["target"] = np.zeros(
            (0, F.MAX_OPTIONS + 1), np.float32
        )
        merged["won"] = np.zeros((0,), np.int8)
        merged["game"] = np.zeros((0,), np.int32)
    merged["beta"] = np.float32(beta)

    parent = os.path.dirname(os.path.abspath(os.fspath(out_path)))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "wb") as handle:
        np.savez_compressed(handle, **merged)

    completed = sum(1 for result in results if result["ok"])
    won = sum(int(bool(result["won"])) for result in results if result["ok"])
    stats = {
        "games": completed,
        "samples": int(merged["target"].shape[0]),
        "win_rate": (won / completed) if completed else 0.0,
        "seconds": time.perf_counter() - start,
    }
    print(
        f"datagen: {stats['games']} games, {stats['samples']} samples, "
        f"win_rate={stats['win_rate']:.1%}, {stats['seconds']:.1f}s -> {out_path}",
        flush=True,
    )
    return stats
