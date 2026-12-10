"""DAgger data generation for the student v2 policy.

Plays ``games`` single games against cycling public-PPO opponents, with the
engine seat of our agent randomised per game.  A single ``Tracker`` follows
our seat through a game and is updated once per observation (forced selects
included) before the featurizer runs.  Every decision of our seat asks the
teacher for labels (one probability target per sequential pick), records a
training sample for each step of a select with >= 2 options, then executes the
teacher answer with probability ``beta`` and the student otherwise.
``beta == 1`` is pure teacher play (behaviour cloning source).

Games run in a spawn-safe ``multiprocessing`` pool; every worker builds the
teacher, the opponents (lazily) and the NumPy student once.  One compressed
NPZ shard is written atomically with the ``featurizer.pack`` layout plus
``won``, ``game`` and ``beta``.
"""

from __future__ import annotations

import os

# BLAS oversubscription cost v1 a ~5x slowdown: pin single-threaded BLAS here,
# before numpy/torch are imported in this process and its spawned workers.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import multiprocessing as mp
import random
import sys
import time
import traceback

import numpy as np

STALL_TIMEOUT = float(os.environ.get("STUDENT_STALL_TIMEOUT", "900"))
MAX_ERROR_RATE = 0.05

try:  # package import
    from . import featurizer as F
    from .decide import decide
    from .ppo_agents import DECK_SELECT_OBS, PPOAgent, Teacher, load_deck
    from .tracker import Tracker
except ImportError:  # pragma: no cover - flat import with the dir on sys.path
    import featurizer as F
    from decide import decide
    from ppo_agents import DECK_SELECT_OBS, PPOAgent, Teacher, load_deck
    from tracker import Tracker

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
    only usable method.  Scripts (``run_pipeline``) get spawn as intended.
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


def _game_id(seed: int, game_index: int) -> int:
    value = int(seed) * 1_000_000 + int(game_index)
    return value % int(np.iinfo(np.int32).max)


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
    teacher = _W["teacher"]
    opponent = _opponent(opp_name)
    my_deck = list(_W["my_deck"])
    opp_deck = list(opponent.deck)
    beta = _W["beta"]
    policy = _W["policy"]
    max_steps = _W["max_steps"]

    game_id = _game_id(_W["seed"], game_index)
    rng = random.Random(game_id)
    tracker = Tracker(my_deck)

    feats = []
    targets = []

    def our_agent(obs):
        if not isinstance(obs, dict) or obs.get("select") is None:
            tracker.reset()
            teacher.agent(obs)
            return list(my_deck)
        # Exactly once per observation of our seat, before featurize/decide.
        tracker.update(obs)
        answer, steps = teacher.label(obs)
        option_count = len(obs["select"].get("option") or [])
        if option_count >= 2:
            for step in steps:
                feat = F.featurize(obs, step["picked"], step["stop_ok"], tracker)
                feats.append(feat)
                targets.append(F.class_target(feat, step["probs"]))
        if beta >= 1.0 or policy is None or rng.random() < beta:
            return answer
        return decide(policy, obs, tracker, temp=_W["temp"], rng=rng)

    _reset(teacher)
    _reset(opponent)
    # Randomise which engine seat is ours and who picks the turn order.
    our_seat = 0 if rng.random() < 0.5 else 1
    reverse = rng.random() < 0.5
    if our_seat == 0:
        result = arena.play_game(
            our_agent, opponent, my_deck, opp_deck, reverse, max_steps
        )
    else:
        result = arena.play_game(
            opponent, our_agent, opp_deck, my_deck, reverse, max_steps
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

def _empty_shard() -> dict:
    packed = F.pack([], [])
    packed["won"] = np.zeros((0,), np.int8)
    packed["game"] = np.zeros((0,), np.int32)
    return packed


def _merge(packed_list) -> dict:
    packed_list = [item for item in packed_list if item is not None]
    if not packed_list:
        return _empty_shard()
    return F.concat(packed_list)


def _write_atomic(out_path, payload: dict) -> None:
    """Write the shard to a temporary file, then rename it into place."""
    path = os.path.abspath(os.fspath(out_path))
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp{os.getpid()}"
    try:
        with open(tmp_path, "wb") as handle:
            np.savez_compressed(handle, **payload)
        os.replace(tmp_path, path)
    finally:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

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
    opp_weights: dict | None = None,
) -> dict:
    """Generate one DAgger shard and return ``{games, samples, win_rate, seconds}``.

    ``opp_weights`` maps opponent names to integer weights (default 1): an
    opponent with weight w appears w times in the round-robin cycle.
    """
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
    weights = opp_weights or {}
    cycle = [name for name, _ in opp_items
             for _ in range(max(0, int(weights.get(name, 1))))]
    if not cycle:
        raise ValueError("opp_weights leave no opponent with a positive weight")
    tasks = [(index, cycle[index % len(cycle)]) for index in range(games)]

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

    merged = _merge([result.get("packed") for result in results])
    merged["beta"] = np.float32(beta)
    samples = int(merged["g"].shape[0]) if "g" in merged else 0

    errors = sum(1 for result in results if not result["ok"])
    if errors:
        first = next(result["error"] for result in results if not result["ok"])
        print(f"  datagen: {errors}/{games} games failed; first: {first}", flush=True)
    if games and errors > MAX_ERROR_RATE * games:
        # Never leave a shard the next run would happily train on.
        raise RuntimeError(
            f"datagen: {errors}/{games} games failed "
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
        f"datagen: {stats['games']} games, {stats['samples']} samples, "
        f"win_rate={stats['win_rate']:.1%}, {stats['seconds']:.1f}s -> {out_path}",
        flush=True,
    )
    return stats
