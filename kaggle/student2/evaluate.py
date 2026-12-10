"""Evaluate the student against public-PPO opponents (BO3, Wilson CI).

Matches run in a spawn-safe process pool.  Each worker builds the NumPy
student and an opponent ``PPOAgent`` (per deck, lazily) once.  One ``Tracker``
follows our seat through a whole match; the arena's per-game reset hook and
the deck-select call clear it between games.  ``reverse_first`` alternates per
match, so both turn-order preferences are covered.  Draws count as half a win.
Optionally the teacher itself is evaluated the same way as a reference.
"""

from __future__ import annotations

import os

# Single-threaded BLAS in this process and its spawned workers (see datagen).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import math
import multiprocessing as mp
import sys

# Watchdog: abort the pool if no match finishes for this many seconds.
STALL_TIMEOUT = float(os.environ.get("STUDENT_STALL_TIMEOUT", "900"))

try:  # package import
    from .decide import decide
    from .ppo_agents import PPOAgent, load_deck
    from .tracker import Tracker
except ImportError:  # pragma: no cover - flat import with the dir on sys.path
    from decide import decide
    from ppo_agents import PPOAgent, load_deck
    from tracker import Tracker

__all__ = ["evaluate", "wilson_interval"]

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_TOOLS = os.path.join(_ROOT, "tools")
_VENDOR = os.path.join(_ROOT, "vendor")


def _bootstrap_paths() -> None:
    for path in (_HERE, _TOOLS, _VENDOR):
        if os.path.isdir(path) and path not in sys.path:
            sys.path.insert(0, path)


def _arena():
    _bootstrap_paths()
    import arena  # noqa: E402 - path set up above

    return arena


def _pool_context():
    """Use spawn for scripts, fork for notebooks (no importable __main__)."""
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


def wilson_interval(wins, n, z: float = 1.96) -> list:
    """95% Wilson score interval for a binomial proportion."""
    if n <= 0:
        return [0.0, 0.0]
    p = float(wins) / float(n)
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (
        z
        * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
        / denom
    )
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _score(winner):
    if winner == 0:
        return 1.0
    if winner == 1:
        return 0.0
    if winner == 2:
        return 0.5
    return None


# ---------------------------------------------------------------------------
# Worker state
# ---------------------------------------------------------------------------

_W = {}


def _worker_init(student_npz, teacher_dir, my_deck, opp_paths, include_teacher):
    import torch

    torch.set_num_threads(1)
    _bootstrap_paths()
    from policy_np import NumpyPolicy

    _W.clear()
    _W.update(
        {
            "student_npz": os.fspath(student_npz) if student_npz else None,
            "teacher_dir": os.fspath(teacher_dir),
            "my_deck": load_deck(my_deck),
            "opp_paths": {str(k): os.fspath(v) for k, v in opp_paths.items()},
            "opps": {},
            "include_teacher": bool(include_teacher),
            "policy": NumpyPolicy(student_npz) if student_npz else None,
            "teacher": None,
        }
    )


def _opponent(name: str):
    agent = _W["opps"].get(name)
    if agent is None:
        agent = PPOAgent(_W["teacher_dir"], _W["opp_paths"][name], seed=0)
        _W["opps"][name] = agent
    return agent


def _teacher():
    if _W["teacher"] is None:
        _W["teacher"] = PPOAgent(
            _W["teacher_dir"], _W["my_deck"], seed=0
        )
    return _W["teacher"]


def _run_match(task):
    arena = _arena()
    opp_name, match_index, reverse_first = task
    opponent = _opponent(opp_name)
    my_deck = list(_W["my_deck"])
    opp_deck = list(opponent.deck)
    policy = _W["policy"]
    tracker = Tracker(my_deck)

    def student_agent(obs):
        if not isinstance(obs, dict) or obs.get("select") is None:
            tracker.reset()
            return list(my_deck)
        tracker.update(obs)
        return decide(policy, obs, tracker, temp=0.0)

    # arena.play_game calls this before every game of the match.
    student_agent.reset = tracker.reset

    student = arena.play_match(
        student_agent,
        opponent,
        my_deck,
        opp_deck,
        bo3=True,
        reverse_first=bool(reverse_first),
    )
    out = {
        "opponent": opp_name,
        "match": int(match_index),
        "student": _score(student.get("winner")),
        "student_error": student.get("error"),
    }
    if _W["include_teacher"]:
        teacher = _teacher()
        reference = arena.play_match(
            teacher,
            opponent,
            my_deck,
            opp_deck,
            bo3=True,
            reverse_first=bool(reverse_first),
        )
        out["teacher"] = _score(reference.get("winner"))
        out["teacher_error"] = reference.get("error")
    return out


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _stat(scores) -> dict:
    values = [score for score in scores if score is not None]
    n = len(values)
    wins = float(sum(values))
    rate = wins / n if n else 0.0
    return {
        "n": n,
        "wins": wins,
        "win_rate": rate,
        "wilson": wilson_interval(wins, n),
        "errors": len(scores) - n,
    }


def _aggregate(rows, key: str, opponents) -> dict:
    per_opponent = {}
    all_scores = []
    for name in opponents:
        scores = [row.get(key) for row in rows if row["opponent"] == name]
        per_opponent[name] = _stat(scores)
        all_scores.extend(scores)
    return {"opponents": per_opponent, "overall": _stat(all_scores)}


def _print_table(title: str, report: dict) -> None:
    print(title, flush=True)
    print(
        f"  {'opponent':<22}{'n':>4}{'win%':>8}   {'95% CI':<17}{'errors':>7}",
        flush=True,
    )
    for name, stat in report["opponents"].items():
        low, high = stat["wilson"]
        ci = f"[{low:.1%}, {high:.1%}]"
        print(
            f"  {name:<22}{stat['n']:>4}{stat['win_rate']:>8.1%}   "
            f"{ci:<17}{stat['errors']:>7}",
            flush=True,
        )
    overall = report["overall"]
    low, high = overall["wilson"]
    ci = f"[{low:.1%}, {high:.1%}]"
    print(
        f"  {'OVERALL':<22}{overall['n']:>4}{overall['win_rate']:>8.1%}   "
        f"{ci:<17}{overall['errors']:>7}",
        flush=True,
    )


def evaluate(
    student_npz,
    *,
    teacher_dir,
    my_deck,
    opp_decks,
    matches: int = 50,
    workers=None,
    seed: int = 0,
    include_teacher: bool = False,
    out_json=None,
) -> dict:
    """Play BO3 matches vs each opponent; return and optionally save a report."""
    _bootstrap_paths()
    if matches < 0:
        raise ValueError("matches must be >= 0")
    if not opp_decks:
        raise ValueError("opp_decks must not be empty")
    if workers is None:
        workers = os.cpu_count() or 1
    workers = max(1, int(workers))
    if not student_npz:
        raise ValueError("student_npz is required for evaluation")

    opp_items = [(str(name), os.fspath(path)) for name, path in opp_decks.items()]
    tasks = [
        (name, index, bool(index % 2 == 1))
        for name, _path in opp_items
        for index in range(int(matches))
    ]

    rows = []
    if tasks:
        context = _pool_context()
        with context.Pool(
            processes=min(workers, len(tasks)),
            initializer=_worker_init,
            initargs=(
                os.fspath(student_npz) if student_npz else None,
                os.fspath(teacher_dir),
                my_deck,
                dict(opp_items),
                bool(include_teacher),
            ),
        ) as pool:
            done = 0
            step = max(1, len(tasks) // 20)
            next_report = step
            # Watchdog: if no game finishes for STALL_TIMEOUT seconds the pool is
            # assumed stuck; keep what we have instead of hanging the whole run.
            iterator = pool.imap_unordered(_run_match, tasks, chunksize=1)
            while True:
                try:
                    row = iterator.next(timeout=STALL_TIMEOUT)
                except StopIteration:
                    break
                except mp.TimeoutError:
                    print(f"  WARNING: no result for {STALL_TIMEOUT}s; "
                          f"terminating pool and keeping completed work", flush=True)
                    pool.terminate()
                    break
                rows.append(row)
                done += 1
                if done >= next_report or done == len(tasks):
                    print(
                        f"  evaluate {done}/{len(tasks)} matches",
                        flush=True,
                    )
                    while next_report <= done:
                        next_report += step

    opponents = [name for name, _path in opp_items]
    report = {"student": _aggregate(rows, "student", opponents)}
    if include_teacher:
        report["teacher"] = _aggregate(rows, "teacher", opponents)
    report["matches_per_opponent"] = int(matches)
    report["seed"] = int(seed)
    report["student_npz"] = os.fspath(student_npz) if student_npz else None

    print(flush=True)
    _print_table("student (BO3):", report["student"])
    if include_teacher:
        _print_table("teacher reference (BO3):", report["teacher"])

    if out_json:
        parent = os.path.dirname(os.path.abspath(os.fspath(out_json)))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(f"evaluate: report -> {out_json}", flush=True)

    return report
