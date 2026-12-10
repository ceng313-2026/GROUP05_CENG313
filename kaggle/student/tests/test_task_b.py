"""Task B tests: student decision legality and teacher-target mapping.

Runs under pytest and as a plain script::

    python kaggle/student/tests/test_task_b.py

No engine or teacher bundle is needed; a tiny stub policy exposes
``logits(feat)`` and the featurizer degrades gracefully on minimal obs dicts.
"""

from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_STUDENT = os.path.dirname(_HERE)
for _path in (_STUDENT, os.path.join(os.path.dirname(os.path.dirname(_STUDENT)), "vendor")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import featurizer as F  # noqa: E402
from decide import decide  # noqa: E402
from ppo_agents import _teacher_target_probs  # noqa: E402


class _StubPolicy:
    """Scores the first legal slot, or STOP when ``stop_first`` is set."""

    def __init__(self, stop_first=False, seed=0):
        self.stop_first = stop_first
        self.rng = np.random.default_rng(seed)

    def logits(self, feat):
        out = np.full(F.MAX_OPTIONS + 1, -1e9, np.float32)
        legal = np.flatnonzero(np.asarray(feat["mask"], bool))
        if legal.size == 0:
            return out
        if self.stop_first and F.STOP_SLOT in legal:
            out[F.STOP_SLOT] = 0.0
        else:
            out[legal[0]] = 0.0
        out += self.rng.normal(0.0, 0.01, out.shape).astype(np.float32)
        return out


def _obs(options=4, min_count=1, max_count=1, context=0, types=None):
    option = [{"type": 7} for _ in range(options)]
    if types is not None:
        for index, value in types.items():
            option[index]["type"] = value
    return {
        "current": {"yourIndex": 0, "players": [{}, {}], "turn": 1, "result": -1},
        "select": {
            "type": 2,
            "context": context,
            "minCount": min_count,
            "maxCount": max_count,
            "option": option,
        },
    }


def _check(answer, min_count, max_count, n):
    assert isinstance(answer, list)
    assert len(answer) == len(set(answer))
    assert min_count <= len(answer) <= max_count
    assert all(0 <= index < n for index in answer)


def test_single_pick():
    policy = _StubPolicy()
    answer = decide(policy, _obs(options=5, min_count=1, max_count=1))
    _check(answer, 1, 1, 5)
    assert answer == [0]


def test_multi_pick_stops_at_max():
    policy = _StubPolicy()
    answer = decide(policy, _obs(options=6, min_count=2, max_count=3))
    _check(answer, 2, 3, 6)
    assert answer == [0, 1, 2]


def test_stop_is_legal():
    policy = _StubPolicy(stop_first=True)
    answer = decide(policy, _obs(options=5, min_count=0, max_count=2))
    _check(answer, 0, 2, 5)
    assert answer == []


def test_forced_select():
    policy = _StubPolicy()
    answer = decide(policy, _obs(options=4, min_count=4, max_count=4))
    assert answer == [0, 1, 2, 3]


def test_is_first_override():
    policy = _StubPolicy()
    obs = _obs(options=3, min_count=1, max_count=1, context=41, types={2: 1})
    assert decide(policy, obs) == [2]


def test_random_selects_stay_legal():
    policy = _StubPolicy(seed=1)
    rng = np.random.default_rng(2)
    for _ in range(40):
        n = int(rng.integers(1, 20))
        lo = int(rng.integers(0, n))
        hi = int(rng.integers(lo, n + 1))
        stop_first = bool(rng.integers(0, 2))
        answer = decide(
            _StubPolicy(stop_first=stop_first), _obs(n, lo, hi), temp=0.0
        )
        _check(answer, lo, hi, n)


def test_teacher_target_mapping():
    n = 5
    logits = np.full(64, -20.0, np.float32)
    logits[2] = 10.0
    probs = _teacher_target_probs(logits, picked=[], stop_ok=True, n_options=n)
    assert probs.shape == (F.MAX_OPTIONS + 1,)
    assert probs.dtype == np.float32
    assert abs(float(probs.sum()) - 1.0) < 1e-5
    assert int(np.argmax(probs)) == 2
    assert probs[F.STOP_SLOT] < 1e-6

    logits = np.full(64, -20.0, np.float32)
    logits[63] = 10.0
    probs = _teacher_target_probs(logits, picked=[], stop_ok=True, n_options=n)
    assert int(np.argmax(probs)) == F.STOP_SLOT
    assert abs(float(probs.sum()) - 1.0) < 1e-5

    # STOP is excluded when illegal, and picked options are excluded too.
    probs = _teacher_target_probs(logits, picked=[], stop_ok=False, n_options=n)
    assert abs(float(probs.sum()) - 1.0) < 1e-5
    assert probs[F.STOP_SLOT] == 0.0
    probs = _teacher_target_probs(logits, picked=[0, 1, 2, 3], stop_ok=False, n_options=n)
    assert abs(float(probs[4]) - 1.0) < 1e-5


def main():
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    main()
