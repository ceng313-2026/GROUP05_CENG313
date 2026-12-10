"""NumPy-only decision rule for the v2 student (sequential pick + STOP).

``decide`` is the play-time counterpart of the teacher labeller: it walks the
same sequential decomposition, but scores legal slots with the exported student
network.  Forced selects short-circuit, STOP ends a multi-pick, ``maxCount ==
1`` returns after one pick, and the IS_FIRST question is forced to YES.

The caller has already called ``tracker.update(obs)``; ``decide`` only reads
the tracker through ``featurize``.  The returned answer is always legal
(unique ints within the select bounds and the option list).
"""

from __future__ import annotations

import numpy as np

try:  # package import
    from . import featurizer as F
except ImportError:  # pragma: no cover - flat import with the dir on sys.path
    import featurizer as F

__all__ = ["decide", "forced_answer"]

IS_FIRST = 41


def forced_answer(select: dict):
    """Forced selects (all options, or the only option) or None."""
    options = select.get("option") or []
    n = len(options)
    if int(select.get("minCount", 0) or 0) == int(select.get("maxCount", 0) or 0) == n:
        return list(range(n))
    if n == 1 and int(select.get("minCount", 0) or 0) >= 1:
        return [0]
    return None


def _legal_random(select: dict, rng) -> list[int]:
    options = select.get("option") or []
    n = len(options)
    if n <= 0:
        return []
    min_count = min(max(int(select.get("minCount", 0) or 0), 0), n)
    max_count = min(max(int(select.get("maxCount", 0) or 0), min_count), n)
    if rng is not None and hasattr(rng, "randint"):
        count = rng.randint(min_count, max_count)
        return sorted(rng.sample(range(n), count))
    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng()
    count = int(generator.integers(min_count, max_count + 1))
    return sorted(int(x) for x in generator.choice(n, size=count, replace=False))


def _sample_index(legal: np.ndarray, probs: np.ndarray, rng) -> int:
    """Draw one slot from ``legal`` with ``probs`` using any rng flavour."""
    if isinstance(rng, np.random.Generator):
        return int(rng.choice(legal, p=probs))
    if rng is not None and hasattr(rng, "choices"):
        weights = [float(p) for p in probs]
        return int(rng.choices([int(x) for x in legal], weights=weights, k=1)[0])
    index = int(np.random.choice(len(legal), p=probs))
    return int(legal[index])


def _is_first_answer(select: dict, answer: list[int]) -> list[int]:
    if int(select.get("context", -1) or -1) != IS_FIRST:
        return answer
    for index, option in enumerate(select.get("option") or []):
        if isinstance(option, dict) and option.get("type") == 1:
            return [index]
    return answer


def _legalize(answer, select: dict, rng) -> list[int]:
    """Last-resort guard so the caller always gets a legal answer."""
    options = select.get("option") or []
    n = len(options)
    min_count = min(max(int(select.get("minCount", 0) or 0), 0), n)
    max_count = min(max(int(select.get("maxCount", 0) or 0), min_count), n)
    unique = []
    for index in answer:
        index = int(index)
        if 0 <= index < n and index not in unique:
            unique.append(index)
    if min_count <= len(unique) <= max_count:
        return sorted(unique)
    return _legal_random(select, rng)


def decide(policy, obs: dict, tracker, temp: float = 0.0, rng=None) -> list[int]:
    """Return a legal answer for ``obs`` using ``policy`` (a NumpyPolicy)."""
    if not isinstance(obs, dict) or obs.get("select") is None:
        return []
    select = obs["select"]
    options = select.get("option") or []
    n = len(options)
    min_count = int(select.get("minCount", 0) or 0)
    max_count = int(select.get("maxCount", 0) or 0)

    forced = forced_answer(select)
    if forced is not None:
        return _legalize(_is_first_answer(select, forced), select, rng)
    if n <= 0 or max_count <= 0:
        return _legalize(_is_first_answer(select, []), select, rng)

    picked: list[int] = []
    while True:
        stop_ok = bool(len(picked) >= min_count and (max_count > 1 or min_count == 0))
        feat = F.featurize(obs, picked, stop_ok, tracker)
        logits = np.asarray(policy.logits(feat), np.float32)
        mask = np.asarray(feat["mask"], bool)
        legal = np.flatnonzero(mask)
        if legal.size == 0:
            return _legalize(_is_first_answer(select, _legal_random(select, rng)), select, rng)

        if temp is not None and temp > 0:
            scores = logits[legal].astype(np.float64) / float(temp)
            scores -= scores.max()
            probs = np.exp(scores)
            probs /= probs.sum()
            action = _sample_index(legal, probs, rng)
        else:
            action = int(legal[int(np.argmax(logits[legal]))])

        stop_index = int(mask.shape[0] - 1)
        if action == stop_index:
            return _legalize(_is_first_answer(select, picked), select, rng)
        if max_count == 1:
            return _legalize(_is_first_answer(select, [action]), select, rng)
        picked.append(action)
        if len(picked) >= max_count:
            return _legalize(_is_first_answer(select, picked), select, rng)
