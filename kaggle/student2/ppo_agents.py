"""Public-PPO bundle wrappers: a plain play agent and a DAgger labeler.

``PPOAgent`` mirrors the bundle's ``main.py`` for local arena play: it resets
its ``InfoTracker`` on the deck-select call and on a ``current.round`` change
(BO3), answers with ``SearchAgent.agent`` (cfg=None -> greedy policy), forces
YES on the IS_FIRST choice (context 41), and never raises (a legal random
answer is the last resort).

``Teacher`` adds ``label(obs)``: on every decision of its seat it updates the
tracker exactly like ``SearchAgent.agent`` does and returns the teacher's
answer plus one probability target per sequential pick of the greedy
``_decompose``.  The target is the softmax of the teacher logits restricted to
legal slots.  The student slot layout is fixed here (option ``i`` -> slot
``i``, teacher STOP -> slot 64) and deliberately does not depend on any
``featurizer`` constant, so the labeller and the featurizer can evolve apart.

The bundle directory must be put at the front of ``sys.path`` before its
``ptcg`` package is imported; every instance does that itself.
"""

from __future__ import annotations

import os
import random
import sys
import tempfile

import numpy as np

__all__ = ["PPOAgent", "Teacher", "load_deck", "DECK_SELECT_OBS"]

# select.context value of the "who goes first?" choice; option type 1 = YES.
IS_FIRST = 41

# Teacher policy layout: 64 slots, index 63 is its STOP action.
_TEACHER_MAX_OPTIONS = 64
_TEACHER_STOP = _TEACHER_MAX_OPTIONS - 1

# Student target layout: one slot per option plus STOP at the very end.
STUDENT_SLOTS = 65
STUDENT_STOP_SLOT = 64

# Kaggle opens every BO3 episode with this call.  Bots reset per-episode state
# there; arena.play_game does not send it, so direct callers reset themselves.
DECK_SELECT_OBS = {
    "select": None,
    "current": None,
    "logs": [],
    "search_begin_input": None,
}


def load_deck(deck) -> list[int]:
    """Return a 60-card id list from a path, a sequence of ids, or None."""
    if deck is None:
        return []
    if isinstance(deck, (str, bytes, os.PathLike)):
        with open(deck, "r", encoding="utf-8") as handle:
            ids = [int(line.strip()) for line in handle if line.strip()]
        return ids[:60]
    return [int(x) for x in deck][:60]


def _legal_random(select: dict, rng: random.Random) -> list[int]:
    """A legal, unique answer for ``select``; never raises."""
    options = select.get("option") or []
    n = len(options)
    if n <= 0:
        return []
    try:
        lo = int(select.get("minCount", 0) or 0)
        hi = int(select.get("maxCount", 0) or 0)
    except (TypeError, ValueError):
        lo, hi = 0, n
    lo = min(max(lo, 0), n)
    hi = min(max(hi, lo), n)
    k = rng.randint(lo, hi)
    return sorted(rng.sample(range(n), k))


def _is_first_answer(obs: dict, answer):
    """Apply the bundle's IS_FIRST override (context 41 -> first YES option)."""
    sel = obs.get("select") or {}
    try:
        context = int(sel.get("context"))
    except (TypeError, ValueError):
        context = -1
    if context != IS_FIRST:
        return [int(x) for x in answer]
    for index, option in enumerate(sel.get("option") or []):
        if isinstance(option, dict) and option.get("type") == 1:
            return [index]
    return [int(x) for x in answer]


def _teacher_target_probs(logits, picked, stop_ok: bool, n_options: int) -> np.ndarray:
    """Softmax over legal teacher slots, mapped onto the fixed student layout.

    Teacher option ``i`` maps to student slot ``i`` and teacher STOP (index 63)
    maps to slot 64.  No featurizer constant is consulted.
    """
    probs = np.zeros(STUDENT_SLOTS, np.float32)
    source = []
    slots = []
    for index in range(min(int(n_options), _TEACHER_STOP)):
        if index in picked:
            continue
        source.append(index)
        slots.append(index)
    if stop_ok:
        source.append(_TEACHER_STOP)
        slots.append(STUDENT_STOP_SLOT)
    if not source:
        return probs
    values = np.asarray(logits, np.float64)[source]
    values = values - values.max()
    weights = np.exp(values)
    weights /= weights.sum()
    probs[slots] = weights.astype(np.float32)
    return probs


class PPOAgent:
    """Local-play wrapper around one public-PPO bundle's ``SearchAgent``."""

    def __init__(self, bundle_dir, deck_path, seed: int = 0, heads: int = 8):
        self.bundle_dir = os.path.abspath(os.fspath(bundle_dir))
        if self.bundle_dir not in sys.path:
            sys.path.insert(0, self.bundle_dir)

        import torch  # noqa: F401 - the bundle needs it and sets no threads here
        from ptcg.rl.search_agent import SearchAgent
        from ptcg.tracker import InfoTracker

        self._InfoTracker = InfoTracker
        self._SearchAgent = SearchAgent
        self.rng = random.Random(seed)
        self._round = None

        deck = load_deck(deck_path)
        tmp_path = None
        model_path = os.path.join(self.bundle_dir, "model.pt")
        if isinstance(deck_path, (str, bytes, os.PathLike)):
            search_deck_path = os.fspath(deck_path)
        else:
            # SearchAgent wants a deck file; hand it a short-lived one.
            handle = tempfile.NamedTemporaryFile(
                "w", suffix=".csv", delete=False, encoding="utf-8"
            )
            handle.write("\n".join(str(card) for card in deck) + "\n")
            handle.close()
            search_deck_path = tmp_path = handle.name
        try:
            self.sa = SearchAgent(
                model_path,
                search_deck_path,
                cfg=None,
                seed=seed,
                device="cpu",
                data_dir=self.bundle_dir,
                heads=heads,
                temp=0.0,
            )
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        self.deck = deck or list(self.sa.deck)
        self.sa.deck = list(self.deck)
        self.sa.filler = list(self.deck)

    # -- resets -----------------------------------------------------------
    def _reset_episode(self) -> None:
        self._round = None
        self.sa.tracker = self._InfoTracker(self.deck)
        self.sa.forced_run = 0

    def _note_round(self, obs: dict) -> None:
        current = obs.get("current") or {}
        round_id = current.get("round")
        if round_id != self._round and self._round is not None:
            self.sa.tracker = self._InfoTracker(self.deck)
            self.sa.forced_run = 0
        self._round = round_id

    # -- play -------------------------------------------------------------
    def agent(self, obs) -> list[int]:
        """Play one decision like the bundle's ``main.py``; never raises."""
        try:
            if not isinstance(obs, dict) or obs.get("select") is None:
                self._reset_episode()
                return list(self.deck)
            self._note_round(obs)
            answer = self.sa.agent(obs)
            return _is_first_answer(obs, answer)
        except Exception:  # noqa: BLE001 - an invalid answer forfeits the game
            select = obs.get("select") if isinstance(obs, dict) else None
            if isinstance(select, dict):
                return _legal_random(select, self.rng)
            return []

    __call__ = agent

    # -- helper used by Teacher's failure path ---------------------------
    def _legal(self, select: dict) -> list[int]:
        return _legal_random(select, self.rng)


class Teacher(PPOAgent):
    """PPO bundle used as a DAgger labeler on every decision of its seat."""

    def label(self, obs):
        """Return ``(answer, steps)`` for one decision.

        ``steps`` is a list of ``{"picked", "stop_ok", "probs"}`` dicts, one
        per sequential pick of the teacher's greedy decomposition.  Forced
        selects and the deck-select call return an empty step list.
        """
        try:
            return self._label(obs)
        except Exception:  # noqa: BLE001 - keep the data pipeline alive
            self.sa.forced_run = 0
            if not isinstance(obs, dict) or obs.get("select") is None:
                return list(self.deck), []
            return _legal_random(obs["select"], self.rng), []

    def _label(self, obs):
        if not isinstance(obs, dict) or obs.get("select") is None:
            self._reset_episode()
            return list(self.deck), []

        self._note_round(obs)
        select = obs["select"]
        if self.sa.tracker is None:
            self.sa.tracker = self._InfoTracker(self.deck)
        # Same update order as SearchAgent.agent: tracker sees every decision.
        self.sa.tracker.update(obs)

        forced = self.sa._forced(select)
        if forced is not None:
            self.sa.forced_run += 1
            return _is_first_answer(obs, [int(x) for x in forced]), []

        options = select.get("option") or []
        n = len(options)
        min_count = int(select.get("minCount", 0) or 0)
        max_count = int(select.get("maxCount", 0) or 0)
        if max_count <= 0:
            self.sa.forced_run = 0
            return [], []

        picked: list[int] = []
        steps = []
        while True:
            stop_ok = bool(
                len(picked) >= min_count and (max_count > 1 or min_count == 0)
            )
            logits, _value = self.sa._logits(
                obs, picked, stop_ok, self.sa.forced_run, self.sa.tracker
            )
            if hasattr(logits, "detach"):
                logits_np = logits.detach().cpu().numpy().astype(np.float32)
            else:  # pragma: no cover - SearchAgent returns a CPU tensor
                logits_np = np.asarray(logits, np.float32)
            steps.append(
                {
                    "picked": list(picked),
                    "stop_ok": stop_ok,
                    "probs": _teacher_target_probs(
                        logits_np, picked, stop_ok, n
                    ),
                }
            )

            # Verbatim SearchAgent._decompose, temp=0 (argmax) per pick.
            action = int(np.argmax(logits_np))
            if action == _TEACHER_STOP:
                if stop_ok:
                    answer = picked
                    break
                action = next(
                    (j for j in range(n) if j not in picked), 0
                )
            if action >= n or action in picked:
                action = next((j for j in range(n) if j not in picked), None)
                if action is None:
                    answer = picked
                    break
            if max_count == 1:
                answer = [action]
                break
            picked.append(action)
            if len(picked) >= max_count:
                answer = picked
                break

        self.sa.forced_run = 0
        return _is_first_answer(obs, answer), steps
