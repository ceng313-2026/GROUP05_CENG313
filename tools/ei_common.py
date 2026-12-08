#!/usr/bin/env python3
"""Shared file contract for the expert-iteration loop.

One ``.npz`` per game/round, written by ``bots/kassadin_rec`` when
``PTCG_RECORD_DIR`` is set and patched by ``tools/ei_collect.py``:

    rows      float16 [N, 10944]  encoded decision rows (fp16 is exact for
                                  every integer id in the encoder: card ids
                                  < 1448, attack ids < 1772, pointers < 161)
    action    int16   [N]         chosen slot (0..62, 63 = STOP)
    value     float32 [N]         behavior-policy value at the row
    kind      int8    [N]         0 = sequential pick, 1 = searched root
    cands     int16   [N, 4]      searched candidates (-1 = missing)
    cand_mean float32 [N, 4]      mean rollout scores (-9 = missing)
    overrode  int8    [N]         chosen != policy argmax (kind==1 only)
    result    int8    scalar      +1 win / -1 loss / 0 draw-or-unknown
    deck      str                 our bundle/deck name
    opp_deck  str                 opponent deck name (collector patches it)

The collector renames the raw ``<pid>_<episode>_<round>.npz`` files to
``<tag>__<pid>_<episode>_<round>.npz`` so several arena subprocesses can
share one output directory.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

OBS_SIZE = 10944
MAX_OPTIONS = 64
CAND_SLOTS = 4
MISSING_MEAN = -9.0
REC_NAME = re.compile(r"^(\d+)_(\d+)_(\d+)\.npz$")
RESULT_VALUES = (-1, 0, 1)


def parse_rec_name(path: Path | str):
    """(pid, episode, round) from a recorder filename, or None."""
    match = REC_NAME.match(Path(path).name)
    if not match:
        return None
    return tuple(int(x) for x in match.groups())


def _scalar(value):
    arr = np.asarray(value)
    if arr.shape == ():
        return arr.item()
    return arr.reshape(-1)[0]


def _as_str(z, key: str) -> str:
    if key not in z.files:
        return ""
    value = _scalar(z[key])
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def load_game(path: Path | str) -> dict:
    """Load and validate one game file. Raises ValueError when malformed."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        required = ("rows", "action", "value", "kind", "cands",
                    "cand_mean", "overrode", "result")
        missing = [k for k in required if k not in z.files]
        if missing:
            raise ValueError(f"{path}: missing fields {missing}")
        rows = np.asarray(z["rows"])
        if rows.ndim != 2 or rows.shape[1] != OBS_SIZE:
            raise ValueError(f"{path}: rows shape {rows.shape}, "
                             f"expected (N, {OBS_SIZE})")
        n = rows.shape[0]
        action = np.asarray(z["action"], dtype=np.int16).reshape(-1)
        value = np.asarray(z["value"], dtype=np.float32).reshape(-1)
        kind = np.asarray(z["kind"], dtype=np.int8).reshape(-1)
        cands = np.asarray(z["cands"], dtype=np.int16)
        cand_mean = np.asarray(z["cand_mean"], dtype=np.float32)
        overrode = np.asarray(z["overrode"], dtype=np.int8).reshape(-1)
        result = int(_scalar(z["result"]))
        deck = _as_str(z, "deck")
        opp_deck = _as_str(z, "opp_deck")
    if cands.size == 0:
        cands = np.full((n, CAND_SLOTS), -1, dtype=np.int16)
    if cand_mean.size == 0:
        cand_mean = np.full((n, CAND_SLOTS), MISSING_MEAN, dtype=np.float32)
    cands = cands.reshape(n, CAND_SLOTS)
    cand_mean = cand_mean.reshape(n, CAND_SLOTS)
    for name, arr in (("action", action), ("value", value), ("kind", kind),
                      ("overrode", overrode)):
        if arr.shape[0] != n:
            raise ValueError(f"{path}: {name} length {arr.shape[0]} != {n}")
    if kind.min(initial=0) < 0 or kind.max(initial=0) > 1:
        raise ValueError(f"{path}: kind must be 0/1")
    if action.size and (int(action.min()) < 0
                        or int(action.max()) >= MAX_OPTIONS):
        raise ValueError(f"{path}: action outside 0..{MAX_OPTIONS - 1}")
    if result not in RESULT_VALUES:
        raise ValueError(f"{path}: result {result} not in {RESULT_VALUES}")
    return {
        "path": path,
        "rows": rows,
        "action": action,
        "value": value,
        "kind": kind,
        "cands": cands,
        "cand_mean": cand_mean,
        "overrode": overrode,
        "result": result,
        "deck": deck,
        "opp_deck": opp_deck,
    }


def save_game(path: Path | str, game: dict, result: int | None = None,
              opp_deck: str | None = None) -> None:
    """Write a game file (used by the collector after result patching)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    res = int(game["result"] if result is None else result)
    opp = game.get("opp_deck", "") if opp_deck is None else opp_deck
    np.savez_compressed(
        path,
        # preserve the recorder's dtype: fp16 for the current encoder,
        # fp32 if a future recorder has ids above the fp16-exact range
        rows=np.asarray(game["rows"]),
        action=np.asarray(game["action"], dtype=np.int16),
        value=np.asarray(game["value"], dtype=np.float32),
        kind=np.asarray(game["kind"], dtype=np.int8),
        cands=np.asarray(game["cands"], dtype=np.int16).reshape(-1,
                                                               CAND_SLOTS),
        cand_mean=np.asarray(game["cand_mean"], dtype=np.float32)
        .reshape(-1, CAND_SLOTS),
        overrode=np.asarray(game["overrode"], dtype=np.int8),
        result=np.int8(res),
        deck=np.array(game.get("deck", "")),
        opp_deck=np.array(opp),
    )


def arena_round_results(data: dict, seat: int) -> list[int]:
    """Flatten arena's per-round winners into +1/-1/0 for our seat.

    ``seat`` is our bot's index in the arena command (0 = bot0); arena's
    ``winner`` is also 0/1/2 in bot0/bot1/draw terms.
    """
    out = []
    for match in data.get("results") or []:
        for rnd in match.get("rounds") or []:
            winner = rnd.get("winner")
            if winner is None or int(winner) == 2:
                out.append(0)
            elif int(winner) == seat:
                out.append(1)
            else:
                out.append(-1)
    return out
