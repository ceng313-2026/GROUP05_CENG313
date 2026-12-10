"""Tests for the self-contained REINFORCE stage (CPU, no GPU).

Run with::

    .venv/bin/python -m pytest kaggle/student2/tests/test_rl.py -q

Real observations come from short random-agent games through
``tools/arena.py``; the tiny on-policy shard is generated on the built kit with
the model_r3 student, and every artefact is written under the scratch dir.
"""

from __future__ import annotations

import os
import random
import sys
import types
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_STUDENT = os.path.dirname(_HERE)
_ROOT = os.path.dirname(os.path.dirname(_STUDENT))
for _path in (
    _STUDENT,
    os.path.join(_ROOT, "vendor"),
    os.path.join(_ROOT, "tools"),
):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import batching as B  # noqa: E402
import featurizer as F  # noqa: E402
import rl  # noqa: E402
import tracker as tracker_mod  # noqa: E402
from arena import is_valid, load_deck, play_game, random_agent  # noqa: E402
from decide import forced_answer  # noqa: E402
from policy_np import NumpyPolicy  # noqa: E402

_KIT = Path(_ROOT) / "build" / "kaggle_kit2"
_MODEL = Path(_ROOT) / "experiments" / "student2_local" / "run" / "model_r3"
_SCRATCH = Path("/tmp/claude-1000/s/440252314861/scratchpad/rl_test")

_DECKS = {
    "student": load_deck(_KIT / "decks" / "student_dragapult.csv"),
    "alakazam": load_deck(_KIT / "decks" / "opp_alakazam.csv"),
}

_GAMES = (
    ("student", "alakazam", False, 101),
    ("student", "alakazam", True, 102),
)


def _snapshot(tracker):
    return types.SimpleNamespace(
        my_unseen=dict(tracker.my_unseen),
        my_prizes=None if tracker.my_prizes is None else dict(tracker.my_prizes),
        opp_hand=dict(tracker.opp_hand),
        my_last_attack=tracker.my_last_attack,
        opp_last_attack=tracker.opp_last_attack,
        my_supporter=tracker.my_supporter,
        opp_supporter=tracker.opp_supporter,
    )


class _RecordingAgent:
    """Random agent that snapshots the tracker at every observation of its seat."""

    def __init__(self, deck, seed):
        self.deck = list(deck)
        self.seed = seed
        self.reset()

    def reset(self):
        self.tracker = tracker_mod.Tracker(self.deck)
        self.inner = random_agent(random.Random(self.seed))
        self.records = []

    def __call__(self, obs):
        select = (obs or {}).get("select")
        current = (obs or {}).get("current")
        if not isinstance(select, dict) or not isinstance(current, dict):
            return self.inner(obs)
        self.tracker.update(obs)
        self.records.append({"obs": obs, "snapshot": _snapshot(self.tracker)})
        return self.inner(obs)


@pytest.fixture(scope="module")
def observations():
    if not (_KIT / "decks" / "student_dragapult.csv").is_file():
        pytest.skip(f"kit not found: {_KIT}")
    records = []
    old_debug = F._DEBUG
    F._DEBUG = True
    try:
        for name0, name1, reverse, seed in _GAMES:
            agent0 = _RecordingAgent(_DECKS[name0], seed)
            agent1 = _RecordingAgent(_DECKS[name1], seed + 50)
            play_game(
                agent0,
                agent1,
                _DECKS[name0],
                _DECKS[name1],
                reverse,
                max_steps=3000,
            )
            records.extend(agent0.records)
    finally:
        F._DEBUG = old_debug
    assert records, "no observations recorded"
    return records


@pytest.fixture(scope="module")
def policy():
    path = _MODEL / "student.npz"
    if not path.is_file():
        pytest.skip(f"model not found: {path}")
    return NumpyPolicy(path)


@pytest.fixture(scope="module")
def tiny_shard():
    if not _KIT.is_dir() or not (_MODEL / "student.npz").is_file():
        pytest.skip("kit or model_r3 missing")
    out_dir = _SCRATCH / "tiny"
    out_dir.mkdir(parents=True, exist_ok=True)
    shard = out_dir / "shard.npz"
    stats = rl.generate_rl(
        shard,
        kit=_KIT,
        student_npz=_MODEL / "student.npz",
        games=4,
        temp=1.0,
        workers=2,
        seed=2024,
    )
    assert stats["errors"] == 0, stats
    assert stats["games"] >= 1, stats
    assert stats["samples"] > 0, stats
    assert shard.is_file() and shard.stat().st_size > 0
    return shard


# ---------------------------------------------------------------------------
# decide_record
# ---------------------------------------------------------------------------


def test_decide_record_legal(observations, policy):
    step = max(1, len(observations) // 60)
    sample = observations[::step]
    rng = random.Random(7)
    recorded = 0
    for record in sample:
        select = record["obs"]["select"]
        answer, steps = rl.decide_record(
            policy, record["obs"], record["snapshot"], temp=1.0, rng=rng
        )
        assert is_valid(answer, select), (answer, select["minCount"], select["maxCount"])
        forced = forced_answer(select)
        if forced is not None or len(select.get("option") or []) < 2:
            assert steps == [], (forced, len(select.get("option") or []))
        for feat, slot in steps:
            assert isinstance(slot, int)
            assert 0 <= slot < len(feat["mask"])
            assert bool(feat["mask"][slot]), "recorded slot is illegal in its feat mask"
            recorded += 1

    assert recorded > 0
    # Argmax mode is legal too, and a missing select is an empty answer.
    record = sample[0]
    answer, _steps = rl.decide_record(
        policy, record["obs"], record["snapshot"], temp=0.0, rng=rng
    )
    assert is_valid(answer, record["obs"]["select"])
    assert rl.decide_record(policy, {"select": None}, record["snapshot"]) == ([], [])


# ---------------------------------------------------------------------------
# One-hot targets and the flat shard layout
# ---------------------------------------------------------------------------


def test_one_hot_targets_pack(observations, policy):
    feats = []
    targets = []
    rng = random.Random(11)
    for record in observations:
        _, steps = rl.decide_record(
            policy, record["obs"], record["snapshot"], temp=1.0, rng=rng
        )
        for feat, slot in steps[:4]:
            target = np.zeros(len(feat["mask"]), np.float32)
            target[slot] = 1.0
            feats.append(feat)
            targets.append(target)
        if len(feats) >= 24:
            break
    assert feats

    # Make sure the STOP slot is exercised: it must land in the last column.
    stop_feat = next((feat for feat in feats if bool(feat["mask"][-1])), None)
    assert stop_feat is not None
    stop_target = np.zeros(len(stop_feat["mask"]), np.float32)
    stop_target[-1] = 1.0
    feats.append(stop_feat)
    targets.append(stop_target)

    packed = F.pack(feats, targets)
    assert packed["op_target"].dtype == np.float32
    assert packed["stop_target"].shape == (len(feats),)

    path = _SCRATCH / "onehot" / "shard.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(packed)
    payload["won"] = np.zeros(len(feats), np.int8)
    payload["game"] = np.arange(len(feats), dtype=np.int32)
    with open(path, "wb") as handle:
        np.savez(handle, **payload)

    data = B.FlatData([path], "cpu")
    assert len(data) == len(feats)
    batch = data.batch(np.arange(len(feats)))
    sums = batch["target"].sum(dim=-1).cpu().numpy()
    assert np.allclose(sums, 1.0), sums

    stop_col = batch["target"].shape[1] - 1
    assert float(batch["target"][-1, stop_col]) == 1.0
    assert bool(batch["mask"][-1, stop_col])

    # The generated shard has the same layout and unit-mass targets.
    generated = _SCRATCH / "tiny" / "shard.npz"
    if generated.is_file():
        tiny = B.FlatData([generated], "cpu")
        assert len(tiny) > 0
        tiny_batch = tiny.batch(np.arange(len(tiny)))
        assert np.allclose(tiny_batch["target"].sum(dim=-1).cpu().numpy(), 1.0)


# ---------------------------------------------------------------------------
# REINFORCE training smoke (CPU, lr=0 keeps init == ref)
# ---------------------------------------------------------------------------


def test_rl_train_cpu_lr_zero(tiny_shard):
    out_dir = _SCRATCH / "tiny" / "model"
    metrics = rl.rl_train(
        [tiny_shard],
        out_dir,
        init_pt=_MODEL / "student.pt",
        ref_pt=_MODEL / "student.pt",
        epochs=1,
        batch=64,
        lr=0.0,
        kl_coef=0.1,
        value_weight=0.25,
        adv_clip=1.0,
        device="cpu",
        seed=0,
    )
    for name in ("student.pt", "student.npz", "metrics.json"):
        assert (out_dir / name).is_file(), name

    history = metrics["history"]
    assert len(history) == 1
    row = history[0]
    for key in ("loss", "pg", "kl", "value", "mean_adv", "mean_abs_adv", "entropy"):
        assert np.isfinite(row[key]), (key, row[key])
    # init == ref and lr == 0: the policy cannot move, so the KL is zero.
    assert abs(row["kl"]) < 1e-5, row["kl"]
    assert row["mean_abs_adv"] >= 0.0

    import torch

    before = torch.load(_MODEL / "student.pt", map_location="cpu")
    after = torch.load(out_dir / "student.pt", map_location="cpu")
    assert before["ctor"] == after["ctor"]
    for key, value in before["state_dict"].items():
        assert torch.equal(
            value.float(), after["state_dict"][key].float()
        ), f"parameter changed at lr=0: {key}"
