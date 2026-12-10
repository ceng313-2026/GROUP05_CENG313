"""Student v2 pipeline tests: label layout, split, shard format, bundle.

Fast by default (no engine, no teacher bundle); the end-to-end datagen/train
smoke is opt-in::

    STUDENT2_SLOW=1 STUDENT2_KIT=build/kaggle_kit2 \
        python kaggle/student2/tests/test_pipeline.py

Also runs under pytest.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_STUDENT = os.path.dirname(_HERE)
_ROOT = os.path.dirname(os.path.dirname(_STUDENT))
for _path in (_STUDENT, os.path.join(_ROOT, "tools"), os.path.join(_ROOT, "vendor")):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _skip(reason: str) -> bool:
    if os.environ.get("PYTEST_CURRENT_TEST"):
        import pytest

        pytest.skip(reason)
    print(f"  skip: {reason}")
    return True


def _minimal_obs(options: int = 4, min_count: int = 1, max_count: int = 1,
                 context: int = 0, types=None):
    option = [{"type": 7, "cardId": 100 + i} for i in range(options)]
    if types is not None:
        for index, value in types.items():
            option[index]["type"] = value
    return {
        "current": {
            "yourIndex": 0,
            "players": [
                {"hand": [], "discard": [], "prize": [], "bench": [], "active": []},
                {"hand": [], "discard": [], "prize": [], "bench": [], "active": []},
            ],
            "turn": 1,
            "round": 1,
            "result": -1,
        },
        "select": {
            "type": 2,
            "context": context,
            "minCount": min_count,
            "maxCount": max_count,
            "option": option,
        },
        "logs": [],
    }


# ---------------------------------------------------------------------------
# Teacher target layout (no model files needed)
# ---------------------------------------------------------------------------

def test_teacher_target_layout():
    from ppo_agents import STUDENT_SLOTS, STUDENT_STOP_SLOT, _teacher_target_probs

    assert STUDENT_SLOTS == 65 and STUDENT_STOP_SLOT == 64
    logits = np.full(64, -20.0, np.float32)
    logits[2] = 10.0
    probs = _teacher_target_probs(logits, picked=[], stop_ok=True, n_options=5)
    assert probs.shape == (65,) and probs.dtype == np.float32
    assert abs(float(probs.sum()) - 1.0) < 1e-5
    assert int(np.argmax(probs)) == 2
    assert probs[64] < 1e-6

    logits[:] = -20.0
    logits[63] = 10.0
    probs = _teacher_target_probs(logits, picked=[], stop_ok=True, n_options=5)
    assert int(np.argmax(probs)) == 64
    assert abs(float(probs.sum()) - 1.0) < 1e-5

    probs = _teacher_target_probs(logits, picked=[], stop_ok=False, n_options=5)
    assert abs(float(probs.sum()) - 1.0) < 1e-5 and probs[64] == 0.0
    probs = _teacher_target_probs(
        logits, picked=[0, 1, 2, 3], stop_ok=False, n_options=5
    )
    assert abs(float(probs[4]) - 1.0) < 1e-5


# ---------------------------------------------------------------------------
# Validation split
# ---------------------------------------------------------------------------

def test_validation_mask_stable():
    try:
        from train import validation_mask
    except Exception as exc:  # noqa: BLE001 - model files not written yet
        return _skip(f"train imports unavailable: {exc}")
    game = np.repeat(np.arange(2000, dtype=np.int32), 3)
    first = validation_mask(game)
    second = validation_mask(game)
    assert np.array_equal(first, second)
    val_games = set(np.unique(game[first]).tolist())
    train_games = set(np.unique(game[~first]).tolist())
    assert not (val_games & train_games)
    # ~5% of games, and every sample of a game shares the decision.
    assert 0.01 <= len(val_games) / 2000 <= 0.12
    for game_id in val_games:
        assert first[game == game_id].all()


# ---------------------------------------------------------------------------
# Shard format
# ---------------------------------------------------------------------------

def test_featurizer_pack_and_flatdata():
    try:
        import featurizer as F
        import batching
    except Exception as exc:  # noqa: BLE001 - model files not written yet
        return _skip(f"featurizer/batching unavailable: {exc}")
    from tracker import Tracker

    tracker = Tracker([100 + i for i in range(60)])
    feats, targets = [], []
    for options in (2, 4):
        obs = _minimal_obs(options=options)
        tracker.update(obs)
        feat = F.featurize(obs, [], True, tracker)
        assert feat["g"].dtype == np.float32 and feat["g"].shape == (F.G_DIM,)
        assert feat["ctx"].shape == (8,)
        assert feat["op_i"].shape == (options, 6)
        assert feat["op_f"].shape == (options, F.OP_F)
        assert feat["mask"].shape == (options + 1,) and feat["mask"].dtype == bool
        probs = np.zeros(65, np.float32)
        probs[:options] = 0.5 / options
        probs[-1] = 0.5
        target = F.class_target(feat, probs)
        assert target.shape == (options + 1,)
        assert abs(float(target.sum()) - 1.0) < 1e-4
        feats.append(feat)
        targets.append(target)

    packed = F.pack(feats, targets)
    for key in ("n_pk", "n_cd", "n_op", "g", "ctx", "pk_i", "pk_f", "cd_i",
                "op_i", "op_f", "op_mask", "op_target", "stop_ok",
                "stop_target"):
        assert key in packed, key
    assert packed["n_op"].shape == (2,)
    assert packed["stop_target"].shape == (2,)

    import torch

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "shard.npz")
        payload = dict(packed)
        payload["won"] = np.array([1, 0], np.int8)
        payload["game"] = np.array([7, 7], np.int32)
        payload["beta"] = np.float32(1.0)
        with open(path, "wb") as handle:
            np.savez_compressed(handle, **payload)
        data = batching.FlatData([path], "cpu")
        assert len(data) == 2
        assert list(np.asarray(data.game)) == [7, 7]
        assert list(np.asarray(data.won)) == [1, 0]
        batch = data.batch(np.array([0, 1]))
        n_max = max(2, 4)
        assert batch["mask"].shape == (2, n_max + 1)
        assert batch["target"].shape == (2, n_max + 1)
        assert torch.is_tensor(batch["mask"])
        # STOP stays the last column after padding.
        assert bool(batch["mask"][:, -1].any())
        batch0 = data.batch(np.array([0]))
        assert batch0["target"].shape == (1, 3)  # 2 options + STOP


# ---------------------------------------------------------------------------
# Bundle layout
# ---------------------------------------------------------------------------

REQUIRED_BUNDLE = ("student.npz", "cards.npz", "tracker.py", "featurizer.py",
                   "policy_np.py", "decide.py", "main.py", "deck.csv",
                   "README.txt")


def test_bundle_layout():
    bundle = os.environ.get("STUDENT2_FINAL")
    if not bundle:
        return _skip("STUDENT2_FINAL is not set")
    missing = [name for name in REQUIRED_BUNDLE
               if not os.path.isfile(os.path.join(bundle, name))]
    assert not missing, missing
    with open(os.path.join(bundle, "deck.csv"), encoding="utf-8") as handle:
        assert len([line for line in handle if line.strip()]) == 60
    with open(os.path.join(bundle, "README.txt"), encoding="utf-8") as handle:
        assert "Candidate:" in handle.read()


# ---------------------------------------------------------------------------
# Opt-in end-to-end smoke
# ---------------------------------------------------------------------------

def test_datagen_train_smoke():
    if os.environ.get("STUDENT2_SLOW") != "1":
        return _skip("set STUDENT2_SLOW=1 (and STUDENT2_KIT) for the slow test")
    kit = os.environ.get("STUDENT2_KIT")
    if not kit:
        return _skip("STUDENT2_KIT is not set")
    sys.path.insert(0, os.path.join(kit, "student"))
    from datagen import generate
    from evaluate import evaluate
    from train import train

    decks = os.path.join(kit, "decks")
    opponents = {name: os.path.join(decks, f"opp_{name}.csv")
                 for name in ("alakazam", "dragapult")}
    student_deck = os.path.join(decks, "student_dragapult.csv")
    with tempfile.TemporaryDirectory() as tmp:
        shard = os.path.join(tmp, "shard.npz")
        datagen = generate(
            shard, teacher_dir=os.path.join(kit, "teacher"),
            my_deck=student_deck, opp_decks=opponents, games=2, beta=1.0,
            workers=1, seed=0)
        assert datagen["games"] == 2 and os.path.getsize(shard) > 0
        metrics = train([shard], os.path.join(tmp, "model"), epochs=1,
                        batch=64, device="cpu", seed=0, d=48, layers=1)
        assert metrics["samples"] > 0 and "val_kl" in metrics
        report = evaluate(
            os.path.join(tmp, "model", "student.npz"),
            teacher_dir=os.path.join(kit, "teacher"), my_deck=student_deck,
            opp_decks={"alakazam": opponents["alakazam"]}, matches=1,
            workers=1)
        assert report["student"]["overall"]["n"] == 1
        with open(os.path.join(tmp, "report.json"), "w") as handle:
            json.dump(report, handle)


def main():
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} tests ran")


if __name__ == "__main__":
    main()
