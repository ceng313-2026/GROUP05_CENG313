"""Task A tests: featurizer contract, mask sanity, torch/NumPy parity, speed.

Runs both under pytest and as a plain script::

    python kaggle/student/tests/test_task_a.py

The modules live next to each other in ``kaggle/student/``; ``kaggle`` itself is
a pip package here, so the student directory is put on ``sys.path`` directly
and the modules are imported flat.
"""

from __future__ import annotations

import os
import pickle
import sys
import tempfile
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_STUDENT = os.path.dirname(_HERE)
_ROOT = os.path.dirname(os.path.dirname(_STUDENT))
if _STUDENT not in sys.path:
    sys.path.insert(0, _STUDENT)

import featurizer as F  # noqa: E402

CAPS = [
    os.path.join(_ROOT, "experiments", "turn_search", "main_caps.pkl"),
    os.path.join(_ROOT, "experiments", "counter_search", "caps.pkl"),
]


def _load_obs():
    obs = []
    for path in CAPS:
        with open(path, "rb") as handle:
            obs.extend(pickle.load(handle))
    return obs


def _stop_ok(select):
    min_count = select.get("minCount") or 0
    max_count = select.get("maxCount") or 0
    return bool(0 >= min_count and (max_count > 1 or min_count == 0))


def _check_feat(feat):
    assert feat["g"].shape == (F.G_DIM,)
    assert feat["g"].dtype == np.float32
    assert np.isfinite(feat["g"]).all()

    assert feat["bags"].shape == (len(F.BAGS), F.BAG_LEN)
    assert feat["bags"].dtype == np.int32
    assert feat["bags"].min() >= 0 and feat["bags"].max() < F.VOCAB_CARDS

    assert feat["opt"].shape == (F.MAX_OPTIONS, F.O_DIM)
    assert feat["opt"].dtype == np.float32
    assert np.isfinite(feat["opt"]).all()

    for key in ("opt_card", "opt_target", "opt_attack"):
        assert feat[key].shape == (F.MAX_OPTIONS,)
        assert feat[key].dtype == np.int32
        assert feat[key].min() >= 0
    assert feat["opt_card"].max() < F.VOCAB_CARDS
    assert feat["opt_target"].max() < F.VOCAB_CARDS
    assert feat["opt_attack"].max() < F.VOCAB_ATTACKS

    assert feat["mask"].shape == (F.MAX_OPTIONS + 1,)
    assert feat["mask"].dtype == np.bool_
    assert isinstance(feat["n"], int)
    assert 0 <= feat["n"] <= F.MAX_OPTIONS


def test_featurize_caps():
    """Every captured observation featurizes with a sane mask."""
    obs_list = _load_obs()
    assert obs_list, "no observations loaded"

    n_with_options = 0
    for obs in obs_list:
        select = obs.get("select") or {}
        stop_ok = _stop_ok(select)
        feat = F.featurize(obs, [], stop_ok)
        _check_feat(feat)

        expected_n = min(len(select.get("option") or []), F.MAX_OPTIONS)
        assert feat["n"] == expected_n, "featurize fell back to empty features"
        n_with_options += 1 if expected_n else 0

        # Nothing picked: all real slots selectable, padding never selectable.
        assert feat["mask"][: feat["n"]].all()
        assert not feat["mask"][feat["n"] : F.MAX_OPTIONS].any()
        assert bool(feat["mask"][F.STOP_SLOT]) == stop_ok

        # Real options produce non-zero per-option features.
        if feat["n"]:
            assert feat["opt"][: feat["n"]].any()

        # A picked option is masked out.
        picked = F.featurize(obs, [0], stop_ok)
        _check_feat(picked)
        assert picked["n"] == feat["n"]
        assert not picked["mask"][0]
        if feat["n"] > 1:
            assert picked["mask"][1 : feat["n"]].all()
        assert np.array_equal(picked["opt"][1:], feat["opt"][1:])

    assert n_with_options == len(obs_list)


def test_featurize_odd_inputs():
    """Malformed observations must degrade to zeros, never raise."""
    strange = [
        {},
        {"select": None, "current": None},
        {"select": {"type": 99, "context": 999, "option": None}, "current": {}},
        {
            "select": {
                "type": 1,
                "context": 14,
                "minCount": 1,
                "maxCount": 2,
                "option": [
                    {"type": 3, "area": 5, "index": 99, "playerIndex": 7},
                    {"type": 8, "area": 2, "index": 0, "inPlayArea": 5, "inPlayIndex": 3},
                    {"type": 13, "attackId": 1755},
                    {"type": 7},
                    {"cardId": 1431},
                    {},
                    None,
                ],
            },
            "current": {"yourIndex": 1, "players": [None, None]},
        },
        {
            "select": {"option": [{"type": 0, "number": i} for i in range(100)]},
            "current": {"yourIndex": 0, "players": [{}, {}]},
        },
    ]
    for obs in strange:
        feat = F.featurize(obs, [0, 5, 999], True)
        _check_feat(feat)
        assert feat["mask"][F.STOP_SLOT]
        assert not feat["mask"][feat["n"] : F.MAX_OPTIONS].any()


def test_stack():
    obs_list = _load_obs()[:8]
    feats = [F.featurize(o, [], _stop_ok(o.get("select") or {})) for o in obs_list]
    batch = F.stack(feats)
    assert batch["g"].shape == (8, F.G_DIM)
    assert batch["bags"].shape == (8, len(F.BAGS), F.BAG_LEN)
    assert batch["opt"].shape == (8, F.MAX_OPTIONS, F.O_DIM)
    assert batch["mask"].shape == (8, F.MAX_OPTIONS + 1)
    assert batch["n"].shape == (8,) and batch["n"].dtype == np.int32
    assert batch["g"].dtype == np.float32 and batch["bags"].dtype == np.int32
    assert F.stack([])["g"].shape == (0, F.G_DIM)


def test_torch_numpy_parity():
    import torch

    import policy_net as PN
    import policy_np as PNP

    obs_list = _load_obs()
    feats = [F.featurize(o, [], _stop_ok(o.get("select") or {})) for o in obs_list]
    batch = F.stack(feats)

    torch.manual_seed(0)
    model = PN.StudentNet()
    model.eval()

    with torch.no_grad():
        logits_t, value_t = model(PN.to_torch(batch, "cpu"))
    logits_t = logits_t.numpy()
    value_t = value_t.numpy()
    assert logits_t.shape == (len(feats), F.MAX_OPTIONS + 1)
    assert value_t.shape == (len(feats),)
    assert np.isfinite(logits_t).all()

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "student.npz")
        PN.export_numpy(model, path)
        exported = PN.NumpyPolicy(path)  # re-exported from policy_net
        direct = PNP.NumpyPolicy(path)  # torch-free module

    value_ref = 1.0 / (1.0 + np.exp(-value_t))
    for row, feat in enumerate(feats):
        logits_np = exported.logits(feat)
        assert logits_np.shape == (F.MAX_OPTIONS + 1,)
        assert logits_np.dtype == np.float32

        mask = feat["mask"]
        assert np.allclose(logits_np[mask], logits_t[row][mask], atol=1e-4, rtol=1e-4)
        assert np.allclose(logits_np[~mask], -1e9)

        value_np = exported.value(feat)
        assert abs(value_np - value_ref[row]) < 1e-4
        assert 0.0 <= value_np <= 1.0

        assert np.allclose(direct.logits(feat), logits_np, atol=1e-6)

    # A partially built selection must be honoured by both implementations.
    feat = feats[0]
    n = feat["n"]
    assert n > 1
    with torch.no_grad():
        logits_t, _ = model(PN.to_torch(F.stack([F.featurize(obs_list[0], [0], True)]), "cpu"))
    assert logits_t.numpy()[0][0] == -1e9
    assert exported.logits(F.featurize(obs_list[0], [0], True))[0] == -1e9


def test_featurize_speed():
    obs_list = _load_obs()
    for obs in obs_list[:5]:  # warm up the lazy card tables
        F.featurize(obs, [], _stop_ok(obs.get("select") or {}))

    repeats = 3
    start = time.perf_counter()
    for _ in range(repeats):
        for obs in obs_list:
            F.featurize(obs, [], _stop_ok(obs.get("select") or {}))
    mean_ms = (time.perf_counter() - start) / (repeats * len(obs_list)) * 1000.0

    print(
        f"featurize: {mean_ms:.3f} ms/call "
        f"(mean over {repeats * len(obs_list)} calls, {len(obs_list)} obs)"
    )
    assert mean_ms < 2.0


if __name__ == "__main__":
    failures = 0
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and callable(func):
            started = time.perf_counter()
            try:
                func()
            except Exception:  # noqa: BLE001 - report and continue
                failures += 1
                print(f"FAIL {name} ({time.perf_counter() - started:.2f}s)")
                import traceback

                traceback.print_exc()
            else:
                print(f"PASS {name} ({time.perf_counter() - started:.2f}s)")
    if failures:
        print(f"{failures} test(s) failed")
        sys.exit(1)
    print("all tests passed")
