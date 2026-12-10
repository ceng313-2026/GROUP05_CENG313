"""Model-side tests for student v2.

Run with::

    .venv/bin/python -m pytest kaggle/student2/tests/test_model.py -q

Every test that needs real data plays short games with random agents through
``tools/arena.py`` (two different decks, both seats) once per module run.
"""

from __future__ import annotations

import os
import random
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_STUDENT = os.path.dirname(_HERE)
_ROOT = os.path.dirname(os.path.dirname(_STUDENT))
for _path in (_STUDENT, os.path.join(_ROOT, "vendor"), os.path.join(_ROOT, "tools")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import featurizer as F  # noqa: E402
import tracker as tracker_mod  # noqa: E402
import batching as B  # noqa: E402
from arena import is_valid, load_deck, play_game, random_agent  # noqa: E402
from policy_net import StudentNet, export_numpy  # noqa: E402
from policy_np import NumpyPolicy  # noqa: E402
from decide import decide, forced_answer  # noqa: E402

_DECKS = {
    "mega_abomasnow": load_deck(Path(_ROOT) / "decks" / "mega_abomasnow.csv"),
    "pikachu_ex": load_deck(Path(_ROOT) / "decks" / "pikachu_ex.csv"),
}

_GAMES = [
    ("mega_abomasnow", "pikachu_ex", False, 11),
    ("mega_abomasnow", "pikachu_ex", True, 12),
    ("pikachu_ex", "mega_abomasnow", False, 13),
    ("pikachu_ex", "mega_abomasnow", True, 14),
    ("mega_abomasnow", "pikachu_ex", False, 15),
]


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
    """Random agent that tracks and featurizes every observation of its seat."""

    def __init__(self, deck, seed):
        self.deck = list(deck)
        self.seed = seed
        self.reset()

    def reset(self):
        self.tracker = tracker_mod.Tracker(self.deck)
        self.inner = random_agent(random.Random(self.seed))
        self.records = []
        self.errors = []

    def __call__(self, obs):
        select = obs.get("select")
        current = obs.get("current")
        if not isinstance(select, dict) or not isinstance(current, dict):
            return self.inner(obs)
        try:
            self.tracker.update(obs)
            min_count = int(select.get("minCount", 0) or 0)
            max_count = int(select.get("maxCount", 0) or 0)
            stop_ok = bool(0 >= min_count and (max_count > 1 or min_count == 0))
            feat = F.featurize(obs, [], stop_ok, self.tracker)
            me = current["players"][int(current["yourIndex"])]
            face_down = sum(1 for card in me.get("prize") or [] if not isinstance(card, dict))
            main_phase = int(select.get("type", -1)) == 0 and int(select.get("context", -1)) == 0
            self.records.append(
                {
                    "obs": obs,
                    "feat": feat,
                    "stop_ok": stop_ok,
                    "snapshot": _snapshot(self.tracker),
                    "main": main_phase,
                    "unseen_ok": (
                        sum(self.tracker.my_unseen.values())
                        == int(me.get("deckCount", 0)) + face_down
                    ),
                }
            )
        except Exception as exc:  # noqa: BLE001 - the test wants to see this
            self.errors.append(exc)
            raise
        return self.inner(obs)


def _collect():
    games = []
    errors = []
    old_debug = F._DEBUG
    F._DEBUG = True
    try:
        for name0, name1, reverse, seed in _GAMES:
            agent0 = _RecordingAgent(_DECKS[name0], seed)
            agent1 = _RecordingAgent(_DECKS[name1], seed + 100)
            result = play_game(
                agent0, agent1, _DECKS[name0], _DECKS[name1], reverse, max_steps=3000
            )
            errors.extend(agent0.errors)
            errors.extend(agent1.errors)
            games.append({"result": result, "agents": (agent0, agent1)})
    finally:
        F._DEBUG = old_debug
    return {"games": games, "errors": errors}


@pytest.fixture(scope="module")
def collected():
    return _collect()


@pytest.fixture(scope="module")
def records(collected):
    out = []
    for game in collected["games"]:
        for agent in game["agents"]:
            out.extend(agent.records)
    return out


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    import torch

    torch.manual_seed(0)
    net = StudentNet().eval()
    path = str(tmp_path_factory.mktemp("weights") / "student.npz")
    export_numpy(net, path)
    return {"net": net, "path": path, "policy": NumpyPolicy(path), "torch": torch}


def _check_feat(feat):
    assert feat["g"].shape == (F.G_DIM,)
    assert feat["g"].dtype == np.float32
    assert np.isfinite(feat["g"]).all()

    assert feat["ctx"].shape == (F.CTX_DIM,)
    assert feat["ctx"].dtype == np.int16
    assert (feat["ctx"] >= 0).all()
    assert feat["ctx"][0] < F.N_SELECT_TYPES
    assert feat["ctx"][1] < F.N_SELECT_CONTEXTS
    assert feat["ctx"][2] < F.VOCAB_CARDS
    assert feat["ctx"][3] < F.VOCAB_CARDS
    assert feat["ctx"][4] < F.VOCAB_CARDS
    assert feat["ctx"][5] < F.VOCAB_ATTACKS
    assert feat["ctx"][6] < F.VOCAB_ATTACKS
    assert feat["ctx"][7] < F.VOCAB_CARDS

    pk_count = feat["pk_i"].shape[0]
    assert 0 <= pk_count <= F.MAX_PK
    assert feat["pk_i"].shape == (pk_count, 4)
    assert feat["pk_i"].dtype == np.int16
    assert feat["pk_f"].shape == (pk_count, F.PK_F)
    assert feat["pk_f"].dtype == np.float32
    assert np.isfinite(feat["pk_f"]).all()
    assert (feat["pk_i"][:, 0] >= 0).all() and (feat["pk_i"][:, 0] < F.VOCAB_CARDS).all()
    assert (feat["pk_i"][:, 1] >= 0).all() and (feat["pk_i"][:, 1] <= 4).all()

    cd_count = feat["cd_i"].shape[0]
    assert 0 <= cd_count <= F.MAX_CD
    assert feat["cd_i"].shape == (cd_count, 3)
    assert feat["cd_i"].dtype == np.int16
    assert (feat["cd_i"] >= 0).all()
    assert (feat["cd_i"][:, 0] < F.VOCAB_CARDS).all()
    assert (feat["cd_i"][:, 1] >= 5).all() and (feat["cd_i"][:, 1] <= 12).all()

    n_options = feat["op_i"].shape[0]
    assert 0 <= n_options <= F.MAX_OPTIONS
    assert feat["op_i"].shape == (n_options, 6)
    assert feat["op_i"].dtype == np.int16
    assert feat["op_f"].shape == (n_options, F.OP_F)
    assert feat["op_f"].dtype == np.float32
    assert np.isfinite(feat["op_f"]).all()
    assert (feat["op_i"][:, 0] >= 0).all() and (feat["op_i"][:, 0] < F.N_OPTION_TYPES).all()
    assert (feat["op_i"][:, 1] >= 0).all() and (feat["op_i"][:, 1] < F.VOCAB_CARDS).all()

    assert feat["mask"].shape == (n_options + 1,)
    assert feat["mask"].dtype == np.bool_

    token_count = pk_count + cd_count
    ptrs = np.concatenate([feat["op_i"][:, 3], feat["op_i"][:, 4]])
    assert ptrs.min() >= 0
    assert ptrs.max() <= token_count

    if n_options:
        rep = feat["op_i"][:, 5].astype(np.int64)
        assert (rep >= 0).all() and (rep < n_options).all()
        assert (rep <= np.arange(n_options)).all()
        assert np.array_equal(feat["mask"][:n_options], rep == np.arange(n_options))
        for index in range(n_options):
            assert rep[rep[index]] == rep[index]
    assert feat["mask"].any()


def test_featurize_real_games(collected, records):
    assert collected["errors"] == []
    assert records, "no observations recorded"
    for game in collected["games"]:
        assert game["result"]["error"] is None, game["result"]["error"]
        assert game["result"]["winner"] is not None
    for record in records:
        _check_feat(record["feat"])
    n_main = sum(1 for record in records if record["main"])
    n_ok = sum(1 for record in records if record["main"] and record["unseen_ok"])
    ratio = n_ok / max(1, n_main)
    print(f"tracker unseen ratio on main phase: {ratio:.4f} ({n_ok}/{n_main})")
    assert n_main > 50
    assert ratio >= 0.99


def test_rep_merging(records):
    # Duplicating an identical option must merge it onto the representative.
    sample = next(
        record
        for record in records
        if 1 < len(record["obs"]["select"]["option"]) < F.MAX_OPTIONS
        and record["obs"]["select"]["type"] != 9  # keep YES/NO out of it
    )
    obs = sample["obs"]
    select = obs["select"]
    duplicated = dict(select)
    duplicated["option"] = list(select["option"]) + [dict(select["option"][0])]
    obs2 = dict(obs)
    obs2["select"] = duplicated
    feat = F.featurize(obs2, [], sample["stop_ok"], sample["snapshot"])
    n = len(duplicated["option"])
    last = n - 1
    assert feat["op_i"].shape[0] == n
    assert feat["op_i"][last, 5] == 0
    assert not feat["mask"][last]
    assert feat["mask"][0]

    # Picking the representative promotes a not-yet-picked duplicate to
    # representative (the duplicate may also coincide with other options).
    feat_picked = F.featurize(obs2, [0], sample["stop_ok"], sample["snapshot"])
    representative = int(feat_picked["op_i"][last, 5])
    assert representative != 0
    assert feat_picked["op_i"][representative, 5] == representative
    assert feat_picked["mask"][representative]
    assert not feat_picked["mask"][0]

    # ATTACH/EVOLVE options on different Pokemon never merge.
    split = next(
        (
            record
            for record in records
            if (
                lambda opts: any(
                    int(a.get("type", -1)) in (8, 9)
                    and int(b.get("type", -1)) in (8, 9)
                    and int(a.get("cardId", 0)) == int(b.get("cardId", 0))
                    and (
                        int(a.get("inPlayArea", 0)),
                        int(a.get("inPlayIndex", 0)),
                    )
                    != (
                        int(b.get("inPlayArea", 0)),
                        int(b.get("inPlayIndex", 0)),
                    )
                    for i, a in enumerate(opts)
                    for b in opts[i + 1 :]
                )
            )(record["obs"]["select"]["option"])
        ),
        None,
    )
    if split is not None:
        feat = split["feat"]
        options = split["obs"]["select"]["option"]
        for i, a in enumerate(options):
            for j, b in enumerate(options):
                if i >= j or int(a.get("type", -1)) not in (8, 9):
                    continue
                if int(b.get("type", -1)) not in (8, 9) or int(a.get("cardId", 0)) != int(
                    b.get("cardId", 0)
                ):
                    continue
                key_a = (a.get("inPlayArea"), a.get("inPlayIndex"))
                key_b = (b.get("inPlayArea"), b.get("inPlayIndex"))
                if key_a != key_b:
                    assert feat["op_i"][i, 5] != feat["op_i"][j, 5]


def test_pack_concat_flatdata(records, tmp_path):
    feats = [record["feat"] for record in records[:40]]
    rng = np.random.default_rng(0)
    targets = [F.class_target(feat, rng.random(65)) for feat in feats]

    packed = F.pack(feats, targets)
    for key in (
        "n_pk",
        "n_cd",
        "n_op",
        "g",
        "ctx",
        "pk_i",
        "pk_f",
        "cd_i",
        "op_i",
        "op_f",
        "op_mask",
        "op_target",
        "stop_ok",
        "stop_target",
    ):
        assert key in packed
    assert packed["g"].dtype == np.float16
    assert packed["pk_f"].dtype == np.float16
    assert packed["op_f"].dtype == np.float16
    assert packed["op_target"].dtype == np.float32
    assert packed["stop_target"].shape == (len(feats),)

    half = len(feats) // 2
    merged = F.concat([F.pack(feats[:half], targets[:half]), F.pack(feats[half:], targets[half:])])
    for key in packed:
        assert np.array_equal(np.asarray(merged[key]), np.asarray(packed[key])), key

    empty = F.pack([], None)
    assert empty["g"].shape == (0, F.G_DIM)
    assert empty["op_target"].shape == (0,)
    assert F.concat([])["g"].shape == (0, F.G_DIM)

    shard = tmp_path / "shard.npz"
    with open(shard, "wb") as handle:
        np.savez(
            handle,
            won=np.array([index % 2 for index in range(len(feats))], np.int8),
            game=np.arange(len(feats), dtype=np.int32),
            beta=np.float32(0.3),
            **packed,
        )
    data = B.FlatData([shard], "cpu")
    assert len(data) == len(feats)
    assert np.array_equal(data.won, np.array([index % 2 for index in range(len(feats))], np.float32))
    assert np.array_equal(data.game, np.arange(len(feats), dtype=np.int32))

    index = list(range(min(12, len(feats))))
    flat = data.batch(index)
    collated = B.collate([feats[i] for i in index])
    for key in ("g", "ctx", "pk_i", "pk_f", "pk_mask", "cd_i", "cd_mask", "op_i", "op_f", "mask"):
        assert flat[key].shape == collated[key].shape, key
        left = flat[key].cpu().numpy()
        right = collated[key].cpu().numpy()
        if left.dtype == bool or np.issubdtype(left.dtype, np.integer):
            assert np.array_equal(left, right), key
        else:
            assert np.allclose(left, right, atol=3e-3), (key, float(np.abs(left - right).max()))
    assert "target" in flat
    assert "won" in flat
    # Targets keep the shard's N + 1 layout, STOP last.
    stop_col = flat["mask"].shape[1] - 1
    assert np.array_equal(flat["mask"][:, stop_col].cpu().numpy(), packed["stop_ok"][index])
    assert np.allclose(flat["target"][:, stop_col].cpu().numpy(), packed["stop_target"][index])

    # Pointers stay inside the padded token block.
    pk_max = int(packed["n_pk"][index].max())
    cd_max = int(packed["n_cd"][index].max())
    ptrs = np.concatenate(
        [flat["op_i"][:, :, 3].cpu().numpy().ravel(), flat["op_i"][:, :, 4].cpu().numpy().ravel()]
    )
    assert ptrs.max() <= pk_max + cd_max


def test_batch_parity(records, model):
    feats = [record["feat"] for record in records[:12]]
    net = model["net"]
    torch = model["torch"]
    with torch.no_grad():
        batch_logits, batch_values = net(B.collate(feats))
        for position, feat in enumerate(feats):
            single_logits, single_values = net(B.collate([feat]))
            n_options = len(feat["op_i"])
            stop_column = batch_logits.shape[1] - 1
            assert np.allclose(
                batch_logits[position, :n_options].numpy(),
                single_logits[0, :n_options].numpy(),
                atol=1e-4,
            )
            assert abs(
                float(batch_logits[position, stop_column]) - float(single_logits[0, n_options])
            ) < 1e-4
            assert abs(float(batch_values[position]) - float(single_values[0])) < 1e-4
            assert np.all(np.asarray(batch_logits[position, n_options:stop_column]) <= -1e9)


def test_torch_numpy_parity(records, model):
    policy = model["policy"]
    net = model["net"]
    torch = model["torch"]
    feats = [record["feat"] for record in records[:: max(1, len(records) // 16)][:16]]
    with torch.no_grad():
        torch_logits, torch_values = net(B.collate(feats))
    for position, feat in enumerate(feats):
        logits = policy.logits(feat)
        n_options = len(feat["op_i"])
        assert logits.shape == (n_options + 1,)
        assert logits.dtype == np.float32
        stop_column = torch_logits.shape[1] - 1
        reference = np.concatenate(
            [
                torch_logits[position, :n_options].numpy(),
                torch_logits[position, stop_column : stop_column + 1].numpy(),
            ]
        )
        assert np.abs(logits - reference).max() < 1e-3
        assert abs(policy.value(feat) - float(torch.sigmoid(torch_values[position]))) < 1e-3


def test_class_target(records):
    rng = np.random.default_rng(1)
    for record in records[:20]:
        feat = record["feat"]
        probs = rng.random(65).astype(np.float32)
        target = F.class_target(feat, probs)
        n_options = len(feat["op_i"])
        assert target.shape == (n_options + 1,)
        assert target.dtype == np.float32
        assert abs(float(target.sum()) - 1.0) < 1e-5
        if n_options:
            rep = feat["op_i"][:, 5].astype(np.int64)
            unique = len(set(rep.tolist()))
            assert np.count_nonzero(target[:n_options]) <= unique


def test_numpy_timing(records, model):
    policy = model["policy"]
    feats = [record["feat"] for record in records[:20]]
    for feat in feats[:3]:
        policy.logits(feat)
    start = time.perf_counter()
    runs = 25
    for index in range(runs):
        policy.logits(feats[index % len(feats)])
    elapsed = (time.perf_counter() - start) / runs * 1000.0
    print(f"numpy forward: {elapsed:.3f} ms/decision")
    assert elapsed < 10.0


def test_decide_always_legal(records, model):
    policy = model["policy"]
    # Spread the sample across the whole run.
    step = max(1, len(records) // 80)
    sample = records[::step][:100]
    checked_first = 0
    for record in sample:
        obs = record["obs"]
        select = obs["select"]
        answer = decide(policy, obs, record["snapshot"])
        assert is_valid(answer, select), (answer, select["minCount"], select["maxCount"])
        forced = forced_answer(select)
        if int(select.get("context", -1)) == 41:
            checked_first += 1
            option = select["option"][answer[0]]
            assert option.get("type") == 1
        elif forced is not None:
            assert answer == forced
    assert checked_first > 0
    assert decide(policy, {"select": None}, records[0]["snapshot"]) == []
    assert decide(policy, {}, records[0]["snapshot"]) == []


def test_tracker_robustness(records):
    deck = _DECKS["mega_abomasnow"]
    tracker = tracker_mod.Tracker(deck)
    for bad in (None, {}, {"select": None}, {"select": {}, "current": {}}):
        tracker.update(bad)
    assert sum(tracker.my_unseen.values()) == len(deck)

    record = next(
        record
        for record in records
        if record["main"] and int(record["obs"]["current"]["turn"]) >= 3
    )
    obs = record["obs"]
    tracker = tracker_mod.Tracker(deck)
    tracker.update(obs)

    # Turn going backwards resets the tracker (the same update then rebuilds
    # the visible-card view from the new observation).
    backwards = dict(obs)
    backwards["current"] = dict(obs["current"])
    backwards["current"]["turn"] = max(1, int(obs["current"]["turn"]) - 2)
    tracker.my_last_attack = 999
    tracker.opp_supporter = 999
    tracker.my_prizes = {721: 1}
    tracker.update(backwards)
    assert tracker.my_last_attack != 999
    assert tracker.opp_supporter != 999
    assert tracker.my_prizes != {721: 1}
    fresh = tracker_mod.Tracker(deck)
    fresh.update(backwards)
    assert tracker.my_unseen == fresh.my_unseen

    # A round change also resets.
    tracker.update(obs)
    round_obs = dict(obs)
    round_obs["current"] = dict(obs["current"])
    round_obs["current"]["round"] = 1
    tracker.update(round_obs)
    round_obs2 = dict(round_obs)
    round_obs2["current"] = dict(round_obs["current"])
    round_obs2["current"]["round"] = 2
    tracker.my_last_attack = 999
    tracker.update(round_obs2)
    assert tracker.my_last_attack != 999

    # Malformed sub-structures never raise.
    weird = dict(obs)
    weird["current"] = {"players": [None, None], "yourIndex": 7, "turn": "x"}
    weird["select"] = {"option": "bad", "deck": "bad"}
    tracker.update(weird)


def test_tracker_prizes(records):
    learned = [record for record in records if record["snapshot"].my_prizes is not None]
    assert learned
    for record in learned[:20]:
        obs = record["obs"]
        me = obs["current"]["players"][int(obs["current"]["yourIndex"])]
        face_down = sum(1 for card in me.get("prize") or [] if not isinstance(card, dict))
        prizes = record["snapshot"].my_prizes
        unseen = record["snapshot"].my_unseen
        assert sum(prizes.values()) == face_down
        # Zone 10 (unknown deck) is unseen minus the known prizes; zone 11 is
        # exactly the known prizes.
        feat = record["feat"]
        zone10 = {}
        zone11 = {}
        for card_id, zone, copies in feat["cd_i"].tolist():
            if int(zone) == 10:
                zone10[int(card_id)] = int(copies)
            elif int(zone) == 11:
                zone11[int(card_id)] = int(copies)
        for card_id in set(zone10) | set(prizes) | set(unseen):
            expected = max(0, int(unseen.get(card_id, 0)) - int(prizes.get(card_id, 0)))
            assert zone10.get(card_id, 0) == expected
        assert zone11 == {int(card_id): int(copies) for card_id, copies in prizes.items()}
