"""NumPy-only feature encoder for the student Pokemon TCG agent.

One raw observation dict (the JSON the engine hands to an agent) becomes

* ``g``    float32[G_DIM]                      global features, my perspective
* ``bags`` int32[len(BAGS), BAG_LEN]           card ids for embeddings
* ``opt``  float32[MAX_OPTIONS, O_DIM]         per-option features
* ``opt_card`` / ``opt_target`` / ``opt_attack``  int32[MAX_OPTIONS] ids
* ``mask`` bool[MAX_OPTIONS + 1]               usable slots (STOP is the last)
* ``n``    int                                 number of real options

Nothing here imports torch, and every access is defensive: odd or truncated
observations degrade to zeros instead of raising.
"""

from __future__ import annotations

import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_OPTIONS = 64
STOP_SLOT = MAX_OPTIONS           # index of the STOP logit -> MAX_OPTIONS + 1 slots
VOCAB_CARDS = 1500                # card ids are clipped into [1, VOCAB_CARDS)
VOCAB_ATTACKS = 1800              # attack ids are clipped into [1, VOCAB_ATTACKS)
BAGS = [
    "my_hand",
    "my_board",
    "op_board",
    "my_discard",
    "op_discard",
    "select_deck",
    "looking",
    "context",
]
BAG_LEN = 40

N_SELECT_TYPES = 12
N_SELECT_CONTEXTS = 56
N_OPTION_TYPES = 20
N_AREAS = 13
N_CARD_TYPES = 10
N_ENERGY_TYPES = 12

# AreaType values are 1..12, OptionType 0..16, SelectType 0..10,
# SelectContext 0..48, CardType 0..6, EnergyType 0..11.

# Global feature blocks, in build order (see ``_global_blocks``).
#
#   prizes(2) deck(2) hand(2) bench(2) benchMax(1) turn/actions(2)
#   turn flags(4) is_first(1) select.type(12) select.context(56)
#   min/max/dmg-counters/energy-cost(4) n/picked/stop(3)
#   my active(24) opp active(24) my bench agg(4) opp bench agg(4)
_G_BLOCK_SIZES = (2, 2, 2, 2, 1, 2, 4, 1, 12, 56, 4, 3, 24, 24, 4, 4)
G_DIM = int(sum(_G_BLOCK_SIZES))

# Per-option feature blocks, in build order (see ``_option_features``).
#
#   option.type(20) area(13) inPlayArea(13) mine/opp(2)
#   number(1) count(1) picked(1) card type(10) card flags(7)
#   target pokemon(18) attack(3)
_O_BLOCK_SIZES = (N_OPTION_TYPES, N_AREAS, N_AREAS, 2, 1, 1, 1, N_CARD_TYPES, 7, 18, 3)
O_DIM = int(sum(_O_BLOCK_SIZES))

_ACTIVE_DIM = 24
_BENCH_DIM = 4
_TARGET_DIM = 18
_ATTACK_DIM = 3

# AreaType values used by the lookups below.
_AREA_DECK, _AREA_HAND, _AREA_DISCARD = 1, 2, 3
_AREA_ACTIVE, _AREA_BENCH, _AREA_PRIZE = 4, 5, 6
_AREA_STADIUM, _AREA_LOOKING = 7, 12

# OptionType values that carry a separate "in play" target.
_OPT_TOOL_CARD, _OPT_ENERGY_CARD = 4, 5
_OPT_ATTACH, _OPT_EVOLVE = 8, 9
_OPT_PLAY, _OPT_RETREAT, _OPT_ATTACK = 7, 12, 13

# ---------------------------------------------------------------------------
# Card / attack tables (loaded lazily, once)
# ---------------------------------------------------------------------------

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_VENDOR = os.path.join(_ROOT, "vendor")

_TABLES_READY = False

# [VOCAB_CARDS, 7]: hp/100, basic, stage1, stage2, ex, megaEx, prize value
_CARD_FLAGS = np.zeros((VOCAB_CARDS, 7), np.float32)
_CARD_TYPE = np.zeros(VOCAB_CARDS, np.int16)
_ATTACK_DAMAGE = np.zeros(VOCAB_ATTACKS, np.float32)
_ATTACK_COST = np.zeros(VOCAB_ATTACKS, np.float32)


def _as_int(value, default=0):
    """Best-effort int conversion; never raises."""
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value, default=0.0):
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_list(value):
    return value if isinstance(value, (list, tuple)) else []


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def _at(seq, index):
    """seq[index] if index is a valid position, else None."""
    if not isinstance(seq, (list, tuple)):
        return None
    if 0 <= index < len(seq):
        item = seq[index]
        return item if isinstance(item, dict) else None
    return None


def _clip_card(card_id):
    if card_id <= 0:
        return 0
    return card_id if card_id < VOCAB_CARDS else VOCAB_CARDS - 1


def _clip_attack(attack_id):
    if attack_id <= 0:
        return 0
    return attack_id if attack_id < VOCAB_ATTACKS else VOCAB_ATTACKS - 1


def _ensure_tables():
    """Load card and attack metadata from the engine SDK exactly once."""
    global _TABLES_READY, _CARD_FLAGS, _CARD_TYPE, _ATTACK_DAMAGE, _ATTACK_COST
    if _TABLES_READY:
        return
    _TABLES_READY = True

    flags = np.zeros((VOCAB_CARDS, 7), np.float32)
    flags[:, 6] = 1.0            # unknown card -> prize value 1
    flags[0] = 0.0               # id 0 is padding
    ctype = np.zeros(VOCAB_CARDS, np.int16)
    dmg = np.zeros(VOCAB_ATTACKS, np.float32)
    cost = np.zeros(VOCAB_ATTACKS, np.float32)

    try:
        if os.path.isdir(_VENDOR) and _VENDOR not in sys.path:
            sys.path.insert(0, _VENDOR)
        from cg.api import all_attack, all_card_data

        for card in all_card_data():
            cid = _as_int(getattr(card, "cardId", 0))
            if not 0 < cid < VOCAB_CARDS:
                continue
            is_ex = bool(getattr(card, "ex", False))
            is_mega = bool(getattr(card, "megaEx", False))
            prize = 3.0 if is_mega else (2.0 if is_ex else 1.0)
            flags[cid] = (
                _as_int(getattr(card, "hp", 0)) / 100.0,
                float(bool(getattr(card, "basic", False))),
                float(bool(getattr(card, "stage1", False))),
                float(bool(getattr(card, "stage2", False))),
                float(is_ex),
                float(is_mega),
                prize,
            )
            ctype[cid] = min(max(_as_int(getattr(card, "cardType", 0)), 0), N_CARD_TYPES - 1)

        for attack in all_attack():
            aid = _as_int(getattr(attack, "attackId", 0))
            if not 0 < aid < VOCAB_ATTACKS:
                continue
            dmg[aid] = _as_int(getattr(attack, "damage", 0)) / 100.0
            cost[aid] = float(len(_as_list(getattr(attack, "energies", []))))
    except Exception:  # noqa: BLE001 - the SDK (or its shared library) may be absent
        pass

    _CARD_FLAGS, _CARD_TYPE = flags, ctype
    _ATTACK_DAMAGE, _ATTACK_COST = dmg, cost


def _prize_value(card_id):
    if 0 <= card_id < VOCAB_CARDS:
        return float(_CARD_FLAGS[card_id, 6])
    return 1.0


def _one_hot(index, size):
    out = [0.0] * size
    if 0 <= index < size:
        out[index] = 1.0
    return out


def _energy_counts(energies):
    out = [0.0] * N_ENERGY_TYPES
    for energy in energies:
        idx = _as_int(energy, -1)
        if 0 <= idx < N_ENERGY_TYPES:
            out[idx] += 1.0
    return out


# ---------------------------------------------------------------------------
# Card lookups (dict based, never raise)
# ---------------------------------------------------------------------------


def _player(players, index):
    return _as_dict(_at_idx(players, index))


def _at_idx(seq, index):
    if not isinstance(seq, (list, tuple)):
        return None
    if 0 <= index < len(seq):
        return seq[index]
    return None


def _first_pokemon(active):
    """First real Pokemon of an ``active`` list (the list is 0 or 1 long)."""
    for item in _as_list(active):
        if isinstance(item, dict):
            return item
    return None


def _pokemon_list(bench):
    return [item for item in _as_list(bench) if isinstance(item, dict)]


def _card_at(area, index, player_index, cur, sel, my_index):
    """Resolve a card dict at (area, index, owner), like ``get_card`` in zipzop."""
    if index < 0:
        return None
    players = _as_list(cur.get("players"))
    owner = my_index if player_index is None else player_index
    ps = _as_dict(_at_idx(players, owner))

    if area == _AREA_DECK:
        return _at(sel.get("deck"), index)
    if area == _AREA_HAND:
        return _at(ps.get("hand"), index)
    if area == _AREA_DISCARD:
        return _at(ps.get("discard"), index)
    if area == _AREA_ACTIVE:
        return _at(ps.get("active"), index)
    if area == _AREA_BENCH:
        return _at(ps.get("bench"), index)
    if area == _AREA_PRIZE:
        return _at(ps.get("prize"), index)
    if area == _AREA_STADIUM:
        return _at(cur.get("stadium"), index)
    if area == _AREA_LOOKING:
        return _at(cur.get("looking"), index)
    return None


def _pokemon_at(area, index, player_index, cur, sel, my_index):
    """Resolve a Pokemon dict in play (ACTIVE / BENCH) at the given position."""
    if area not in (_AREA_ACTIVE, _AREA_BENCH):
        return None
    card = _card_at(area, index, player_index, cur, sel, my_index)
    if card is None:
        return None
    return card if "hp" in card or "maxHp" in card else None


def _option_card(option, cur, sel, my_index):
    """Return the card dict an option points at, or None."""
    card_id = _as_int(option.get("cardId"))
    if card_id > 0:
        return {"id": card_id}

    opt_type = _as_int(option.get("type"), -1)
    area = _as_int(option.get("area"), -1)
    index = _as_int(option.get("index"), -1)
    player_index = option.get("playerIndex")
    player_index = my_index if player_index is None else _as_int(player_index, my_index)

    if opt_type == _OPT_PLAY and area < 0:
        # PLAY options only carry the hand index (no area field).
        area = _AREA_HAND
        player_index = my_index
    if opt_type in (_OPT_RETREAT, _OPT_ATTACK) and area < 0:
        # RETREAT / ATTACK act on our active Pokemon.
        return _first_pokemon(_as_dict(_at_idx(_as_list(cur.get("players")), my_index)).get("active"))

    if opt_type in (_OPT_TOOL_CARD, _OPT_ENERGY_CARD):
        # (area, index) is the Pokemon; toolIndex / energyIndex picks the attachment.
        holder = _pokemon_at(area, index, player_index, cur, sel, my_index)
        if holder is None:
            return None
        if opt_type == _OPT_TOOL_CARD:
            attached = _as_list(holder.get("tools"))
            pos = _as_int(option.get("toolIndex"), -1)
        else:
            attached = _as_list(holder.get("energyCards"))
            pos = _as_int(option.get("energyIndex"), -1)
        return _at(attached, pos)

    return _card_at(area, index, player_index, cur, sel, my_index)


def _option_target_pokemon(option, cur, sel, my_index):
    """Pokemon the option acts on (own board for ATTACH/EVOLVE style options)."""
    in_play_area = _as_int(option.get("inPlayArea"), -1)
    if in_play_area > 0:
        target = _pokemon_at(
            in_play_area, _as_int(option.get("inPlayIndex"), -1), my_index, cur, sel, my_index
        )
        if target is not None:
            return target

    opt_type = _as_int(option.get("type"), -1)
    if opt_type in (_OPT_RETREAT, _OPT_ATTACK):
        return _first_pokemon(_as_dict(_at_idx(_as_list(cur.get("players")), my_index)).get("active"))
    area = _as_int(option.get("area"), -1)
    if area in (_AREA_ACTIVE, _AREA_BENCH):
        player_index = option.get("playerIndex")
        player_index = my_index if player_index is None else _as_int(player_index, my_index)
        return _pokemon_at(area, _as_int(option.get("index"), -1), player_index, cur, sel, my_index)
    return None


# ---------------------------------------------------------------------------
# Global features
# ---------------------------------------------------------------------------


def _active_block(pokemon, status):
    """24 features: presence, hp, energies, tools, prize value, status."""
    out = [0.0] * _ACTIVE_DIM
    if pokemon is not None:
        hp = _as_int(pokemon.get("hp"))
        max_hp = _as_int(pokemon.get("maxHp"))
        energies = _as_list(pokemon.get("energies"))
        out[0] = 1.0
        out[1] = hp / 100.0
        out[2] = max_hp / 100.0
        out[3] = (hp / max_hp) if max_hp > 0 else 0.0
        out[4] = len(energies) / 5.0
        for idx, count in enumerate(_energy_counts(energies)):
            out[5 + idx] = count
        out[17] = len(_as_list(pokemon.get("tools")))
        out[18] = _prize_value(_as_int(pokemon.get("id")))
    for idx, flag in enumerate(status):
        out[19 + idx] = 1.0 if flag else 0.0
    return out


def _bench_block(ps):
    """4 features: total hp, total prize value, total energy, number of ex."""
    bench = _pokemon_list(ps.get("bench"))
    hp = 0
    prize = 0.0
    energy = 0
    n_ex = 0
    for pokemon in bench:
        hp += _as_int(pokemon.get("hp"))
        card_id = _as_int(pokemon.get("id"))
        prize += _prize_value(card_id)
        energy += len(_as_list(pokemon.get("energies")))
        if 0 <= card_id < VOCAB_CARDS:
            n_ex += int(_CARD_FLAGS[card_id, 4] + _CARD_FLAGS[card_id, 5] > 0)
    return [hp / 100.0, prize / 10.0, energy / 10.0, n_ex / 5.0]


def _status_flags(ps):
    return [
        bool(ps.get("poisoned")),
        bool(ps.get("burned")),
        bool(ps.get("asleep")),
        bool(ps.get("paralyzed")),
        bool(ps.get("confused")),
    ]


def _global_blocks(cur, sel, my_index, picked, stop_ok):
    players = _as_list(cur.get("players"))
    me = _as_dict(_at_idx(players, my_index))
    opp = _as_dict(_at_idx(players, 1 - my_index))

    options = _as_list(sel.get("option"))
    n_options = min(len(options), MAX_OPTIONS)

    my_hand_count = _as_int(me.get("handCount"))
    if not my_hand_count and isinstance(me.get("hand"), (list, tuple)):
        my_hand_count = len(me["hand"])

    blocks = [
        # prizes remaining
        np.array([len(_as_list(me.get("prize"))), len(_as_list(opp.get("prize")))], np.float32),
        # deck counts
        np.array([_as_int(me.get("deckCount")), _as_int(opp.get("deckCount"))], np.float32) / 60.0,
        # hand counts
        np.array([my_hand_count, _as_int(opp.get("handCount"))], np.float32) / 10.0,
        # bench sizes
        np.array([len(_pokemon_list(me.get("bench"))), len(_pokemon_list(opp.get("bench")))], np.float32) / 5.0,
        # bench max
        np.array([_as_int(me.get("benchMax")) / 5.0], np.float32),
        # turn / actions taken this turn
        np.array([_as_int(cur.get("turn")) / 20.0, _as_int(cur.get("turnActionCount")) / 10.0], np.float32),
        # per-turn flags
        np.array(
            [
                float(bool(cur.get("supporterPlayed"))),
                float(bool(cur.get("stadiumPlayed"))),
                float(bool(cur.get("energyAttached"))),
                float(bool(cur.get("retreated"))),
            ],
            np.float32,
        ),
        # am I the starting player?
        np.array([float(_as_int(cur.get("firstPlayer"), -1) == my_index)], np.float32),
        # select type / context one-hot
        np.array(_one_hot(min(_as_int(sel.get("type")), N_SELECT_TYPES - 1), N_SELECT_TYPES), np.float32),
        np.array(_one_hot(min(_as_int(sel.get("context")), N_SELECT_CONTEXTS - 1), N_SELECT_CONTEXTS), np.float32),
        # selection bounds / remaining counters
        np.array(
            [
                _as_float(sel.get("minCount")) / 5.0,
                _as_float(sel.get("maxCount")) / 5.0,
                _as_float(sel.get("remainDamageCounter")) / 10.0,
                _as_float(sel.get("remainEnergyCost")) / 10.0,
            ],
            np.float32,
        ),
        # option bookkeeping
        np.array(
            [n_options / MAX_OPTIONS, len(picked) / MAX_OPTIONS, 1.0 if stop_ok else 0.0], np.float32
        ),
        # actives
        np.array(_active_block(_first_pokemon(me.get("active")), _status_flags(me)), np.float32),
        np.array(_active_block(_first_pokemon(opp.get("active")), _status_flags(opp)), np.float32),
        # bench aggregates
        np.array(_bench_block(me), np.float32),
        np.array(_bench_block(opp), np.float32),
    ]
    return blocks


# ---------------------------------------------------------------------------
# Per-option features
# ---------------------------------------------------------------------------


def _option_features(option, cur, sel, my_index, opp_active_hp, picked_set, index):
    """Return a Python list of O_DIM floats for one option dict."""
    out = []

    opt_type = _as_int(option.get("type"), 0)
    area = _as_int(option.get("area"), 0)
    in_play_area = _as_int(option.get("inPlayArea"), 0)
    out += _one_hot(min(max(opt_type, 0), N_OPTION_TYPES - 1), N_OPTION_TYPES)
    out += _one_hot(min(max(area, 0), N_AREAS - 1), N_AREAS)
    out += _one_hot(min(max(in_play_area, 0), N_AREAS - 1), N_AREAS)

    card = _option_card(option, cur, sel, my_index)
    owner = option.get("playerIndex")
    if owner is None and card is not None:
        owner = card.get("playerIndex")
    if owner is None:
        owner = my_index if in_play_area > 0 else None
    owner = None if owner is None else _as_int(owner, -1)
    out += [
        1.0 if owner == my_index else 0.0,
        1.0 if owner is not None and owner != my_index else 0.0,
    ]

    out.append(_as_int(option.get("number")) / 10.0)
    out.append(float(min(max(_as_int(option.get("count")), 0), 100)))
    out.append(1.0 if index in picked_set else 0.0)

    card_id = _clip_card(_as_int(card.get("id")) if card is not None else _as_int(option.get("cardId")))
    if card_id > 0:
        out += _one_hot(int(_CARD_TYPE[card_id]), N_CARD_TYPES)
        out += _CARD_FLAGS[card_id].tolist()
    else:
        out += _one_hot(-1, N_CARD_TYPES)
        out += [0.0] * 7

    target = _option_target_pokemon(option, cur, sel, my_index)
    if target is not None:
        hp = _as_int(target.get("hp"))
        max_hp = _as_int(target.get("maxHp"))
        energies = _as_list(target.get("energies"))
        out += [
            hp / 100.0,
            max_hp / 100.0,
            (hp / max_hp) if max_hp > 0 else 0.0,
            len(energies) / 5.0,
        ]
        out += _energy_counts(energies)
        out.append(1.0 if target.get("appearThisTurn") else 0.0)
        out.append(1.0 if area == _AREA_ACTIVE else 0.0)
    else:
        out += [0.0] * _TARGET_DIM

    attack_id = _clip_attack(_as_int(option.get("attackId")))
    if attack_id > 0:
        damage = float(_ATTACK_DAMAGE[attack_id])
        out += [
            damage,
            float(_ATTACK_COST[attack_id]),
            1.0 if damage * 100.0 >= opp_active_hp > 0 else 0.0,
        ]
    else:
        out += [0.0] * _ATTACK_DIM

    return out


# ---------------------------------------------------------------------------
# Bags
# ---------------------------------------------------------------------------


def _card_ids(cards):
    """Card ids of a card list, padded/truncated to BAG_LEN."""
    out = np.zeros(BAG_LEN, np.int32)
    for position, card in enumerate(_as_list(cards)[:BAG_LEN]):
        if isinstance(card, dict):
            out[position] = _clip_card(_as_int(card.get("id")))
    return out


def _board_ids(ps):
    """Active + bench Pokemon ids of one player."""
    ids = []
    active = _first_pokemon(ps.get("active"))
    if active is not None:
        ids.append(_clip_card(_as_int(active.get("id"))))
    for pokemon in _pokemon_list(ps.get("bench")):
        ids.append(_clip_card(_as_int(pokemon.get("id"))))
    out = np.zeros(BAG_LEN, np.int32)
    out[: min(len(ids), BAG_LEN)] = ids[:BAG_LEN]
    return out


def _bag_arrays(cur, sel, my_index):
    players = _as_list(cur.get("players"))
    me = _as_dict(_at_idx(players, my_index))
    opp = _as_dict(_at_idx(players, 1 - my_index))

    context = np.zeros(BAG_LEN, np.int32)
    effect = _as_dict(sel.get("effect"))
    context_card = _as_dict(sel.get("contextCard"))
    stadium = _as_dict(_at(cur.get("stadium"), 0))
    context[:3] = [
        _clip_card(_as_int(effect.get("id"))),
        _clip_card(_as_int(context_card.get("id"))),
        _clip_card(_as_int(stadium.get("id"))),
    ]

    return np.stack(
        [
            _card_ids(me.get("hand")),
            _board_ids(me),
            _board_ids(opp),
            _card_ids(me.get("discard")),
            _card_ids(opp.get("discard")),
            _card_ids(sel.get("deck")),
            _card_ids(cur.get("looking")),
            context,
        ]
    ).astype(np.int32)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _empty(stop_ok):
    """All-zero features (fallback for catastrophically malformed input)."""
    mask = np.zeros(MAX_OPTIONS + 1, bool)
    mask[STOP_SLOT] = bool(stop_ok)
    return {
        "g": np.zeros(G_DIM, np.float32),
        "bags": np.zeros((len(BAGS), BAG_LEN), np.int32),
        "opt": np.zeros((MAX_OPTIONS, O_DIM), np.float32),
        "opt_card": np.zeros(MAX_OPTIONS, np.int32),
        "opt_target": np.zeros(MAX_OPTIONS, np.int32),
        "opt_attack": np.zeros(MAX_OPTIONS, np.int32),
        "mask": mask,
        "n": 0,
    }


def featurize(obs: dict, picked: list[int], stop_ok: bool) -> dict:
    """Encode one raw observation dict.

    Args:
        obs: raw observation dict as produced by the engine (may be partial).
        picked: option indices already selected in this multi-select decision.
        stop_ok: whether the STOP token is a legal action for this decision.

    Returns:
        dict of numpy arrays, see the module docstring.
    """
    try:
        return _featurize(obs, picked, stop_ok)
    except Exception:  # noqa: BLE001 - a bot must never crash on a bad observation
        return _empty(stop_ok)


def _featurize(obs, picked, stop_ok):
    _ensure_tables()

    obs = _as_dict(obs)
    cur = _as_dict(obs.get("current"))
    sel = _as_dict(obs.get("select"))
    players = _as_list(cur.get("players"))
    my_index = _as_int(cur.get("yourIndex"), 0)
    if my_index not in (0, 1):
        my_index = 0
    if len(players) <= 1:
        my_index = 0

    picked_list = [p for p in (_as_int(p, -1) for p in _as_list(picked)) if 0 <= p < MAX_OPTIONS]
    picked_set = set(picked_list)
    stop_ok = bool(stop_ok)

    options = _as_list(sel.get("option"))
    n = min(len(options), MAX_OPTIONS)

    g = np.concatenate(
        _global_blocks(cur, sel, my_index, picked_list, stop_ok)
    ).astype(np.float32)

    me = _as_dict(_at_idx(players, my_index))
    opp = _as_dict(_at_idx(players, 1 - my_index))
    opp_active = _first_pokemon(opp.get("active"))
    opp_active_hp = _as_int(opp_active.get("hp")) if opp_active is not None else 0

    opt = np.zeros((MAX_OPTIONS, O_DIM), np.float32)
    opt_card = np.zeros(MAX_OPTIONS, np.int32)
    opt_target = np.zeros(MAX_OPTIONS, np.int32)
    opt_attack = np.zeros(MAX_OPTIONS, np.int32)

    for index in range(n):
        option = options[index] if isinstance(options[index], dict) else {}
        opt[index] = _option_features(
            option, cur, sel, my_index, opp_active_hp, picked_set, index
        )
        card = _option_card(option, cur, sel, my_index)
        opt_card[index] = _clip_card(_as_int(card.get("id")) if card is not None else 0)
        target = _option_target_pokemon(option, cur, sel, my_index)
        opt_target[index] = _clip_card(_as_int(target.get("id")) if target is not None else 0)
        opt_attack[index] = _clip_attack(_as_int(option.get("attackId")))

    mask = np.zeros(MAX_OPTIONS + 1, bool)
    mask[:n] = True
    for index in picked_set:
        if index < n:
            mask[index] = False
    mask[STOP_SLOT] = stop_ok

    return {
        "g": g,
        "bags": _bag_arrays(cur, sel, my_index),
        "opt": opt,
        "opt_card": opt_card,
        "opt_target": opt_target,
        "opt_attack": opt_attack,
        "mask": mask,
        "n": n,
    }


def stack(feats: list[dict]) -> dict:
    """Stack a list of ``featurize`` outputs into batch arrays (leading dim B)."""
    feats = list(feats)
    if not feats:
        return {
            "g": np.zeros((0, G_DIM), np.float32),
            "bags": np.zeros((0, len(BAGS), BAG_LEN), np.int32),
            "opt": np.zeros((0, MAX_OPTIONS, O_DIM), np.float32),
            "opt_card": np.zeros((0, MAX_OPTIONS), np.int32),
            "opt_target": np.zeros((0, MAX_OPTIONS), np.int32),
            "opt_attack": np.zeros((0, MAX_OPTIONS), np.int32),
            "mask": np.zeros((0, MAX_OPTIONS + 1), bool),
            "n": np.zeros((0,), np.int32),
        }
    return {
        "g": np.stack([f["g"] for f in feats]).astype(np.float32),
        "bags": np.stack([f["bags"] for f in feats]).astype(np.int32),
        "opt": np.stack([f["opt"] for f in feats]).astype(np.float32),
        "opt_card": np.stack([f["opt_card"] for f in feats]).astype(np.int32),
        "opt_target": np.stack([f["opt_target"] for f in feats]).astype(np.int32),
        "opt_attack": np.stack([f["opt_attack"] for f in feats]).astype(np.int32),
        "mask": np.stack([f["mask"] for f in feats]).astype(bool),
        "n": np.array([int(f["n"]) for f in feats], np.int32),
    }
