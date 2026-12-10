"""NumPy-only feature encoder for the v2 student agent.

One raw observation dict (the JSON the engine hands to an agent) becomes a
*ragged* feature sample with per-Pokemon tokens and per-card tokens:

* ``g``     float32[G_DIM]                 global features, my perspective
* ``ctx``   int16[8]                       select type/context, effect card,
                                           contextCard, stadium, last attacks,
                                           opponent's last supporter
* ``pk_i``  int16[P, 4]                    card id, zone, tool1, tool2
* ``pk_f``  float32[P, PK_F]               per-Pokemon floats
* ``cd_i``  int16[C, 3]                    card id, zone, copies
* ``op_i``  int16[N, 6]                    type, card id, attack id, ptr1,
                                           ptr2, rep
* ``op_f``  float32[N, OP_F]               per-option floats
* ``mask``  bool[N + 1]                    option i legal iff rep[i] == i and
                                           i not picked; the last entry is
                                           ``stop_ok``

Zones in ``pk_i``: 1 my active, 2 my bench, 3 opponent active, 4 opponent
bench.  Zones in ``cd_i``: 5 my hand, 6 my discard, 7 opponent discard,
8 ``select.deck``, 9 looking, 10 my unseen (known prizes excluded), 11 my
known prizes, 12 opponent known hand.

Pointers are ``1 + token index`` where tokens are the ``pk_i`` rows followed
by the ``cd_i`` rows (0 = none).  ``ptr1`` is the card/Pokemon the option
refers to, ``ptr2`` the in-play target of ATTACH/EVOLVE.

Nothing here imports ``cg``: static card data comes from ``cards.npz`` next
to this file.  Every access is defensive; malformed input degrades to minimal
valid arrays (``_DEBUG = True`` re-raises for tests).
"""

from __future__ import annotations

import os
from collections import Counter

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_OPTIONS = 64
STOP_SLOT = MAX_OPTIONS
MAX_PK = 18
MAX_CD = 100
VOCAB_CARDS = 1500
VOCAB_ATTACKS = 1800

N_SELECT_TYPES = 12
N_SELECT_CONTEXTS = 56
N_OPTION_TYPES = 20
N_AREAS = 13
N_CARD_TYPES = 7
N_ENERGY_TYPES = 12
MAX_ATTACKS = 4

CTX_DIM = 8

# Global feature blocks, in build order (see ``_global_features``):
#   prizes(2) deck(2) hand(2) bench(2) turn/parity(2) first(1)
#   turn flags(4) min/max(2) remain counters(2) picks(1) stop(1)
#   opp unknown hand(1) prizes known(1) options(1) benchMax(1) unseen(1)
_G_BLOCK_SIZES = (2, 2, 2, 2, 2, 1, 4, 2, 2, 1, 1, 1, 1, 1, 1, 1)
G_DIM = int(sum(_G_BLOCK_SIZES))

# Per-Pokemon floats, in build order (see ``_pokemon_features``).
#   hp frac, hp, max hp, damage(4)
#   energy total(1) + per type(12)
#   tool count, evo depth, appearThisTurn, is_active(4)
#   status flags(5)
#   4 attacks x (affordable, damage, missing energy, can KO)(16)
#   retreat affordable(1) opp active can KO now/with one more(2)
#   prize value(1)
PK_F = 46

# Per-option floats, in build order (see ``_option_features``).
#   option type one-hot(20) area(13) inPlayArea(13)
#   owner flags(2) number, count, picked(3)
#   attack damage, attack cost, can KO opp active(3)
#   target hp frac, target energy(2)
#   card type one-hot(7)
OP_F = 63

# Static card table layout (mirrors ``make_cards.py``).
CARD_STATIC_DIM = 54
_S_HP = 0
_S_STAGE = 1
_S_EX = 2
_S_MEGA = 3
_S_TERA = 4
_S_ACE = 5
_S_PRIZE = 6
_S_RETREAT = 7
_S_CARDTYPE = 8
_S_ENERGY = 15
_S_WEAK = 27
_S_RES = 40
_S_SKILL = 53

# AreaType values.
_A_DECK, _A_HAND, _A_DISCARD = 1, 2, 3
_A_ACTIVE, _A_BENCH, _A_PRIZE = 4, 5, 6
_A_STADIUM, _A_LOOKING = 7, 12

# OptionType values.
_OPT_NUMBER, _OPT_YES, _OPT_NO, _OPT_CARD = 0, 1, 2, 3
_OPT_TOOL_CARD, _OPT_ENERGY_CARD, _OPT_ENERGY = 4, 5, 6
_OPT_PLAY, _OPT_ATTACH, _OPT_EVOLVE = 7, 8, 9
_OPT_ABILITY, _OPT_DISCARD = 10, 11
_OPT_RETREAT, _OPT_ATTACK, _OPT_END = 12, 13, 14
_OPT_SKILL, _OPT_CONDITION = 15, 16

_ENERGY_WILDCARD = 10
_ENERGY_ROCKET = 11

# The zone order rows are emitted in: option-relevant zones first so that
# MAX_CD truncation loses the least useful rows.
_CD_ZONE_ORDER = (5, 8, 9, 6, 7, 11, 10, 12)

_DEBUG = False

# ---------------------------------------------------------------------------
# Static tables (loaded once, from cards.npz next to this file)
# ---------------------------------------------------------------------------

_HERE = os.path.dirname(os.path.abspath(__file__))
_CARDS_NPZ = os.path.join(_HERE, "cards.npz")

CARD_STATIC = np.zeros((VOCAB_CARDS, CARD_STATIC_DIM), np.float32)
CARD_TYPE = np.zeros(VOCAB_CARDS, np.int16)
CARD_ATTACKS = np.zeros((VOCAB_CARDS, MAX_ATTACKS), np.int16)
ATTACK_DAMAGE = np.zeros(VOCAB_ATTACKS, np.float32)
ATTACK_COST = np.zeros((VOCAB_ATTACKS, N_ENERGY_TYPES), np.float32)
CARD_ENERGY = np.zeros(VOCAB_CARDS, np.int16)
CARD_WEAK = np.full(VOCAB_CARDS, -1, np.int16)
CARD_RES = np.full(VOCAB_CARDS, -1, np.int16)


def _load_tables():
    global CARD_STATIC, CARD_TYPE, CARD_ATTACKS
    global ATTACK_DAMAGE, ATTACK_COST, CARD_ENERGY, CARD_WEAK, CARD_RES
    try:
        with np.load(_CARDS_NPZ, allow_pickle=False) as data:
            static = np.asarray(data["card_static"], np.float32)
            ctype = np.asarray(data["card_type"], np.int16)
            card_attacks = np.asarray(data["card_attacks"], np.int16)
            damage = np.asarray(data["attack_damage"], np.float32)
            cost = np.asarray(data["attack_cost"], np.float32)
        if static.shape != (VOCAB_CARDS, CARD_STATIC_DIM):
            raise ValueError(f"card_static shape {static.shape}")
        if card_attacks.shape != (VOCAB_CARDS, MAX_ATTACKS):
            raise ValueError(f"card_attacks shape {card_attacks.shape}")
        if damage.shape[0] < VOCAB_ATTACKS or cost.shape != (VOCAB_ATTACKS, N_ENERGY_TYPES):
            raise ValueError("attack table shape mismatch")
    except Exception:  # noqa: BLE001 - missing/corrupt npz -> zero tables
        return
    CARD_STATIC = static
    CARD_TYPE = ctype
    CARD_ATTACKS = card_attacks
    ATTACK_DAMAGE = damage
    ATTACK_COST = cost
    energy = np.argmax(static[:, _S_ENERGY:_S_ENERGY + N_ENERGY_TYPES], axis=1)
    CARD_ENERGY = energy.astype(np.int16)
    weak = np.argmax(static[:, _S_WEAK:_S_WEAK + 13], axis=1).astype(np.int16) - 1
    res = np.argmax(static[:, _S_RES:_S_RES + 13], axis=1).astype(np.int16) - 1
    weak[static[:, _S_WEAK:_S_WEAK + 13].sum(axis=1) <= 0] = -1
    res[static[:, _S_RES:_S_RES + 13].sum(axis=1) <= 0] = -1
    CARD_WEAK = weak
    CARD_RES = res


_load_tables()

# ---------------------------------------------------------------------------
# Small defensive helpers
# ---------------------------------------------------------------------------


def _as_int(value, default=0):
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_list(value):
    return value if isinstance(value, (list, tuple)) else []


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def _at(seq, index):
    if not isinstance(seq, (list, tuple)):
        return None
    if 0 <= index < len(seq):
        return seq[index]
    return None


def _clip_card(card_id):
    if card_id <= 0:
        return 0
    return card_id if card_id < VOCAB_CARDS else VOCAB_CARDS - 1


def _clip_attack(attack_id):
    if attack_id <= 0:
        return 0
    return attack_id if attack_id < VOCAB_ATTACKS else VOCAB_ATTACKS - 1


def _one_hot(index, size):
    out = np.zeros(size, np.float32)
    if 0 <= index < size:
        out[index] = 1.0
    return out


def _card_id(card):
    if not isinstance(card, dict):
        return 0
    return _clip_card(_as_int(card.get("id"), 0))


def _card_serial(card):
    if not isinstance(card, dict):
        return -1
    return _as_int(card.get("serial"), -1)


def _is_pokemon(value):
    return isinstance(value, dict) and ("hp" in value or "maxHp" in value)


def _first_pokemon(active):
    for item in _as_list(active):
        if _is_pokemon(item):
            return item
    return None


def _pokemon_list(bench):
    return [item for item in _as_list(bench) if _is_pokemon(item)]


def _players(cur):
    return _as_list(cur.get("players"))


def _player(players, index):
    return _as_dict(_at(players, index))


def _card_at(cur, sel, area, index, owner):
    """Resolve a card dict at (area, index, owner), like the engine's getCard."""
    if index < 0:
        return None
    players = _players(cur)
    ps = _player(players, owner)
    if area == _A_DECK:
        return _at(sel.get("deck"), index)
    if area == _A_HAND:
        return _at(ps.get("hand"), index)
    if area == _A_DISCARD:
        return _at(ps.get("discard"), index)
    if area == _A_ACTIVE:
        return _at(ps.get("active"), index)
    if area == _A_BENCH:
        return _at(ps.get("bench"), index)
    if area == _A_PRIZE:
        return _at(ps.get("prize"), index)
    if area == _A_STADIUM:
        return _at(cur.get("stadium"), index)
    if area == _A_LOOKING:
        return _at(cur.get("looking"), index)
    return None


def _pokemon_at(cur, sel, area, index, owner):
    if area not in (_A_ACTIVE, _A_BENCH):
        return None
    card = _card_at(cur, sel, area, index, owner)
    return card if _is_pokemon(card) else None


# ---------------------------------------------------------------------------
# Energy / attack helpers
# ---------------------------------------------------------------------------


def _energy_avail(pokemon):
    out = np.zeros(N_ENERGY_TYPES, np.int32)
    for energy in _as_list(pokemon.get("energies")):
        idx = _as_int(energy, -1)
        if 0 <= idx < N_ENERGY_TYPES:
            out[idx] += 1
    return out


def _missing_energy(avail, cost):
    """Energy units still missing; supports rainbow(10)/rocket(11) wildcards."""
    have = np.asarray(avail, np.int32).copy()
    missing = 0
    for energy_type in range(1, 10):
        need = int(cost[energy_type])
        if need <= 0:
            continue
        use = min(int(have[energy_type]), need)
        have[energy_type] -= use
        need -= use
        if need > 0 and energy_type in (5, 7):
            use = min(int(have[_ENERGY_ROCKET]), need)
            have[_ENERGY_ROCKET] -= use
            need -= use
        if need > 0:
            use = min(int(have[_ENERGY_WILDCARD]), need)
            have[_ENERGY_WILDCARD] -= use
            need -= use
        missing += need

    need = int(cost[_ENERGY_ROCKET])
    if need > 0:
        for energy_type in (5, 7):
            use = min(int(have[energy_type]), need)
            have[energy_type] -= use
            need -= use
        for energy_type in (_ENERGY_WILDCARD, _ENERGY_ROCKET):
            use = min(int(have[energy_type]), need)
            have[energy_type] -= use
            need -= use
        missing += need

    need = int(cost[0]) + int(cost[_ENERGY_WILDCARD])
    if need > 0:
        missing += max(0, need - int(have.sum()))
    return missing


def _attack_damage(attack_id, attacker_id, defender_id):
    """Raw attack damage after weakness x2 / resistance -30."""
    if attack_id <= 0:
        return 0.0
    base = float(ATTACK_DAMAGE[attack_id])
    if base <= 0:
        return 0.0
    attack_type = int(CARD_ENERGY[attacker_id]) if 0 <= attacker_id < VOCAB_CARDS else 0
    if 0 <= defender_id < VOCAB_CARDS:
        if int(CARD_WEAK[defender_id]) == attack_type:
            base *= 2.0
        elif int(CARD_RES[defender_id]) == attack_type:
            base = max(0.0, base - 30.0)
    return base


def _pokemon_can_ko(attacker, defender, extra_energy=False):
    """1 if an affordable attack of ``attacker`` KOs ``defender``."""
    if not _is_pokemon(attacker) or not _is_pokemon(defender):
        return 0.0
    attacker_id = _clip_card(_as_int(attacker.get("id"), 0))
    defender_id = _clip_card(_as_int(defender.get("id"), 0))
    defender_hp = _as_int(defender.get("hp"), 0)
    if defender_hp <= 0:
        return 0.0
    avail = _energy_avail(attacker)
    if extra_energy:
        avail[_ENERGY_WILDCARD] += 1
    for attack_id in CARD_ATTACKS[attacker_id]:
        attack_id = int(attack_id)
        if attack_id <= 0:
            continue
        if _missing_energy(avail, ATTACK_COST[attack_id]) > 0:
            continue
        if _attack_damage(attack_id, attacker_id, defender_id) >= defender_hp:
            return 1.0
    return 0.0


# ---------------------------------------------------------------------------
# Pokemon tokens
# ---------------------------------------------------------------------------


def _pokemon_features(pokemon, zone, player_state, opposite_active):
    out = np.zeros(PK_F, np.float32)
    card_id = _clip_card(_as_int(pokemon.get("id"), 0))
    hp = _as_int(pokemon.get("hp"), 0)
    max_hp = _as_int(pokemon.get("maxHp"), 0)
    avail = _energy_avail(pokemon)
    opponent_hp = _as_int(opposite_active.get("hp"), 0) if _is_pokemon(opposite_active) else 0
    opponent_id = _clip_card(_as_int(opposite_active.get("id"), 0)) if _is_pokemon(opposite_active) else 0

    out[0] = (hp / max_hp) if max_hp > 0 else 0.0
    out[1] = hp / 100.0
    out[2] = max_hp / 100.0
    out[3] = max(0, max_hp - hp) / 100.0
    out[4] = float(avail.sum())
    out[5:17] = avail.astype(np.float32)
    out[17] = float(len(_as_list(pokemon.get("tools"))))
    out[18] = float(len(_as_list(pokemon.get("preEvolution"))))
    out[19] = 1.0 if pokemon.get("appearThisTurn") else 0.0
    out[20] = 1.0 if zone in (1, 3) else 0.0
    if zone in (1, 3):
        status_keys = ("poisoned", "burned", "asleep", "paralyzed", "confused")
        for index, key in enumerate(status_keys):
            out[21 + index] = 1.0 if player_state.get(key) else 0.0

    base = 26
    for slot in range(MAX_ATTACKS):
        attack_id = int(CARD_ATTACKS[card_id, slot]) if card_id < VOCAB_CARDS else 0
        if attack_id <= 0:
            continue
        cost = ATTACK_COST[attack_id]
        missing = _missing_energy(avail, cost)
        damage = (
            _attack_damage(attack_id, card_id, opponent_id) if opponent_id > 0 else float(ATTACK_DAMAGE[attack_id])
        )
        offset = base + 4 * slot
        out[offset] = 1.0 if missing == 0 else 0.0
        out[offset + 1] = damage / 100.0
        out[offset + 2] = float(missing)
        out[offset + 3] = 1.0 if (opponent_hp > 0 and damage >= opponent_hp) else 0.0

    retreat = float(CARD_STATIC[card_id, _S_RETREAT]) * 4.0
    out[42] = 1.0 if avail.sum() >= retreat else 0.0
    out[43] = _pokemon_can_ko(opposite_active, pokemon, extra_energy=False)
    out[44] = 0.0 if out[43] else _pokemon_can_ko(opposite_active, pokemon, extra_energy=True)
    out[45] = float(CARD_STATIC[card_id, _S_PRIZE]) * 3.0
    return out


# ---------------------------------------------------------------------------
# Global features
# ---------------------------------------------------------------------------


def _global_features(cur, sel, my_index, picked, stop_ok, tracker):
    players = _players(cur)
    me = _player(players, my_index)
    opp = _player(players, 1 - my_index)

    options = _as_list(sel.get("option"))
    n_options = min(len(options), MAX_OPTIONS)

    my_hand = _as_list(me.get("hand"))
    my_hand_count = _as_int(me.get("handCount"), len(my_hand))
    if my_hand_count <= 0 and isinstance(me.get("hand"), (list, tuple)):
        my_hand_count = len(my_hand)

    prize_mine = len(_as_list(me.get("prize")))
    prize_opp = len(_as_list(opp.get("prize")))
    turn = _as_int(cur.get("turn"), 0)

    unseen_count = sum(tracker.my_unseen.values()) if tracker is not None else 0
    opp_known = len(tracker.opp_hand) if tracker is not None else 0
    prizes_known = 1.0 if (tracker is not None and tracker.my_prizes is not None) else 0.0
    opp_hand_count = _as_int(opp.get("handCount"), 0)
    opp_unknown = max(0, opp_hand_count - opp_known)

    blocks = [
        np.array([prize_mine, prize_opp], np.float32),
        np.array([_as_int(me.get("deckCount"), 0), _as_int(opp.get("deckCount"), 0)], np.float32) / 60.0,
        np.array([my_hand_count, opp_hand_count], np.float32) / 10.0,
        np.array(
            [len(_pokemon_list(me.get("bench"))), len(_pokemon_list(opp.get("bench")))], np.float32
        ) / 5.0,
        np.array([turn / 20.0, float(turn % 2)], np.float32),
        np.array([1.0 if _as_int(cur.get("firstPlayer"), -1) == my_index else 0.0], np.float32),
        np.array(
            [
                float(bool(cur.get("supporterPlayed"))),
                float(bool(cur.get("stadiumPlayed"))),
                float(bool(cur.get("energyAttached"))),
                float(bool(cur.get("retreated"))),
            ],
            np.float32,
        ),
        np.array(
            [_as_int(sel.get("minCount"), 0) / 5.0, _as_int(sel.get("maxCount"), 0) / 5.0], np.float32
        ),
        np.array(
            [
                _as_int(sel.get("remainDamageCounter"), 0) / 10.0,
                _as_int(sel.get("remainEnergyCost"), 0) / 10.0,
            ],
            np.float32,
        ),
        np.array([len(picked) / MAX_OPTIONS], np.float32),
        np.array([1.0 if stop_ok else 0.0], np.float32),
        np.array([opp_unknown / 10.0], np.float32),
        np.array([prizes_known], np.float32),
        np.array([n_options / MAX_OPTIONS], np.float32),
        np.array([_as_int(me.get("benchMax"), 0) / 5.0], np.float32),
        np.array([unseen_count / 60.0], np.float32),
    ]
    return np.concatenate(blocks).astype(np.float32)


# ---------------------------------------------------------------------------
# Option resolution
# ---------------------------------------------------------------------------


def _option_info(option, cur, sel, my_index, me, opp):
    info = {
        "type": _as_int(option.get("type"), -1),
        "area": _as_int(option.get("area"), -1) if option.get("area") is not None else -1,
        "index": _as_int(option.get("index"), -1) if option.get("index") is not None else -1,
        "in_play_area": _as_int(option.get("inPlayArea"), -1)
        if option.get("inPlayArea") is not None
        else -1,
        "in_play_index": _as_int(option.get("inPlayIndex"), -1)
        if option.get("inPlayIndex") is not None
        else -1,
        "owner": _as_int(option.get("playerIndex"), -1)
        if option.get("playerIndex") is not None
        else -1,
        "cid": _clip_card(_as_int(option.get("cardId"), 0)),
        "serial": _as_int(option.get("serial"), 0),
        "attack_id": _clip_attack(_as_int(option.get("attackId"), 0)),
        "number": _as_int(option.get("number"), 0),
        "count": _as_int(option.get("count"), 0),
        "special": _as_int(option.get("specialConditionType"), 0),
        "raw": None,
        "holder": None,
        "target": None,
    }
    opt_type = info["type"]
    area, index, owner = info["area"], info["index"], info["owner"]
    raw = None
    holder = None

    if opt_type == _OPT_PLAY:
        if area < 0:
            area = _A_HAND
        if owner < 0:
            owner = my_index
        raw = _card_at(cur, sel, area, index, owner)
    elif opt_type in (_OPT_RETREAT, _OPT_ATTACK):
        active = _first_pokemon(me.get("active"))
        if active is not None:
            raw = active
            area, index, owner = _A_ACTIVE, 0, my_index
            info["cid"] = info["cid"] or _card_id(active)
            info["serial"] = info["serial"] or _card_serial(active)
    elif opt_type in (_OPT_TOOL_CARD, _OPT_ENERGY_CARD):
        if owner < 0:
            owner = my_index
        holder = _pokemon_at(cur, sel, area, index, owner)
        if holder is not None:
            if opt_type == _OPT_TOOL_CARD:
                attached = _as_list(holder.get("tools"))
                position = _as_int(option.get("toolIndex"), -1)
            else:
                attached = _as_list(holder.get("energyCards"))
                position = _as_int(option.get("energyIndex"), -1)
            raw = _at(attached, position)
    elif area >= 0 and index >= 0:
        if owner < 0:
            owner = my_index
        raw = _card_at(cur, sel, area, index, owner)

    if isinstance(raw, dict):
        if info["cid"] <= 0:
            info["cid"] = _card_id(raw)
        if info["serial"] <= 0:
            info["serial"] = _card_serial(raw)
        if info["owner"] < 0:
            raw_owner = _as_int(raw.get("playerIndex"), -1)
            if raw_owner >= 0:
                owner = raw_owner

    info["area"] = area
    info["index"] = index
    info["owner"] = owner
    info["raw"] = raw
    info["holder"] = holder

    target = None
    if opt_type in (_OPT_ATTACH, _OPT_EVOLVE) and info["in_play_area"] in (_A_ACTIVE, _A_BENCH):
        target = _pokemon_at(
            cur,
            sel,
            info["in_play_area"],
            info["in_play_index"],
            my_index if info["owner"] < 0 else info["owner"],
        )
    elif _is_pokemon(raw):
        target = raw
    elif holder is not None:
        target = holder
    info["target"] = target
    return info


def _cd_zone(area, owner, my_index):
    if area == _A_DECK:
        return 8
    if area == _A_HAND:
        return 5 if owner in (-1, my_index) else None
    if area == _A_DISCARD:
        return 6 if owner in (-1, my_index) else 7
    if area == _A_PRIZE:
        return 11 if owner in (-1, my_index) else None
    if area == _A_LOOKING:
        return 9
    return None


def _token_ptr(info, my_index, inplay_addr, cd_addr, pk_serial, cd_serial):
    """1 + token index for the card/Pokemon the option refers to."""
    opt_type = info["type"]
    if opt_type in (_OPT_TOOL_CARD, _OPT_ENERGY_CARD) and info["holder"] is not None:
        row = inplay_addr.get((info["owner"], info["area"], info["index"]))
        return 0 if row is None else row + 1

    area, index, owner, cid, serial = (
        info["area"],
        info["index"],
        info["owner"],
        info["cid"],
        info["serial"],
    )
    if area in (_A_ACTIVE, _A_BENCH) and _is_pokemon(info["raw"]):
        row = inplay_addr.get((owner, area, index))
        if row is not None:
            return row + 1
    if cid > 0:
        zone = _cd_zone(area, owner, my_index)
        if zone is not None:
            row = cd_addr.get((zone, cid))
            if row is not None:
                return row + 1
    if serial > 0:
        row = pk_serial.get(serial)
        if row is not None:
            return row + 1
        key = cd_serial.get(serial)
        if key is not None:
            row = cd_addr.get(key)
            if row is not None:
                return row + 1
    return 0


def _option_ptr2(info, my_index, inplay_addr):
    if info["type"] not in (_OPT_ATTACH, _OPT_EVOLVE):
        return 0
    if info["in_play_area"] not in (_A_ACTIVE, _A_BENCH):
        return 0
    owner = my_index if info["owner"] < 0 else info["owner"]
    row = inplay_addr.get((owner, info["in_play_area"], info["in_play_index"]))
    return 0 if row is None else row + 1


def _option_features(info, opp_active, my_index):
    out = np.zeros(OP_F, np.float32)
    opt_type = info["type"]
    area = info["area"]
    in_play_area = info["in_play_area"]

    out[0:20] = _one_hot(opt_type, N_OPTION_TYPES)
    out[20:33] = _one_hot(area, N_AREAS)
    out[33:46] = _one_hot(in_play_area, N_AREAS)

    owner = info["owner"]
    out[46] = 1.0 if owner == my_index else 0.0
    out[47] = 1.0 if (owner >= 0 and owner != my_index) else 0.0
    out[48] = info["number"] / 10.0
    out[49] = min(max(info["count"], 0), 100) / 100.0
    out[50] = 0.0  # picked flag, filled by the caller

    target = opp_active if opt_type == _OPT_ATTACK else info["target"]
    attack_id = info["attack_id"]
    if attack_id > 0:
        attacker_id = _card_id(info["raw"]) if _is_pokemon(info["raw"]) else 0
        defender_id = _card_id(target) if _is_pokemon(target) else 0
        damage = _attack_damage(attack_id, attacker_id, defender_id) if attacker_id else float(
            ATTACK_DAMAGE[attack_id]
        )
        out[51] = damage / 100.0
        out[52] = float(ATTACK_COST[attack_id].sum()) / 5.0
        defender_hp = _as_int(target.get("hp"), 0) if _is_pokemon(target) else 0
        out[53] = 1.0 if (defender_hp > 0 and damage >= defender_hp) else 0.0

    if _is_pokemon(target):
        hp = _as_int(target.get("hp"), 0)
        max_hp = _as_int(target.get("maxHp"), 0)
        out[54] = (hp / max_hp) if max_hp > 0 else 0.0
        out[55] = float(_energy_avail(target).sum()) / 5.0

    card_id = info["cid"]
    if 0 < card_id < VOCAB_CARDS:
        out[56:63] = _one_hot(int(CARD_TYPE[card_id]), N_CARD_TYPES)
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _empty(stop_ok):
    mask = np.zeros(1, bool)
    mask[0] = bool(stop_ok)
    return {
        "g": np.zeros(G_DIM, np.float32),
        "ctx": np.zeros(CTX_DIM, np.int16),
        "pk_i": np.zeros((0, 4), np.int16),
        "pk_f": np.zeros((0, PK_F), np.float32),
        "cd_i": np.zeros((0, 3), np.int16),
        "op_i": np.zeros((0, 6), np.int16),
        "op_f": np.zeros((0, OP_F), np.float32),
        "mask": mask,
    }


def featurize(obs: dict, picked: list[int], stop_ok: bool, tracker=None) -> dict:
    """Encode one raw observation; never raises (unless ``_DEBUG``)."""
    try:
        return _featurize(obs, picked, stop_ok, tracker)
    except Exception:  # noqa: BLE001 - a bot must never crash on a bad observation
        if _DEBUG:
            raise
        return _empty(stop_ok)


def _featurize(obs, picked, stop_ok, tracker):
    obs = _as_dict(obs)
    cur = _as_dict(obs.get("current"))
    sel = _as_dict(obs.get("select"))
    players = _players(cur)
    my_index = _as_int(cur.get("yourIndex"), 0)
    if my_index not in (0, 1):
        my_index = 0
    if len(players) <= 1:
        my_index = 0
    me = _player(players, my_index)
    opp = _player(players, 1 - my_index)

    picked_list = [p for p in (_as_int(p, -1) for p in _as_list(picked)) if 0 <= p < MAX_OPTIONS]
    picked_set = set(picked_list)
    stop_ok = bool(stop_ok)
    options = _as_list(sel.get("option"))
    n_options = min(len(options), MAX_OPTIONS)

    # -- Pokemon tokens --------------------------------------------------
    pk_rows = []
    pk_dicts = []
    pk_zones = []
    pk_state = []
    inplay_addr = {}
    pk_serial = {}

    def add_pokemon(pokemon, zone, player_state, area, index, owner):
        if pokemon is None or len(pk_rows) >= MAX_PK:
            return
        row = len(pk_rows)
        card_id = _clip_card(_as_int(pokemon.get("id"), 0))
        tools = _as_list(pokemon.get("tools"))
        tool1 = _clip_card(_card_id(_at(tools, 0)))
        tool2 = _clip_card(_card_id(_at(tools, 1)))
        pk_rows.append((card_id, zone, tool1, tool2))
        pk_dicts.append(pokemon)
        pk_zones.append(zone)
        pk_state.append(player_state)
        inplay_addr[(owner, area, index)] = row
        serial = _card_serial(pokemon)
        if serial >= 0:
            pk_serial[serial] = row

    my_active = _first_pokemon(me.get("active"))
    opp_active = _first_pokemon(opp.get("active"))
    add_pokemon(my_active, 1, me, _A_ACTIVE, 0, my_index)
    for position, pokemon in enumerate(_pokemon_list(me.get("bench"))):
        add_pokemon(pokemon, 2, me, _A_BENCH, position, my_index)
    add_pokemon(opp_active, 3, opp, _A_ACTIVE, 0, 1 - my_index)
    for position, pokemon in enumerate(_pokemon_list(opp.get("bench"))):
        add_pokemon(pokemon, 4, opp, _A_BENCH, position, 1 - my_index)

    p_count = len(pk_rows)
    pk_i = np.zeros((p_count, 4), np.int16)
    pk_f = np.zeros((p_count, PK_F), np.float32)
    for row in range(p_count):
        zone = pk_zones[row]
        opposite = opp_active if zone in (1, 2) else my_active
        pk_i[row] = pk_rows[row]
        pk_f[row] = _pokemon_features(pk_dicts[row], zone, pk_state[row], opposite)

    # -- Card tokens -----------------------------------------------------
    cd_counts = {}
    cd_serial = {}

    def add_cd_card(zone, card):
        card_id = _card_id(card)
        if card_id <= 0:
            return
        counter = cd_counts.setdefault(zone, Counter())
        counter[card_id] += 1
        serial = _card_serial(card)
        if serial >= 0:
            cd_serial[serial] = (zone, card_id)

    for card in _as_list(me.get("hand")):
        add_cd_card(5, card)
    for card in _as_list(me.get("discard")):
        add_cd_card(6, card)
    for card in _as_list(opp.get("discard")):
        add_cd_card(7, card)
    for card in _as_list(sel.get("deck")):
        add_cd_card(8, card)
    for card in _as_list(cur.get("looking")):
        add_cd_card(9, card)

    if tracker is not None:
        prizes = tracker.my_prizes
        unseen = dict(tracker.my_unseen)
        if prizes:
            for card_id, count in prizes.items():
                if card_id in unseen:
                    unseen[card_id] -= count
        for card_id, count in unseen.items():
            if card_id > 0 and count > 0:
                cd_counts.setdefault(10, Counter())[_clip_card(card_id)] += int(count)
        if prizes:
            for card_id, count in prizes.items():
                if card_id > 0 and count > 0:
                    cd_counts.setdefault(11, Counter())[_clip_card(card_id)] += int(count)
        for card_id in tracker.opp_hand.values():
            if card_id > 0:
                cd_counts.setdefault(12, Counter())[_clip_card(card_id)] += 1

    cd_rows = []
    for zone in _CD_ZONE_ORDER:
        counter = cd_counts.get(zone)
        if not counter:
            continue
        for card_id in sorted(counter):
            if len(cd_rows) >= MAX_CD:
                break
            cd_rows.append((int(card_id), int(zone), int(counter[card_id])))
        if len(cd_rows) >= MAX_CD:
            break

    c_count = len(cd_rows)
    cd_i = np.zeros((c_count, 3), np.int16)
    cd_addr = {}
    for row, (card_id, zone, copies) in enumerate(cd_rows):
        cd_i[row] = (card_id, zone, copies)
        cd_addr[(zone, card_id)] = row

    # -- Options ---------------------------------------------------------
    op_i = np.zeros((n_options, 6), np.int16)
    op_f = np.zeros((n_options, OP_F), np.float32)
    keys = []
    for index in range(n_options):
        option = options[index] if isinstance(options[index], dict) else {}
        info = _option_info(option, cur, sel, my_index, me, opp)
        ptr1 = _token_ptr(info, my_index, inplay_addr, cd_addr, pk_serial, cd_serial)
        ptr2 = _option_ptr2(info, my_index, inplay_addr)
        op_i[index, 0] = max(min(info["type"], N_OPTION_TYPES - 1), 0)
        op_i[index, 1] = max(min(info["cid"], VOCAB_CARDS - 1), 0)
        op_i[index, 2] = max(min(info["attack_id"], VOCAB_ATTACKS - 1), 0)
        op_i[index, 3] = ptr1
        op_i[index, 4] = ptr2
        op_f[index] = _option_features(info, opp_active, my_index)
        op_f[index, 50] = 1.0 if index in picked_set else 0.0
        holder_ptr = ptr1 if info["type"] in (_OPT_TOOL_CARD, _OPT_ENERGY_CARD) else 0
        keys.append(
            (
                info["type"],
                info["cid"],
                info["area"],
                info["owner"],
                ptr1,
                ptr2,
                holder_ptr,
                info["attack_id"],
                info["number"],
                info["count"],
                info["special"],
            )
        )

    # -- Rep classes / mask ----------------------------------------------
    rep = np.zeros(n_options, np.int16)
    first = {}
    for index in range(n_options):
        if index in picked_set:
            rep[index] = index
            continue
        key = keys[index]
        previous = first.get(key)
        if previous is None:
            first[key] = index
            rep[index] = index
        else:
            rep[index] = previous
    op_i[:, 5] = rep

    mask = np.zeros(n_options + 1, bool)
    for index in range(n_options):
        mask[index] = bool(rep[index] == index and index not in picked_set)
    mask[n_options] = stop_ok

    # -- ctx / global ----------------------------------------------------
    effect = _as_dict(sel.get("effect"))
    context_card = _as_dict(sel.get("contextCard"))
    stadium = _as_dict(_at(_as_list(cur.get("stadium")), 0))
    ctx = np.array(
        [
            max(min(_as_int(sel.get("type"), 0), N_SELECT_TYPES - 1), 0),
            max(min(_as_int(sel.get("context"), 0), N_SELECT_CONTEXTS - 1), 0),
            _clip_card(_as_int(effect.get("id"), 0)),
            _clip_card(_as_int(context_card.get("id"), 0)),
            _clip_card(_as_int(stadium.get("id"), 0)),
            _clip_attack(tracker.my_last_attack if tracker is not None else 0),
            _clip_attack(tracker.opp_last_attack if tracker is not None else 0),
            _clip_card(tracker.opp_supporter if tracker is not None else 0),
        ],
        np.int16,
    )

    g = _global_features(cur, sel, my_index, picked_list, stop_ok, tracker)

    return {
        "g": g,
        "ctx": ctx,
        "pk_i": pk_i,
        "pk_f": pk_f,
        "cd_i": cd_i,
        "op_i": op_i,
        "op_f": op_f,
        "mask": mask,
    }


# ---------------------------------------------------------------------------
# Teacher targets and flat shards
# ---------------------------------------------------------------------------

FLAT_KEYS = ("g", "ctx", "pk_i", "pk_f", "cd_i", "op_i", "op_f")


def class_target(feat, probs65):
    """Fold teacher probabilities over 65 slots onto rep classes + STOP."""
    probs = np.asarray(probs65, np.float32).reshape(-1)
    n_options = int(len(feat["op_i"]))
    out = np.zeros(n_options + 1, np.float32)
    rep = np.asarray(feat["op_i"][:, 5], np.int64) if n_options else np.zeros(0, np.int64)
    limit = min(n_options, max(0, probs.size - 1))
    for index in range(limit):
        out[int(rep[index])] += float(probs[index])
    stop_prob = float(probs[STOP_SLOT]) if probs.size > STOP_SLOT else 0.0
    out[n_options] += stop_prob
    total = float(out.sum())
    if total > 0.0:
        out /= total
    return out


def _empty_packed():
    return {
        "n_pk": np.zeros(0, np.int16),
        "n_cd": np.zeros(0, np.int16),
        "n_op": np.zeros(0, np.int16),
        "g": np.zeros((0, G_DIM), np.float16),
        "ctx": np.zeros((0, CTX_DIM), np.int16),
        "pk_i": np.zeros((0, 4), np.int16),
        "pk_f": np.zeros((0, PK_F), np.float16),
        "cd_i": np.zeros((0, 3), np.int16),
        "op_i": np.zeros((0, 6), np.int16),
        "op_f": np.zeros((0, OP_F), np.float16),
        "op_mask": np.zeros(0, bool),
        "op_target": np.zeros(0, np.float32),
        "stop_ok": np.zeros(0, bool),
        "stop_target": np.zeros(0, np.float32),
    }


def pack(feats, targets=None):
    """Build the flat shard arrays for a list of ``featurize`` outputs."""
    feats = list(feats)
    if not feats:
        return _empty_packed()

    n_pk = np.array([len(f["pk_i"]) for f in feats], np.int16)
    n_cd = np.array([len(f["cd_i"]) for f in feats], np.int16)
    n_op = np.array([len(f["op_i"]) for f in feats], np.int16)

    out = {
        "n_pk": n_pk,
        "n_cd": n_cd,
        "n_op": n_op,
        "g": np.stack([np.asarray(f["g"], np.float32) for f in feats]).astype(np.float16),
        "ctx": np.stack([np.asarray(f["ctx"], np.int16) for f in feats]).astype(np.int16),
        "pk_i": np.concatenate([np.asarray(f["pk_i"], np.int16).reshape(-1, 4) for f in feats]).astype(
            np.int16
        ),
        "pk_f": np.concatenate([np.asarray(f["pk_f"], np.float32).reshape(-1, PK_F) for f in feats]).astype(
            np.float16
        ),
        "cd_i": np.concatenate([np.asarray(f["cd_i"], np.int16).reshape(-1, 3) for f in feats]).astype(
            np.int16
        ),
        "op_i": np.concatenate([np.asarray(f["op_i"], np.int16).reshape(-1, 6) for f in feats]).astype(
            np.int16
        ),
        "op_f": np.concatenate([np.asarray(f["op_f"], np.float32).reshape(-1, OP_F) for f in feats]).astype(
            np.float16
        ),
        "op_mask": np.concatenate([np.asarray(f["mask"], bool)[:-1] for f in feats]).astype(bool),
        "stop_ok": np.array([bool(f["mask"][-1]) for f in feats], bool),
    }

    target_list = list(targets) if targets is not None else None
    if target_list is None:
        out["op_target"] = np.zeros(int(n_op.sum()), np.float32)
        out["stop_target"] = np.zeros(len(feats), np.float32)
    else:
        op_targets = []
        stop_targets = []
        for feat, target in zip(feats, target_list):
            target = np.asarray(target, np.float32).reshape(-1)
            count = len(feat["op_i"])
            if target.size < count + 1:
                padded = np.zeros(count + 1, np.float32)
                padded[: target.size] = target
                target = padded
            op_targets.append(target[:count])
            stop_targets.append(float(target[count]))
        out["op_target"] = (
            np.concatenate(op_targets).astype(np.float32) if op_targets else np.zeros(0, np.float32)
        )
        out["stop_target"] = np.array(stop_targets, np.float32)
    return out


def concat(packed):
    """Concatenate packed dicts (shards) along the sample axis."""
    packed = list(packed)
    if not packed:
        return _empty_packed()
    if len(packed) == 1:
        out = {key: np.array(value) for key, value in packed[0].items()}
        return out

    keys = (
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
    )
    out = {}
    for key in keys:
        if all(key in part for part in packed):
            out[key] = np.concatenate([np.asarray(part[key]) for part in packed])
    for key in ("won", "game"):
        if all(key in part for part in packed):
            out[key] = np.concatenate([np.asarray(part[key]) for part in packed])
    if "beta" in packed[0]:
        out["beta"] = packed[0]["beta"]
    return out
