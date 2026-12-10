"""Build ``cards.npz``: the static card/attack tables for the v2 featurizer.

Run once locally (the engine SDK ships the data)::

    .venv/bin/python kaggle/student2/make_cards.py

The file contains

* ``card_static``  float32[VOCAB_CARDS, CARD_STATIC_DIM]
* ``card_type``    int16[VOCAB_CARDS]            (CardType, 0..6)
* ``card_attacks`` int16[VOCAB_CARDS, MAX_ATTACKS] (attack ids, 0 = none)
* ``attack_damage`` float32[VOCAB_ATTACKS]       (raw printed damage)
* ``attack_cost``   float32[VOCAB_ATTACKS, 12]   (energy count per type)

``card_static`` layout (index -> meaning, all values roughly in [0, 4]):

    0      hp / 100
    1      stage / 2                     (0 basic, 1 stage1, 2 stage2)
    2..5   ex / megaEx / tera / aceSpec
    6      prize value / 3               (3 mega, 2 ex, 1 otherwise)
    7      retreat cost / 4
    8..14  one-hot CardType (7)
    15..26 one-hot EnergyType (12)
    27..39 one-hot weakness + 1 (13, 0 = none)
    40..52 one-hot resistance + 1 (13, 0 = none)
    53     has at least one skill

Nothing here is imported by the runtime bot; the featurizer only reads the
generated ``.npz``.
"""

from __future__ import annotations

import os
import sys

import numpy as np

VOCAB_CARDS = 1500
VOCAB_ATTACKS = 1800
MAX_ATTACKS = 4
N_CARD_TYPES = 7
N_ENERGY_TYPES = 12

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
CARD_STATIC_DIM = 54

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
_VENDOR = os.path.join(_ROOT, "vendor")
OUT_PATH = os.path.join(_HERE, "cards.npz")


def _int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _clip_card(card_id):
    if card_id <= 0:
        return 0
    return card_id if card_id < VOCAB_CARDS else VOCAB_CARDS - 1


def _clip_attack(attack_id):
    if attack_id <= 0:
        return 0
    return attack_id if attack_id < VOCAB_ATTACKS else VOCAB_ATTACKS - 1


def build_tables():
    """Read the engine SDK and return the five arrays."""
    if os.path.isdir(_VENDOR) and _VENDOR not in sys.path:
        sys.path.insert(0, _VENDOR)
    from cg.api import all_attack, all_card_data

    static = np.zeros((VOCAB_CARDS, CARD_STATIC_DIM), np.float32)
    # Unknown-but-real card ids still get a sane default prize value.
    static[1:, _S_PRIZE] = 1.0 / 3.0
    ctype = np.zeros(VOCAB_CARDS, np.int16)
    card_attacks = np.zeros((VOCAB_CARDS, MAX_ATTACKS), np.int16)
    damage = np.zeros(VOCAB_ATTACKS, np.float32)
    cost = np.zeros((VOCAB_ATTACKS, N_ENERGY_TYPES), np.float32)

    for card in all_card_data():
        cid = _clip_card(_int(getattr(card, "cardId", 0)))
        if cid <= 0:
            continue
        is_ex = bool(getattr(card, "ex", False))
        is_mega = bool(getattr(card, "megaEx", False))
        prize = 3.0 if is_mega else (2.0 if is_ex else 1.0)
        has_skill = bool(getattr(card, "skills", None))

        static[cid, _S_HP] = _int(getattr(card, "hp", 0)) / 100.0
        static[cid, _S_STAGE] = (
            2.0
            if bool(getattr(card, "stage2", False))
            else (1.0 if bool(getattr(card, "stage1", False)) else 0.0)
        ) / 2.0
        static[cid, _S_EX] = float(is_ex)
        static[cid, _S_MEGA] = float(is_mega)
        static[cid, _S_TERA] = float(bool(getattr(card, "tera", False)))
        static[cid, _S_ACE] = float(bool(getattr(card, "aceSpec", False)))
        static[cid, _S_PRIZE] = prize / 3.0
        static[cid, _S_RETREAT] = _int(getattr(card, "retreatCost", 0)) / 4.0

        ct = _int(getattr(card, "cardType", 0))
        if 0 <= ct < N_CARD_TYPES:
            static[cid, _S_CARDTYPE + ct] = 1.0
        et = _int(getattr(card, "energyType", 0))
        if 0 <= et < N_ENERGY_TYPES:
            static[cid, _S_ENERGY + et] = 1.0

        weakness = getattr(card, "weakness", None)
        if weakness is not None:
            w = _int(weakness, -1)
            if 0 <= w < N_ENERGY_TYPES:
                static[cid, _S_WEAK + w + 1] = 1.0
        resistance = getattr(card, "resistance", None)
        if resistance is not None:
            r = _int(resistance, -1)
            if 0 <= r < N_ENERGY_TYPES:
                static[cid, _S_RES + r + 1] = 1.0

        static[cid, _S_SKILL] = float(has_skill)
        ctype[cid] = min(max(ct, 0), N_CARD_TYPES - 1)

        attacks = getattr(card, "attacks", None) or []
        for slot, attack_id in enumerate(list(attacks)[:MAX_ATTACKS]):
            card_attacks[cid, slot] = _clip_attack(_int(attack_id, 0))

    for attack in all_attack():
        aid = _clip_attack(_int(getattr(attack, "attackId", 0)))
        if aid <= 0:
            continue
        damage[aid] = float(_int(getattr(attack, "damage", 0)))
        for energy in getattr(attack, "energies", None) or []:
            et = _int(energy, -1)
            if 0 <= et < N_ENERGY_TYPES:
                cost[aid, et] += 1.0

    return static, ctype, card_attacks, damage, cost


def main(path=OUT_PATH):
    static, ctype, card_attacks, damage, cost = build_tables()
    meta = {
        "vocab_cards": np.int64(VOCAB_CARDS),
        "vocab_attacks": np.int64(VOCAB_ATTACKS),
        "card_static_dim": np.int64(CARD_STATIC_DIM),
        "max_attacks": np.int64(MAX_ATTACKS),
    }
    with open(path, "wb") as handle:
        np.savez(
            handle,
            card_static=static.astype(np.float32),
            card_type=ctype.astype(np.int16),
            card_attacks=card_attacks.astype(np.int16),
            attack_damage=damage.astype(np.float32),
            attack_cost=cost.astype(np.float32),
            **meta,
        )
    print(f"wrote {path}  cards={VOCAB_CARDS} attacks={VOCAB_ATTACKS}")
    return path


if __name__ == "__main__":
    main()
