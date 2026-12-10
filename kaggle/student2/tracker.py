"""Hidden-information tracker for the v2 student agent (NumPy/stdlib only).

``Tracker`` remembers everything the raw observations do not state directly:

* ``my_unseen``  - the multiset of our own deck cards whose location is still
  unknown (our deck list minus every own card that is visible somewhere);
* ``my_prizes``  - the exact face-down prize cards once they can be deduced
  (a full own-deck listing plus a matching unseen count), then maintained from
  prize-take logs;
* ``opp_hand``   - opponent hand serials revealed by ``MOVE_CARD`` logs;
* the last attack ids and the last supporter cards of both players.

``update(obs)`` must be called once for every observation of our seat, before
``featurize``.  It resets itself when a new game starts (no ``select`` /
``current``), when ``current["round"]`` changes (the key may be absent), or
when the turn counter goes backwards.  It never raises.
"""

from __future__ import annotations

import os
from collections import Counter

import numpy as np

__all__ = ["Tracker"]

_HERE = os.path.dirname(os.path.abspath(__file__))
_CARDS_NPZ = os.path.join(_HERE, "cards.npz")

# CardType.SUPPORTER
_SUPPORTER = 3

# SelectData.type MAIN and SelectContext.MAIN
_LOG_MOVE_CARD = 6
_LOG_PLAY = 10
_LOG_ATTACH = 11
_LOG_EVOLVE = 12
_LOG_ATTACK = 15

# AreaType values used here.
_AREA_DECK = 1
_AREA_HAND = 2
_AREA_DISCARD = 3
_AREA_ACTIVE = 4
_AREA_BENCH = 5
_AREA_PRIZE = 6
_AREA_STADIUM = 7
_AREA_LOOKING = 12


def _as_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_list(value):
    return value if isinstance(value, (list, tuple)) else []


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def _at(seq, index):
    if not isinstance(seq, (list, tuple)) or index < 0 or index >= len(seq):
        return None
    return seq[index]


def _card_id(card):
    if not isinstance(card, dict):
        return 0
    cid = _as_int(card.get("id"), 0)
    return cid if cid > 0 else 0


def _card_serial(card):
    if not isinstance(card, dict):
        return -1
    return _as_int(card.get("serial"), -1)


def _load_card_types():
    try:
        with np.load(_CARDS_NPZ, allow_pickle=False) as data:
            table = np.asarray(data["card_type"], np.int16)
        return table
    except Exception:  # noqa: BLE001 - tracker must work without the table
        return np.zeros(1, np.int16)


def _is_pokemon(value):
    return isinstance(value, dict) and ("hp" in value or "maxHp" in value)


class Tracker:
    """Per-game hidden-state tracker for one seat."""

    def __init__(self, deck):
        deck = list(deck or [])
        self.deck = [_as_int(card, 0) for card in deck]
        self._deck_counts = Counter(card for card in self.deck if card > 0)
        self._card_types = _load_card_types()
        self.reset()

    # -- state ------------------------------------------------------------
    def reset(self):
        """Forget everything learned and restart from the deck list."""
        self._my_index = None
        self._round = None
        self._turn = None
        self._started = False
        self.my_unseen = dict(self._deck_counts)
        self.my_prizes = None
        self.opp_hand = {}
        self.my_last_attack = 0
        self.opp_last_attack = 0
        self.my_supporter = 0
        self.opp_supporter = 0

    # -- public API -------------------------------------------------------
    def update(self, obs):
        """Consume one observation of our seat.  Never raises."""
        try:
            self._update(obs)
        except Exception:  # noqa: BLE001 - a tracker must never crash a bot
            pass

    # -- internals --------------------------------------------------------
    def _is_supporter(self, card_id):
        if 0 <= card_id < len(self._card_types):
            return int(self._card_types[card_id]) == _SUPPORTER
        return False

    def _update(self, obs):
        if not isinstance(obs, dict):
            return
        select = obs.get("select")
        current = obs.get("current")
        if not isinstance(select, dict) or not isinstance(current, dict):
            self.reset()
            return

        players = current.get("players")
        if not isinstance(players, (list, tuple)) or len(players) < 2:
            return

        my_index = _as_int(current.get("yourIndex"), 0)
        if my_index not in (0, 1):
            my_index = 0
        turn = _as_int(current.get("turn"), 0)
        round_key = current.get("round", None)

        # New game, different seat, new round, or turn went backwards.
        restart = False
        if self._started and self._my_index is not None and self._my_index != my_index:
            restart = True
        if round_key is not None and self._round is not None:
            if _as_int(round_key, -1) != self._round:
                restart = True
        if self._turn is not None and turn < self._turn:
            restart = True
        if restart:
            self.reset()

        self._started = True
        self._my_index = my_index
        if round_key is not None:
            self._round = _as_int(round_key, -1)
        self._turn = turn

        my = _as_dict(_at(players, my_index))
        self._process_logs(obs.get("logs"), my_index)
        self._recompute(current, select, my_index, my)

    # -- logs -------------------------------------------------------------
    def _take_prize(self, card_id):
        if self.my_prizes is None:
            return
        if card_id <= 0:
            # A face-down prize left the prize area without its identity: we
            # can no longer claim to know the prizes exactly.
            self.my_prizes = None
            return
        remaining = dict(self.my_prizes)
        if remaining.get(card_id, 0) > 0:
            if remaining[card_id] <= 1:
                del remaining[card_id]
            else:
                remaining[card_id] -= 1
            self.my_prizes = remaining

    def _process_logs(self, logs, my_index):
        opp_index = 1 - my_index
        for log in _as_list(logs):
            if not isinstance(log, dict):
                continue
            log_type = _as_int(log.get("type"), -1)
            player = log.get("playerIndex")
            player = None if player is None else _as_int(player, -1)
            serial = _as_int(log.get("serial"), 0)
            card_id = _as_int(log.get("cardId"), 0)

            if log_type == _LOG_MOVE_CARD:
                from_area = _as_int(log.get("fromArea"), -1)
                to_area = _as_int(log.get("toArea"), -1)
                if player == opp_index:
                    if to_area == _AREA_HAND and from_area != _AREA_HAND:
                        if serial > 0 and card_id > 0:
                            self.opp_hand[serial] = card_id
                    elif from_area == _AREA_HAND and to_area != _AREA_HAND and serial > 0:
                        self.opp_hand.pop(serial, None)
                elif player == my_index:
                    if from_area == _AREA_PRIZE and to_area != _AREA_PRIZE:
                        self._take_prize(card_id)

            elif log_type == _LOG_PLAY:
                if player == opp_index and serial > 0:
                    self.opp_hand.pop(serial, None)
                if card_id > 0 and self._is_supporter(card_id):
                    if player == my_index:
                        self.my_supporter = card_id
                    elif player == opp_index:
                        self.opp_supporter = card_id

            elif log_type in (_LOG_ATTACH, _LOG_EVOLVE):
                if player == opp_index and serial > 0:
                    self.opp_hand.pop(serial, None)

            elif log_type == _LOG_ATTACK:
                attack_id = _as_int(log.get("attackId"), 0)
                if player == my_index:
                    self.my_last_attack = attack_id
                elif player == opp_index:
                    self.opp_last_attack = attack_id

    # -- visible own cards / unseen ---------------------------------------
    def _own_visible(self, current, select, my_index, my):
        """Map ``serial -> card_id`` for every own card visible right now."""
        visible = {}

        def add(card):
            if not isinstance(card, dict):
                return
            cid = _card_id(card)
            if cid <= 0:
                return
            serial = _card_serial(card)
            if serial >= 0:
                visible[serial] = cid

        for card in _as_list(my.get("hand")):
            add(card)

        pokemon_lists = [_as_list(my.get("active")), _as_list(my.get("bench"))]
        for pokemon_list in pokemon_lists:
            for pokemon in pokemon_list:
                if not _is_pokemon(pokemon):
                    continue
                add(pokemon)
                for key in ("energyCards", "tools", "preEvolution"):
                    for card in _as_list(pokemon.get(key)):
                        add(card)

        for card in _as_list(my.get("discard")):
            add(card)
        for card in _as_list(my.get("prize")):
            add(card)  # face-up own prizes only (None entries are hidden)

        for card in _as_list(current.get("stadium")):
            if isinstance(card, dict) and _as_int(card.get("playerIndex"), -1) == my_index:
                add(card)

        for card in _as_list(current.get("looking")):
            if isinstance(card, dict):
                owner = card.get("playerIndex")
                if owner is None or _as_int(owner, -1) == my_index:
                    add(card)

        deck = select.get("deck")
        deck_is_ours = self._deck_is_ours(select, my_index)
        if deck_is_ours:
            for card in _as_list(deck):
                add(card)

        effect = select.get("effect")
        if isinstance(effect, dict):
            owner = _as_int(effect.get("playerIndex"), -1)
            serial = _card_serial(effect)
            if owner == my_index and serial not in visible:
                add(effect)

        return visible

    @staticmethod
    def _deck_is_ours(select, my_index):
        if select.get("deck") is None:
            return False
        for option in _as_list(select.get("option")):
            if not isinstance(option, dict):
                continue
            if _as_int(option.get("area"), -1) == _AREA_DECK:
                owner = option.get("playerIndex")
                if owner is not None and _as_int(owner, -1) != my_index:
                    return False
        # Options stripped of playerIndex still point at our own deck.
        return True

    def _recompute(self, current, select, my_index, my):
        visible = self._own_visible(current, select, my_index, my)
        visible_counts = Counter(visible.values())

        unseen = {}
        for card_id, total in self._deck_counts.items():
            remaining = total - visible_counts.get(card_id, 0)
            if remaining > 0:
                unseen[card_id] = remaining
        self.my_unseen = unseen

        # Learn the exact prizes when the whole own deck is laid out and the
        # remaining unseen cards are exactly the face-down prizes.
        deck = select.get("deck")
        deck_count = _as_int(my.get("deckCount"), -1)
        prize_list = _as_list(my.get("prize"))
        face_down = sum(1 for card in prize_list if not isinstance(card, dict))
        if (
            self._deck_is_ours(select, my_index)
            and isinstance(deck, (list, tuple))
            and deck_count >= 0
            and len(deck) == deck_count
            and face_down > 0
            and sum(unseen.values()) == face_down
        ):
            self.my_prizes = dict(unseen)

        # Drop revealed opponent hand cards that are no longer in hand.  The
        # engine also reports the hand size, which is a safe sanity bound.
        opp = _as_dict(_at(_as_list(current.get("players")), 1 - my_index))
        hand_count = _as_int(opp.get("handCount"), -1)
        if hand_count >= 0 and len(self.opp_hand) > hand_count:
            # We lost track of which serial left; keep the first cards only so
            # the reported hand never looks larger than it is.
            for serial in list(self.opp_hand.keys())[: len(self.opp_hand) - hand_count]:
                self.opp_hand.pop(serial, None)
