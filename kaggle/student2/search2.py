"""Determinized-rollout search on top of the distilled v2 student policy.

At an uncertain single-pick decision on our own turn, ``choose`` compares the
student policy's top-K legal options.  Every option is stepped in the engine's
search simulator on several sampled hidden states, the rest of the game is
played forward with the student policy playing *both* sides, and the leaf is
scored mainly by a prize/damage heuristic (the value head is optional and
off by default: an outcome-trained value head made an earlier search too
passive).

The opponent's hidden zones are determinized from the best-matching known
ladder deck list instead of being filled with our own cards.  Scores are
averaged over determinizations that are shared by all candidates (common
random numbers), and the policy's top choice is only overridden when the best
candidate wins by a margin and enough determinizations finished.

``choose`` never raises: it returns ``None`` whenever the plain student
decision should be used instead (not triggered, no completed determinization,
search disabled or out of budget, or the baseline is still good enough).
The engine SDK is imported lazily so importing this module never fails.
"""

from __future__ import annotations

import os
import random
import time
from collections import Counter
from dataclasses import asdict

import numpy as np

try:  # package import
    from . import featurizer as F
    from .decide import decide, forced_answer
except ImportError:  # pragma: no cover - flat import with the bot dir on sys.path
    import featurizer as F
    from decide import decide, forced_answer

try:  # the runner normally puts vendor/ on sys.path
    from cg import api as _api
except Exception:  # pragma: no cover - resolved lazily by _get_api()
    _api = None


# ---------------------------------------------------------------------------
# Constants (all overridable through the environment)
# ---------------------------------------------------------------------------


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return int(default)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


def _env_contexts(name: str, default: str) -> frozenset:
    raw = os.environ.get(name, default)
    out = set()
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            continue
        try:
            out.add(int(float(part)))
        except (TypeError, ValueError):
            continue
    return frozenset(out)


GAP = _env_float("S2_GAP", 0.3)              # trigger when p1 - p2 < GAP
K = max(1, _env_int("S2_K", 3))              # candidates compared per decision
N_DET = max(1, _env_int("S2_DETS", 6))       # hidden-state determinizations
TIME_BUDGET = max(0.0, _env_float("S2_BUDGET", 1.0))    # seconds per call
GAME_BUDGET = max(0.0, _env_float("S2_GAME_BUDGET", 240.0))  # seconds per episode (BO3)
MARGIN = _env_float("S2_MARGIN", 0.05)       # required edge over the top-1
OFF = _env_int("S2_OFF", 0) != 0             # 1 disables the search entirely
MAX_ROLLOUT_STEPS = max(1, _env_int("S2_MAX_STEPS", 250))
LEAF_W = min(1.0, max(0.0, _env_float("S2_LEAF_W", 0.0)))
HORIZON = str(os.environ.get("S2_HORIZON", "opp")).strip().lower()
if HORIZON not in ("opp", "turn", "game"):
    HORIZON = "opp"
CONTEXTS = _env_contexts("S2_CONTEXTS", "0,3,4,13,15,25,35")

# Diagnostics counters (module level so callers can inspect them).
STATS = {
    "calls": 0,
    "triggered": 0,
    "overrides": 0,
    "dets": 0,
    "errors": 0,
    "total_seconds": 0.0,
    "game_seconds": 0.0,
}

_RNG = random.Random()
_POKEMON_IDS = None
_GAME_SECONDS = 0.0


class _TimeOut(Exception):
    """Raised inside a rollout when the per-call time budget is exhausted."""


# ---------------------------------------------------------------------------
# Engine access
# ---------------------------------------------------------------------------


def _get_api():
    global _api
    if _api is None:
        from cg import api as api  # type: ignore

        _api = api
    return _api


def _end_search(api) -> None:
    try:
        api.search_end()
    except Exception:
        pass


def _pokemon_ids() -> set:
    """Card ids of every Pokemon in the engine's card table (best effort)."""
    global _POKEMON_IDS
    if _POKEMON_IDS is not None:
        return _POKEMON_IDS
    ids: set = set()
    try:
        for card in _get_api().all_card_data():
            if int(getattr(card, "cardType", -1)) == 0:
                ids.add(int(getattr(card, "cardId", 0)))
    except Exception:
        ids = set()
    _POKEMON_IDS = ids
    return ids


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _as_int(value, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _card_id(card) -> int:
    if card is None:
        return 0
    return _as_int(getattr(card, "id", 0), 0)


def _answer_for(slot: int, stop_slot: int) -> list[int]:
    """The engine answer for one candidate slot (STOP is the empty pick)."""
    return [] if int(slot) == int(stop_slot) else [int(slot)]


def _valid_answer(select: dict, answer) -> bool:
    if not isinstance(answer, (list, tuple)):
        return False
    n = len(select.get("option") or [])
    min_count = _as_int(select.get("minCount"), 0)
    max_count = _as_int(select.get("maxCount"), 0)
    if len(answer) < min_count or len(answer) > max_count:
        return False
    seen = set()
    for value in answer:
        if isinstance(value, bool) or not isinstance(value, int):
            return False
        if value < 0 or value >= n or value in seen:
            return False
        seen.add(value)
    return True


def _fallback_answer(select: dict) -> list[int]:
    n = len(select.get("option") or [])
    count = min(max(_as_int(select.get("minCount"), 0), 0), n)
    return list(range(count))


def _policy_answer(policy, obs_dict: dict) -> list[int]:
    """Run the student policy on a state dict, with a legal fallback."""
    select = obs_dict.get("select") or {}
    try:
        answer = decide(policy, obs_dict, None)
    except Exception:
        answer = None
    if not _valid_answer(select, answer):
        answer = _fallback_answer(select)
    return answer


def _stop_ok(select: dict) -> bool:
    """STOP legality for a state with no picks made yet (mirrors ``decide``)."""
    min_count = _as_int(select.get("minCount"), 0)
    max_count = _as_int(select.get("maxCount"), 0)
    return 0 >= min_count and (max_count > 1 or min_count == 0)


# ---------------------------------------------------------------------------
# Determinization
# ---------------------------------------------------------------------------


def _consume_card(card, me: int, pool: Counter, seen: set) -> None:
    """Remove one visible card we own from the unknown-card pool."""
    if card is None:
        return
    serial = getattr(card, "serial", None)
    if serial is not None:
        serial = int(serial)
        if serial in seen:
            return
        seen.add(serial)
    owner = getattr(card, "playerIndex", None)
    if owner is not None and int(owner) != me:
        return
    cid = _card_id(card)
    if cid > 0 and pool.get(cid, 0) > 0:
        pool[cid] -= 1


def _consume_pokemon(pokemon, me: int, pool: Counter, seen: set) -> None:
    """Remove a Pokemon in play and everything attached to it."""
    if pokemon is None:
        return
    # Pokemon carries no playerIndex: anything on our board is ours.
    _consume_card(pokemon, me, pool, seen)
    for attr in ("energyCards", "tools", "preEvolution"):
        for card in getattr(pokemon, attr, None) or []:
            _consume_card(card, me, pool, seen)


def _add_visible(card, counter: Counter, seen: set) -> None:
    """Count one visible opponent card (owner already known)."""
    if card is None:
        return
    serial = getattr(card, "serial", None)
    if serial is not None:
        serial = int(serial)
        if serial in seen:
            return
        seen.add(serial)
    cid = _card_id(card)
    if cid > 0:
        counter[cid] += 1


def _add_visible_pokemon(pokemon, counter: Counter, seen: set) -> None:
    if pokemon is None:
        return
    _add_visible(pokemon, counter, seen)
    for attr in ("energyCards", "tools", "preEvolution"):
        for card in getattr(pokemon, attr, None) or []:
            _add_visible(card, counter, seen)


def _visible_opponent_counts(state, me: int) -> Counter:
    """Visible opponent cards: discard, board, their stadium, revealed prizes."""
    op_index = 1 - me
    op = state.players[op_index]
    counts: Counter = Counter()
    seen: set = set()
    for card in op.discard or []:
        _add_visible(card, counts, seen)
    for pokemon in (op.active or []) + (op.bench or []):
        _add_visible_pokemon(pokemon, counts, seen)
    for card in op.prize or []:
        if card is not None:
            _add_visible(card, counts, seen)
    for card in state.stadium or []:
        if card is not None and _as_int(getattr(card, "playerIndex", -1), -1) == op_index:
            _add_visible(card, counts, seen)
    return counts


def _choose_opp_list(state, me: int, opp_decks: list[list[int]],
                     our_deck: list[int]) -> tuple[list[int], bool]:
    """The known deck list that best matches the opponent's visible cards.

    Returns ``(list, matched)``.  ``matched`` is False when we fall back to
    our own deck (no known lists, or no visible overlap at all).
    """
    if not opp_decks:
        return list(our_deck), False
    visible = _visible_opponent_counts(state, me)
    if not visible:
        return list(our_deck), False
    best = None
    best_score = 0
    for candidate in opp_decks:
        if not candidate:
            continue
        pool = Counter(int(cid) for cid in candidate)
        score = sum(min(count, pool.get(cid, 0)) for cid, count in visible.items())
        if score > best_score:
            best_score = score
            best = candidate
    if best is None or best_score <= 0:
        return list(our_deck), False
    return [int(cid) for cid in best], True


def _pokemon_stand_in(op, my, chosen_list: list[int], our_deck: list[int]) -> int:
    """A Pokemon card id for a face-down opponent Active."""
    ids = _pokemon_ids()
    options = [int(cid) for cid in chosen_list if int(cid) in ids]
    if options:
        return int(_RNG.choice(options))
    # Reference fallback: a visible opponent bench Pokemon, then ours, then
    # any Pokemon from our own list.
    for pokemon in op.bench or []:
        if pokemon is not None:
            return int(pokemon.id)
    for pokemon in (my.active or []) + (my.bench or []):
        if pokemon is not None:
            return int(pokemon.id)
    for cid in our_deck:
        if int(cid) in ids:
            return int(cid)
    if our_deck:
        return int(our_deck[0])
    raise ValueError("no card available to stand in for the opponent Active")


def _pad(pool: list[int], need: int, filler: list[int]) -> list[int]:
    """Pad ``pool`` with copies of ``filler`` until it has ``need`` cards."""
    if need <= len(pool) or not filler:
        return pool
    missing = need - len(pool)
    copies = missing // len(filler) + 1
    return pool + list(filler) * copies


def _sample_hidden(observation, deck: list[int], opp_decks: list[list[int]]):
    """Determinize deck/prize/hand zones for ``search_begin``.

    Returns ``(your_deck, your_prize, opponent_deck, opponent_prize,
    opponent_hand, opponent_active)``.  Our own unknown cards come from our
    deck list minus every card we can see.  The opponent's hidden cards come
    from the best-matching known ladder list (or our own deck when no list
    overlaps with what is visible).
    """
    state = observation.current
    me = int(state.yourIndex)
    my = state.players[me]
    op = state.players[1 - me]
    deck_list = [int(cid) for cid in deck]
    if not deck_list:
        raise ValueError("empty deck list")

    pool = Counter(deck_list)
    seen: set = set()

    for card in my.hand or []:
        _consume_card(card, me, pool, seen)
    for card in my.discard or []:
        _consume_card(card, me, pool, seen)
    for pokemon in (my.active or []) + (my.bench or []):
        _consume_pokemon(pokemon, me, pool, seen)
    for card in my.prize or []:
        _consume_card(card, me, pool, seen)
    for card in state.stadium or []:
        _consume_card(card, me, pool, seen)
    for card in state.looking or []:
        _consume_card(card, me, pool, seen)
    select = observation.select
    if select is not None:
        for card in select.deck or []:
            _consume_card(card, me, pool, seen)

    unknown = [cid for cid, count in pool.items() for _ in range(max(0, int(count)))]

    prize_len = len(my.prize or [])
    deck_count = max(0, _as_int(my.deckCount, 0))
    my_hidden_prizes = sum(1 for card in (my.prize or []) if card is None)
    need_my = my_hidden_prizes + deck_count
    unknown = _pad(unknown, need_my, deck_list)
    _RNG.shuffle(unknown)

    pointer = 0
    my_prize: list[int] = []
    for card in my.prize or []:
        cid = _card_id(card)
        if cid > 0:
            my_prize.append(cid)
        elif pointer < len(unknown):
            my_prize.append(int(unknown[pointer]))
            pointer += 1
        else:
            my_prize.append(int(deck_list[len(my_prize) % len(deck_list)]))
    my_deck = [int(cid) for cid in unknown[pointer:pointer + deck_count]]
    if len(my_prize) < prize_len:  # defensive: engine always exposes the slots
        my_prize += [int(deck_list[i % len(deck_list)]) for i in range(prize_len - len(my_prize))]
    if len(my_deck) < deck_count:
        my_deck += [int(deck_list[i % len(deck_list)]) for i in range(deck_count - len(my_deck))]

    chosen, matched = _choose_opp_list(state, me, opp_decks, deck_list)
    if matched:
        visible = _visible_opponent_counts(state, me)
        chosen_counts = Counter(chosen)
        remaining = [
            cid for cid, count in chosen_counts.items()
            for _ in range(max(0, count - visible.get(cid, 0)))
        ]
    else:
        # Reference fallback: project our own list onto their unknown zones.
        remaining = list(chosen)

    op_prize_len = len(op.prize or [])
    op_hand_len = max(0, _as_int(op.handCount, 0))
    op_deck_len = max(0, _as_int(op.deckCount, 0))
    op_hidden_prizes = sum(1 for card in (op.prize or []) if card is None)
    need_op_hidden = op_hidden_prizes + op_hand_len + op_deck_len
    remaining = _pad(remaining, need_op_hidden, chosen)
    _RNG.shuffle(remaining)

    op_pointer = 0

    def _take(count: int) -> list[int]:
        nonlocal op_pointer
        out = []
        for _ in range(count):
            if op_pointer < len(remaining):
                out.append(int(remaining[op_pointer]))
                op_pointer += 1
            else:
                out.append(int(chosen[op_pointer % len(chosen)]))
                op_pointer += 1
        return out

    op_prize: list[int] = []
    for card in op.prize or []:
        cid = _card_id(card)
        if cid > 0:
            op_prize.append(cid)
        else:
            op_prize.extend(_take(1))
    op_hand = _take(op_hand_len)
    op_deck = _take(op_deck_len)
    if len(op_prize) < op_prize_len:
        op_prize += _take(op_prize_len - len(op_prize))

    opp_active: list[int] = []
    if op.active and op.active[0] is None:
        opp_active = [_pokemon_stand_in(op, my, chosen, deck_list)]

    return my_deck, my_prize, op_deck, op_prize, op_hand, opp_active


# ---------------------------------------------------------------------------
# Leaf evaluation
# ---------------------------------------------------------------------------


def _sigmoid(value: float) -> float:
    if value >= 0.0:
        return float(1.0 / (1.0 + np.exp(-value)))
    exponent = float(np.exp(value))
    return float(exponent / (1.0 + exponent))


def _terminal_score(result: int, me: int) -> float:
    if result == me and result in (0, 1):
        return 1.0
    if result in (0, 1):
        return 0.0
    return 0.5  # draw / unknown outcome


def _damage_sum(player) -> float:
    total = 0.0
    for pokemon in (player.active or []) + (player.bench or []):
        if pokemon is None:
            continue
        max_hp = _as_int(getattr(pokemon, "maxHp", 0), 0)
        if max_hp <= 0:
            continue
        hp = _as_int(getattr(pokemon, "hp", 0), 0)
        total += max(0.0, (max_hp - hp) / float(max_hp))
    return total


def _leaf_score(policy, observation, me: int) -> float:
    """Score a non-terminal leaf in [0, 1] from OUR point of view."""
    current = observation.current
    if current is None:
        return 0.5
    result = _as_int(getattr(current, "result", -1), -1)
    if result >= 0:
        return _terminal_score(result, me)

    players = current.players or []
    if len(players) < 2:
        return 0.5
    mine = players[me]
    opp = players[1 - me]
    prize_diff = len(opp.prize or []) - len(mine.prize or [])
    dmg_diff = _damage_sum(opp) - _damage_sum(mine)
    heuristic = _sigmoid(0.8 * prize_diff + 0.5 * dmg_diff)

    if LEAF_W > 0.0 and _as_int(getattr(current, "yourIndex", -1), -1) == me \
            and observation.select is not None:
        try:
            leaf_dict = asdict(observation)
            stop_ok = _stop_ok(leaf_dict.get("select") or {})
            value = float(policy.value(F.featurize(leaf_dict, [], stop_ok, None)))
            return LEAF_W * value + (1.0 - LEAF_W) * heuristic
        except Exception:
            return heuristic
    return heuristic


def _horizon_reached(current, me: int, root_turn: int) -> bool:
    turn = _as_int(getattr(current, "turn", -1), -1)
    if turn < 0:
        return True
    if HORIZON == "game":
        return False
    if HORIZON == "turn":
        # Play out the rest of our current turn (even if an effect hands a
        # choice to the opponent); the turn counter is the boundary.
        return turn != root_turn
    # "opp": play out the opponent's turn and stop when our next turn starts.
    return turn > root_turn + 1


def _rollout(policy, api, branch, me: int, root_turn: int, deadline: float) -> float:
    """Play the branch forward with the student policy on both sides."""
    state = branch
    steps = 1  # the candidate step itself
    while True:
        observation = state.observation
        current = observation.current
        if current is None:
            return 0.5
        result = _as_int(getattr(current, "result", -1), -1)
        if result >= 0:
            return _terminal_score(result, me)
        if observation.select is None:
            break
        if _horizon_reached(current, me, root_turn):
            break
        if steps >= MAX_ROLLOUT_STEPS:
            break
        if time.perf_counter() >= deadline:
            raise _TimeOut()

        obs_dict = asdict(observation)
        select = obs_dict.get("select") or {}
        answer = _policy_answer(policy, obs_dict)
        try:
            state = api.search_step(state.searchId, answer)
        except Exception:
            fallback = _fallback_answer(select)
            if fallback == answer:
                raise
            state = api.search_step(state.searchId, fallback)
        steps += 1

    return _leaf_score(policy, state.observation, me)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def reset() -> None:
    """New episode (BO3 match): reset the search time budget counter."""
    global _GAME_SECONDS
    _GAME_SECONDS = 0.0
    STATS["game_seconds"] = 0.0


def choose(policy, obs: dict, deck: list[int],
           opp_decks: list[list[int]]) -> list[int] | None:
    """Return a search-backed answer, or ``None`` for the plain student one."""
    STATS["calls"] += 1
    if OFF:
        return None
    try:
        return _choose(policy, obs, deck, opp_decks)
    except Exception:
        STATS["errors"] += 1
        return None


def _trigger_ok(policy, obs: dict, deck: list[int]) -> tuple[bool, int, dict, list[int], int]:
    """Check every pre-condition; also returns the candidate slots."""
    if not isinstance(obs, dict):
        return False, -1, {}, [], -1
    select = obs.get("select")
    current = obs.get("current")
    if not isinstance(select, dict) or not isinstance(current, dict):
        return False, -1, {}, [], -1
    if _as_int(select.get("maxCount"), 0) != 1:
        return False, -1, {}, [], -1
    me = _as_int(current.get("yourIndex"), -1)
    if me not in (0, 1):
        return False, -1, {}, [], -1
    if _as_int(current.get("result"), -1) >= 0:
        return False, -1, {}, [], -1
    if forced_answer(select) is not None:
        return False, -1, {}, [], -1
    if not deck:
        return False, -1, {}, [], -1
    if _as_int(select.get("context"), -1) not in CONTEXTS:
        return False, -1, {}, [], -1
    if _GAME_SECONDS >= GAME_BUDGET:
        return False, -1, {}, [], -1
    if obs.get("search_begin_input") is None:
        return False, -1, {}, [], -1

    min_count = max(0, _as_int(select.get("minCount"), 0))
    stop_ok = min_count == 0
    feat = F.featurize(obs, [], stop_ok, None)
    mask = np.asarray(feat["mask"], bool).reshape(-1)
    n_options = min(len(select.get("option") or []), F.MAX_OPTIONS)
    stop_slot = n_options  # featurizer appends STOP right after the options
    if stop_slot >= mask.size:
        return False, -1, {}, [], -1

    legal = np.flatnonzero(mask)
    if legal.size < 2:
        return False, -1, {}, [], -1
    non_stop = [int(i) for i in legal if int(i) != stop_slot and int(i) < n_options]
    stop_legal = bool(mask[stop_slot])
    if not (len(non_stop) >= 2 or (stop_legal and len(non_stop) >= 1)):
        return False, -1, {}, [], -1

    logits = np.asarray(policy.logits(feat), np.float64).reshape(-1)
    if logits.size != mask.size:
        return False, -1, {}, [], -1
    legal_logits = logits[legal]
    shifted = legal_logits - float(legal_logits.max())
    probs = np.exp(shifted)
    total = float(probs.sum())
    if total <= 0.0:
        return False, -1, {}, [], -1
    probs /= total
    if probs.size < 2:
        return False, -1, {}, [], -1
    top_probs = np.sort(probs)[::-1]
    if float(top_probs[0] - top_probs[1]) >= GAP:
        return False, -1, {}, [], -1

    # Candidates: top-K legal slots by logit.  STOP maps to the empty pick.
    order = legal[np.argsort(-legal_logits)]
    slots = [int(slot) for slot in order[:K]]
    if len(slots) < 2:
        return False, -1, {}, [], -1
    return True, me, feat, slots, stop_slot


def _choose(policy, obs: dict, deck: list[int],
            opp_decks: list[list[int]]) -> list[int] | None:
    global _GAME_SECONDS
    ok, me, _feat, slots, stop_slot = _trigger_ok(policy, obs, deck)
    if not ok:
        return None

    api = _get_api()
    observation = api.to_observation_class(obs)
    root_current = observation.current
    if root_current is None:
        return None
    root_turn = _as_int(root_current.turn, -1)

    baseline = slots[0]
    started = time.perf_counter()
    STATS["triggered"] += 1
    values: dict[int, list[float]] = {slot: [] for slot in slots}
    completed = 0

    try:
        deadline = started + TIME_BUDGET
        for _ in range(N_DET):
            if time.perf_counter() >= deadline:
                break
            try:
                hidden = _sample_hidden(observation, deck, opp_decks)
                root = api.search_begin(observation, *hidden)
            except Exception:
                STATS["errors"] += 1
                break

            det_values: dict[int, float] = {}
            failed = False
            timed_out = False
            try:
                for slot in slots:
                    if time.perf_counter() >= deadline:
                        timed_out = True
                        failed = True
                        break
                    try:
                        branch = api.search_step(
                            root.searchId, _answer_for(slot, stop_slot)
                        )
                        det_values[slot] = _rollout(
                            policy, api, branch, me, root_turn, deadline
                        )
                    except _TimeOut:
                        timed_out = True
                        failed = True
                        break
                    except Exception:
                        STATS["errors"] += 1
                        failed = True
                        break
            finally:
                _end_search(api)

            if timed_out:
                break
            if failed or len(det_values) != len(slots):
                # A broken determinization is dropped for every candidate.
                continue
            completed += 1
            for slot, value in det_values.items():
                values[slot].append(value)

        STATS["dets"] += completed
        if completed < 2 or baseline not in values or not values[baseline]:
            return None

        means: dict[int, float] = {}
        for slot in slots:
            scores = values[slot]
            if scores:
                means[slot] = sum(scores) / len(scores)
        if baseline not in means:
            return None

        best_slot = None
        best_mean = None
        for slot in slots:
            if slot not in means:
                continue
            if best_mean is None or means[slot] > best_mean:
                best_slot = slot
                best_mean = means[slot]
        if best_slot is None or best_slot == baseline:
            return None
        if means[best_slot] - means[baseline] <= MARGIN:
            return None

        STATS["overrides"] += 1
        return _answer_for(best_slot, stop_slot)
    finally:
        elapsed = time.perf_counter() - started
        STATS["total_seconds"] += elapsed
        _GAME_SECONDS += elapsed
        STATS["game_seconds"] = _GAME_SECONDS
