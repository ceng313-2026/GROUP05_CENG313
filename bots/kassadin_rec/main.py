"""Kaggle-format agent: PPO token-transformer play (ptcg.rl.search_agent).

Two builds share this file byte-for-byte:

- greedy (no ``search.json``): ``SearchAgent(cfg=None)``, which degrades to
  the pure policy — sequential pick + STOP decomposition, no search;
  ``temp=0.0`` so every move is the argmax. One to a few CPU forwards per
  decision. This is the shipped "kassadin" control.
- search (``search.json`` next to this file, or ``PTCG_SEARCH_JSON``): the
  same policy with the SDK search enabled. The JSON's keys that name a
  ``SearchCfg`` field build the search config; the remaining keys are
  operational knobs (``budget_s``, ``reserve_s``) used to cap the wall
  clock of a single searched decision.

Budget: ``budget_s`` is spread over the remaining overage time as
``min(budget_s, (rot - reserve_s) / 60)`` so the search cannot burn the
whole clock on the first decisions, and ``rot < reserve_s`` passes
``budget_s=0`` — SearchAgent then answers with the pure policy.

Rejection guard: obs["logs"] is the delta since the last ACCEPTED
selection; the runner re-delivers a byte-identical obs on a true
rejection. Same-signature select with changed logs -> legitimate
re-present -> normal policy answer; unchanged logs -> policy answer unless
it repeats one already tried for this select, else _recover enumeration.
A true rejection never sees a repeated answer (no reject loops).

Time budget: remainingOverageTime below 30 s switches to zero-model-cost
legal answers. Any internal failure degrades to a legal random answer (an
invalid answer or crash forfeits the episode; a bad-but-legal answer does
not).

Telemetry: STATS counts decisions / searched decisions / search seconds.
With ``PTCG_STATS_FILE`` set, one JSON line per episode is appended at the
next episode start and at interpreter exit.
"""
import atexit
import json
import os
import random
import sys
import time

_LOAD_T0 = time.time()


def _agent_dir():
    """kaggle-environments exec()s this file WITHOUT defining __file__
    and with an arbitrary cwd (its loader only appends the agent dir to
    sys.path) — so resolve our data dir the way the official sample
    does: try __file__ if it exists, then cwd, then the documented
    absolute runtime location."""
    try:
        d = os.path.dirname(os.path.abspath(__file__))  # noqa: F821
        if os.path.exists(os.path.join(d, "deck.csv")):
            return d
    except NameError:
        pass
    if os.path.exists("deck.csv"):
        return os.getcwd()
    return "/kaggle_simulations/agent"


AGENT_DIR = _agent_dir()
if AGENT_DIR not in sys.path:
    sys.path.insert(0, AGENT_DIR)

import torch

torch.set_num_threads(2)   # container: ~1.6 vCPU

from ptcg.rl.search_agent import SearchAgent, SearchCfg
from ptcg.tracker import InfoTracker

# Attention heads the SHIPPED checkpoint was trained with. Width, depth and
# ffn are recovered from the weights, but heads cannot be (the projections are
# d x d whatever the head count) and a wrong value loads SILENTLY and computes
# different attention. tools/make_opponents.sh stamps this line via HEADS=<n>.
HEADS = 8


def _load_search():
    """(SearchCfg | None, raw dict) from search.json / PTCG_SEARCH_JSON.

    No file -> (None, {}): the greedy build, byte-identical to the shipped
    cfg=None agent. Unknown keys are dropped, so one JSON can carry both the
    SearchCfg fields and the operational knobs (budget_s, reserve_s)."""
    env = os.environ.get("PTCG_SEARCH_JSON")
    path = env or os.path.join(AGENT_DIR, "search.json")
    if not os.path.exists(path):
        if env:
            raise FileNotFoundError(f"PTCG_SEARCH_JSON={env}: no such file")
        return None, {}
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    names = set(getattr(SearchCfg, "__dataclass_fields__", {}))
    return SearchCfg(**{k: v for k, v in raw.items() if k in names}), raw


CFG, CFG_RAW = _load_search()
# data_dir is the bundle's data/ folder: SearchAgent resolves its opponent
# guess pool as data/guess_pool/*.csv and the damage table as
# data/EN_Card_Data.csv, next to the tables every bundle already ships there
# (embed_pca.npz, lingering_effects.json). The greedy build just never reads
# the pool (cfg=None).
DATA_DIR = os.path.join(AGENT_DIR, "data")
# Expert-iteration collection runs use PTCG_TEMP to sample the played
# move (rollouts pin their own temp); default 0 keeps the greedy build
# byte-identical to the shipped kassadin agent.
TEMP = float(os.environ.get("PTCG_TEMP", "0") or 0.0)
SA = SearchAgent(os.path.join(AGENT_DIR, "model.pt"),
                 os.path.join(AGENT_DIR, "deck.csv"),
                 cfg=CFG, seed=0, device="cpu", data_dir=DATA_DIR,
                 heads=HEADS, temp=TEMP)
DECK = list(SA.deck)

SEARCH = {
    "on": CFG is not None,
    "budget_s": float(CFG_RAW.get("budget_s", 2.0)),    # cap per decision
    "reserve_s": float(CFG_RAW.get("reserve_s", 30.0)),  # clock held back
}

# internal overage estimate for hosts that omit remainingOverageTime
# (local validation); kaggle's own number is preferred when present
ROT = {"est": 600.0, "boot": False}

STATS = {"decisions": 0, "searched": 0, "search_s": 0.0, "max_s": 0.0}
STATS_PATH = os.environ.get("PTCG_STATS_FILE")


def _flush_stats():
    """Append the finished episode's line and reset the counters."""
    if not STATS_PATH or not STATS["decisions"]:
        return
    try:
        with open(STATS_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"pid": os.getpid(), **STATS}) + "\n")
    except OSError:
        pass
    STATS.update(decisions=0, searched=0, search_s=0.0, max_s=0.0)


atexit.register(_flush_stats)


def _legal_random(sel):
    n = len(sel["option"])
    k = random.randint(sel["minCount"], min(sel["maxCount"], n))
    return sorted(random.sample(range(n), k))


def _sel_sig(obs):
    """Cheap identity for a select. A re-presented signature is EITHER
    a rejected answer (runner has no retry guard — a repeated identical
    answer would loop until clock death) OR a legitimate identical
    re-present after an accepted answer; obs["logs"] advancement
    separates the two (see module docstring)."""
    sel = obs["select"]
    cur = obs["current"]
    return (cur.get("turn"), cur.get("yourIndex"), sel.get("type"),
            sel.get("context"), len(sel.get("option") or []),
            sel.get("minCount"), sel.get("maxCount"),
            json.dumps(sel.get("option"), sort_keys=True)[:600])


REJ = {"sig": None, "tried": []}
GAME = {"round": None}
LAST = {"sig": None, "logs": None}   # previous presentation (sig, logs-json)
GUARD = {"fresh": 0, "repeat_policy": 0, "repeat_recover": 0, "panic": 0}


def _recover(sel):
    """Previous answer(s) to this exact select were rejected: produce a
    legal answer we have NOT tried yet, escalating from policy-shaped
    picks to plain option enumeration to random."""
    n = len(sel["option"])
    lo = max(sel["minCount"], 1)   # empty submits are the known reject
    for k in range(lo, min(sel["maxCount"], n) + 1):
        for start in range(n):
            cand = sorted((start + j) % n for j in range(k))
            if len(set(cand)) == k and cand not in REJ["tried"]:
                return cand
    return _legal_random(sel)      # exhausted: last resort


def _budget(rot):
    """Wall-clock allowance for THIS decision out of the overage clock.

    Spreads (rot - reserve_s) over the ~60 decisions left in the episode so
    a grindy game cannot spend the whole clock on the first searches. Below
    the reserve, 0 — SearchAgent then answers with the pure policy."""
    if rot < SEARCH["reserve_s"]:
        return 0.0
    return min(SEARCH["budget_s"], max(0.0, (rot - SEARCH["reserve_s"]) / 60.0))


def _answer(obs_dict, rot):
    """Policy answer, or budgeted search answer when the build has search."""
    if not SEARCH["on"]:
        return SA.agent(obs_dict)
    b = _budget(rot)
    t0 = time.time()
    ans = SA.agent(obs_dict, budget_s=b)
    if b > 0.0:                 # the search machinery was offered time
        dt = time.time() - t0
        STATS["searched"] += 1
        STATS["search_s"] += dt
        STATS["max_s"] = max(STATS["max_s"], dt)
    return ans


def agent(obs_dict: dict) -> list[int]:
    t0 = time.time()
    if obs_dict.get("select") is None:
        # episode start: close out the PREVIOUS episode, then hand over the
        # deck and reset per-episode state
        _flush_stats()
        REJ["sig"], REJ["tried"] = None, []
        LAST["sig"], LAST["logs"] = None, None
        ROT["est"] = 600.0
        GAME["round"] = None
        if not ROT["boot"]:      # module import + model load bill
            ROT["est"] -= time.time() - _LOAD_T0
            ROT["boot"] = True
        ans = SA.agent(obs_dict)          # resets SA tracker, returns deck
        ROT["est"] -= time.time() - t0
        return list(ans)
    sel = obs_dict["select"]
    # 33 port: best of three in one episode; a new game starts when current.round changes
    rd = (obs_dict.get("current") or {}).get("round")
    if rd != GAME["round"]:
        if GAME["round"] is not None:
            SA.end_game()          # PTCG_RECORD_DIR: flush the finished round
            SA.tracker = InfoTracker(SA.deck); SA.forced_run = 0
            LAST["sig"], LAST["logs"] = None, None; REJ["sig"], REJ["tried"] = None, []
        GAME["round"] = rd
    # 33 r2e: the model's tables cover the Playground pool; no observation remap
    try:
        rot = obs_dict.get("remainingOverageTime")
        if rot is None:
            rot = ROT["est"]
        STATS["decisions"] += 1
        sig = _sel_sig(obs_dict)
        logs_j = json.dumps(obs_dict.get("logs") or [], sort_keys=True)
        represented = sig == LAST["sig"]
        # accepted answers always advance obs["logs"] (delta since last
        # ACCEPTED selection); a rejection re-delivers them verbatim
        advanced = represented and logs_j != LAST["logs"]
        LAST["sig"], LAST["logs"] = sig, logs_j
        if not represented or advanced:
            REJ["sig"], REJ["tried"] = sig, []   # fresh decision instance
        # possible true rejection: same sig, logs did not advance
        ambiguous = represented and not advanced and bool(REJ["tried"])
        if rot < 30:
            # panic valve: stop paying for forwards, answer legally
            # (recover still wins there — reject loops must break even
            # during clock death)
            GUARD["panic"] += 1
            ans = _recover(sel) if ambiguous else _legal_random(sel)
        elif not represented:
            GUARD["fresh"] += 1
            ans = _answer(obs_dict, rot)
        else:
            # re-presented sig: same answer path (search is budgeted, so a
            # duplicate presentation cannot double-spend the clock)
            ans = _answer(obs_dict, rot)
            if ambiguous and ans in REJ["tried"]:
                # policy wants a possibly-rejected answer: never repeat
                ans = _recover(sel)
                GUARD["repeat_recover"] += 1
            else:
                GUARD["repeat_policy"] += 1
        # 33 choice variant: force the first/second answer (IS_FIRST = 41; option type 1 = YES = go first)
        if sel.get("context") == 41:
            _want = 1
            _idx = [i for i, o in enumerate(sel.get("option") or []) if o.get("type") == _want]
            if _idx:
                ans = [_idx[0]]
        REJ["tried"].append(ans)
        ROT["est"] -= time.time() - t0
        return ans
    except Exception:
        if os.environ.get("PTCG_STRICT"):
            raise
        if os.environ.get("PTCG_DEBUG"):
            import traceback
            traceback.print_exc()
        try:
            return _legal_random(sel)
        except Exception:
            return [0] if sel.get("option") else []
