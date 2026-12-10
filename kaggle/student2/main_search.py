"""Student v2 agent with determinized-rollout search (``search2.py``).

Same bundle as ``bots/student2_hyd/main.py`` plus a directory of known ladder
opponent deck lists (``opp_decks/*.csv``).  At uncertain single-pick decisions
the agent first asks ``search2.choose`` for a search-backed answer; when the
search is not triggered, finishes nothing, or fails, the plain student
decision is used.

Files next to this one: tracker.py, featurizer.py, policy_np.py, decide.py,
search2.py, cards.npz, student.npz, deck.csv and opp_decks/*.csv.
"""
import os
import random
import sys


def _agent_dir():
    # kaggle-environments exec()s main.py without __file__ and with an
    # arbitrary cwd, so fall back to cwd and the documented runtime path.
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

import search2  # noqa: E402
from decide import decide  # noqa: E402
from policy_np import NumpyPolicy  # noqa: E402
from tracker import Tracker  # noqa: E402

DECK = [int(x) for x in open(os.path.join(AGENT_DIR, "deck.csv")).read().split()]
POLICY = NumpyPolicy(os.path.join(AGENT_DIR, "student.npz"))
TRACKER = Tracker(DECK)


def _load_opp_decks(directory):
    """Read every ``*.csv`` deck list in ``directory`` (sorted); [] if absent."""
    out = []
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return out
    for name in names:
        if not name.lower().endswith(".csv"):
            continue
        try:
            cards = [
                int(x)
                for x in open(os.path.join(directory, name)).read().split()
            ]
        except (OSError, ValueError):
            continue
        if cards:
            out.append(cards)
    return out


OPP_DECKS = _load_opp_decks(os.path.join(AGENT_DIR, "opp_decks"))


def _legal_random(sel):
    n = len(sel["option"])
    k = random.randint(sel["minCount"], min(sel["maxCount"], n))
    return sorted(random.sample(range(n), k))


def _valid(sel, ans):
    n = len(sel["option"])
    return (
        isinstance(ans, (list, tuple))
        and len(set(ans)) == len(ans)
        and sel["minCount"] <= len(ans) <= sel["maxCount"]
        and all(isinstance(a, int) and not isinstance(a, bool)
                and 0 <= a < n for a in ans)
    )


def reset():
    """Per-game reset hook used by tools/arena.py."""
    TRACKER.reset()


# NOTE: agent must be the LAST function in this module (the Kaggle runner
# calls the last callable it finds).
def agent(obs):
    if not isinstance(obs, dict):
        return list(DECK)
    TRACKER.update(obs)
    sel = obs.get("select")
    if sel is None:
        # Deck-select call = start of a Kaggle episode (one BO3 match): the
        # search time budget is per episode, inside the 600 s overage clock.
        search2.reset()
        return list(DECK)
    try:
        ans = search2.choose(POLICY, obs, DECK, OPP_DECKS)
        if ans is not None and _valid(sel, ans):
            return [int(a) for a in ans]
    except Exception:  # noqa: BLE001 - search must never break the episode
        pass
    try:
        ans = decide(POLICY, obs, TRACKER)
        if _valid(sel, ans):
            return [int(a) for a in ans]
    except Exception:  # noqa: BLE001 - a crash forfeits the episode
        pass
    return _legal_random(sel)
