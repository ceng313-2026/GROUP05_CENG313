"""Student v2 agent: our own policy network (distilled from a teacher) in NumPy.

Files next to this one (copied from the pipeline's ``final/`` bundle):
tracker.py, featurizer.py, policy_np.py, decide.py, cards.npz, student.npz,
deck.csv.  A module-level ``Tracker`` follows our seat and is updated on every
call; ``reset()`` is the per-game hook the arena invokes.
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

from decide import decide  # noqa: E402
from policy_np import NumpyPolicy  # noqa: E402
from tracker import Tracker  # noqa: E402

DECK = [int(x) for x in open(os.path.join(AGENT_DIR, "deck.csv")).read().split()]
POLICY = NumpyPolicy(os.path.join(AGENT_DIR, "student.npz"))
TRACKER = Tracker(DECK)


def _legal_random(sel):
    n = len(sel["option"])
    k = random.randint(sel["minCount"], min(sel["maxCount"], n))
    return sorted(random.sample(range(n), k))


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
        return list(DECK)
    try:
        ans = decide(POLICY, obs, TRACKER)
        n = len(sel["option"])
        if (len(set(ans)) == len(ans) and sel["minCount"] <= len(ans) <= sel["maxCount"]
                and all(0 <= a < n for a in ans)):
            return [int(a) for a in ans]
    except Exception:  # noqa: BLE001 - a crash forfeits the episode
        pass
    return _legal_random(sel)
