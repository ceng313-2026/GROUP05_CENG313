"""Kaggle entry point for the plain Dragapult benchmark control."""
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

import torch

torch.set_num_threads(1)
_DIR = next(p for p in (Path(globals().get('__file__') or '.').resolve().parent,
                        Path.cwd(), Path('/kaggle_simulations/agent'))
            if (p / 'deck.csv').is_file())
_RUNTIME = _DIR if (_DIR / 'model.pt').is_file() else _DIR.parents[1] / 'build/canopy/runtime'
sys.path[:0] = [str(_DIR), str(_RUNTIME), str(_DIR.parent / 'canopy')]
from canopy_policy import Canopy

_BOT = Canopy(_RUNTIME, _DIR/'deck.csv', tactics=False)


def reset():
    _BOT.reset()


def agent(obs):
    if is_dataclass(obs):
        obs = asdict(obs)
    return _BOT(obs)
