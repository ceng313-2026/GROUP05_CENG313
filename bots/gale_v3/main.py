"""Kaggle entry point for Mega Lopunny / Mega Froslass."""
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

import torch

torch.set_num_threads(1)
_DIR = next(p for p in (Path(globals().get('__file__') or '.').resolve().parent,
                        Path.cwd(), Path('/kaggle_simulations/agent'))
            if (p / 'gale_v3.py').is_file())
_RUNTIME = _DIR if (_DIR / 'model.pt').is_file() else _DIR.parents[1] / 'build/canopy/runtime'
sys.path[:0] = [str(_DIR), str(_RUNTIME), str(_DIR.parent / 'canopy'), str(_DIR.parent / 'gale'), str(_DIR.parent / 'gale_v2')]
from gale_v3 import GaleV3

_BOT = GaleV3(_RUNTIME, _DIR/'deck.csv')


def reset():
    _BOT.reset()


def agent(obs):
    if is_dataclass(obs):
        obs = asdict(obs)
    return _BOT(obs)
