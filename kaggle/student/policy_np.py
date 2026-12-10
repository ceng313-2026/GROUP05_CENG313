"""NumPy-only inference for the exported student network.

This module must never import torch: the competition bot ships with NumPy
only. It loads the ``.npz`` written by ``policy_net.export_numpy`` and
reproduces the torch forward pass bit-for-bit within float tolerance.
"""

from __future__ import annotations

import numpy as np

try:  # package import
    from . import featurizer as F
except ImportError:  # pragma: no cover - flat import with the dir on sys.path
    import featurizer as F


def _relu(x):
    return np.maximum(x, 0.0)


class NumpyPolicy:
    """Forward pass of ``StudentNet`` in pure NumPy."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            w = {key: np.array(data[key]) for key in data.files}

        self.card_dim = int(w["meta_card_dim"])
        self.attack_dim = int(w["meta_attack_dim"])
        self.hidden = int(w["meta_hidden"])

        expected = {
            "meta_g_dim": F.G_DIM,
            "meta_o_dim": F.O_DIM,
            "meta_max_options": F.MAX_OPTIONS,
            "meta_bag_len": F.BAG_LEN,
        }
        for key, value in expected.items():
            if int(w[key]) != value:
                raise ValueError(
                    f"weight file {key}={int(w[key])} does not match featurizer {value}"
                )
        if [str(b) for b in np.atleast_1d(w["meta_bags"])] != list(F.BAGS):
            raise ValueError("weight file bag order does not match featurizer.BAGS")

        self._w = w

    # -- helpers ----------------------------------------------------------
    def _linear(self, x, name):
        return x @ self._w[name + ".weight"].T + self._w[name + ".bias"]

    def _trunk(self, x, name):
        h = _relu(self._linear(x, name + ".0"))
        return _relu(self._linear(h, name + ".2"))

    def _bag_features(self, bags):
        """Masked mean of card embeddings per bag, flattened."""
        emb = self._w["card_emb.weight"]
        ids = np.clip(np.asarray(bags, np.int64), 0, F.VOCAB_CARDS - 1)
        vectors = emb[ids]                                   # [NB, L, C]
        mask = (ids != 0).astype(np.float32)[..., None]      # [NB, L, 1]
        counts = np.maximum(mask.sum(axis=1), 1.0)           # [NB, 1]
        means = (vectors * mask).sum(axis=1) / counts        # [NB, C]
        return means.reshape(-1).astype(np.float32)

    def _global_hidden(self, feat):
        g = np.asarray(feat["g"], np.float32).reshape(-1)
        x = np.concatenate([g, self._bag_features(feat["bags"])])
        return self._trunk(x, "g_trunk")                     # [H]

    # -- public API -------------------------------------------------------
    def logits(self, feat):
        """Return float32[MAX_OPTIONS + 1] masked logits for one featurize()."""
        gh = self._global_hidden(feat)                       # [H]

        card_emb = self._w["card_emb.weight"]
        attack_emb = self._w["attack_emb.weight"]

        opt = np.asarray(feat["opt"], np.float32)
        cards = card_emb[np.clip(np.asarray(feat["opt_card"], np.int64), 0, F.VOCAB_CARDS - 1)]
        targets = card_emb[np.clip(np.asarray(feat["opt_target"], np.int64), 0, F.VOCAB_CARDS - 1)]
        attacks = attack_emb[
            np.clip(np.asarray(feat["opt_attack"], np.int64), 0, F.VOCAB_ATTACKS - 1)
        ]

        x = np.concatenate([opt, cards, targets, attacks], axis=1)
        oh = self._trunk(x, "opt_trunk")                     # [M, H]
        stop = np.asarray(self._w["stop_token"], np.float32).reshape(1, -1)
        oh = np.concatenate([oh, stop], axis=0).astype(np.float32)   # [M+1, H]

        gh_rep = np.broadcast_to(gh, oh.shape)
        z = np.concatenate([gh_rep, oh, gh_rep * oh], axis=1)
        h = _relu(self._linear(z, "scorer.0"))
        out = self._linear(h, "scorer.2").reshape(-1).astype(np.float32)

        mask = np.asarray(feat["mask"], bool)
        out[~mask] = np.float32(-1e9)
        return out

    def value(self, feat):
        """Return P(win) for one featurize() output."""
        gh = self._global_hidden(feat)
        z = float(self._linear(gh, "value_head").reshape(-1)[0])
        if z >= 0:
            return 1.0 / (1.0 + np.exp(-z))
        e = np.exp(z)
        return float(e / (1.0 + e))
