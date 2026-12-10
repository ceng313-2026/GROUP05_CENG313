"""Torch model for the student agent (trainable) + NumPy export.

The network scores every legal option of a decision plus a STOP token, and
predicts a win probability for the position. ``policy_np.NumpyPolicy`` runs
the exported weights without torch, so training happens here and play time
uses only NumPy.
"""

from __future__ import annotations

import numpy as np
import torch

try:  # package import
    from . import featurizer as F
except ImportError:  # pragma: no cover - flat import with the dir on sys.path
    import featurizer as F

try:  # package import
    from .policy_np import NumpyPolicy
except ImportError:  # pragma: no cover - flat import with the dir on sys.path
    from policy_np import NumpyPolicy

__all__ = ["StudentNet", "export_numpy", "to_torch", "NumpyPolicy"]


class StudentNet(torch.nn.Module):
    """Policy/value network over featurized PTCG decisions."""

    def __init__(self, card_dim=32, attack_dim=16, hidden=128):
        super().__init__()
        self.card_dim = card_dim
        self.attack_dim = attack_dim
        self.hidden = hidden

        self.card_emb = torch.nn.Embedding(F.VOCAB_CARDS, card_dim, padding_idx=0)
        self.attack_emb = torch.nn.Embedding(F.VOCAB_ATTACKS, attack_dim, padding_idx=0)

        bag_dim = len(F.BAGS) * card_dim
        self.g_trunk = torch.nn.Sequential(
            torch.nn.Linear(F.G_DIM + bag_dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.ReLU(),
        )

        option_dim = F.O_DIM + 2 * card_dim + attack_dim
        self.opt_trunk = torch.nn.Sequential(
            torch.nn.Linear(option_dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.ReLU(),
        )

        # Learned embedding for the STOP slot of multi-select decisions.
        self.stop_token = torch.nn.Parameter(torch.randn(hidden) * 0.02)

        self.scorer = torch.nn.Sequential(
            torch.nn.Linear(3 * hidden, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, 1),
        )
        self.value_head = torch.nn.Linear(hidden, 1)

    # -- pieces -----------------------------------------------------------
    def _bag_features(self, bags):
        """Masked mean of card embeddings per bag -> [B, len(BAGS) * card_dim]."""
        emb = self.card_emb(bags)  # [B, NB, L, C]
        mask = (bags != 0).unsqueeze(-1).to(emb.dtype)  # [B, NB, L, 1]
        summed = (emb * mask).sum(dim=2)  # [B, NB, C]
        counts = mask.sum(dim=2).clamp(min=1.0)  # [B, NB, 1]
        return (summed / counts).flatten(1)

    def forward(self, batch):
        """Args: dict of tensor arrays (see ``to_torch``).

        Returns:
            logits: float32[B, MAX_OPTIONS + 1] (masked slots are -1e9)
            value_logit: float32[B] (logit of P(win))
        """
        g = batch["g"].float()
        bags = batch["bags"].long()

        gh = self.g_trunk(torch.cat([g, self._bag_features(bags)], dim=1))  # [B, H]

        opt = batch["opt"].float()
        card = self.card_emb(batch["opt_card"].long())
        target = self.card_emb(batch["opt_target"].long())
        attack = self.attack_emb(batch["opt_attack"].long())
        oh = self.opt_trunk(torch.cat([opt, card, target, attack], dim=2))  # [B, M, H]

        stop = self.stop_token.view(1, 1, -1).expand(oh.size(0), 1, oh.size(2))
        oh = torch.cat([oh, stop], dim=1)  # [B, M + 1, H]

        gh_slots = gh.unsqueeze(1).expand(-1, oh.size(1), -1)
        z = torch.cat([gh_slots, oh, gh_slots * oh], dim=2)
        logits = self.scorer(z).squeeze(-1)  # [B, M + 1]
        logits = logits.masked_fill(~batch["mask"].bool(), -1e9)

        value_logit = self.value_head(gh).squeeze(-1)
        return logits, value_logit


_FLOAT_KEYS = ("g", "opt")
_LONG_KEYS = ("bags", "opt_card", "opt_target", "opt_attack")
_BOOL_KEYS = ("mask",)


def to_torch(batch_np, device="cpu"):
    """Convert a ``featurizer.stack`` batch (numpy) into torch tensors."""
    out = {}
    for key in _FLOAT_KEYS:
        out[key] = torch.as_tensor(np.asarray(batch_np[key]), dtype=torch.float32, device=device)
    for key in _LONG_KEYS:
        out[key] = torch.as_tensor(np.asarray(batch_np[key]), dtype=torch.long, device=device)
    for key in _BOOL_KEYS:
        out[key] = torch.as_tensor(np.asarray(batch_np[key]), dtype=torch.bool, device=device)
    if "n" in batch_np:
        out["n"] = torch.as_tensor(np.asarray(batch_np["n"]), dtype=torch.long, device=device)
    return out


def export_numpy(model, path):
    """Save ``model`` weights plus the featurizer layout to an ``.npz`` file.

    The file is written to exactly ``path`` (no ``.npz`` suffix added) so that
    ``NumpyPolicy(path)`` can always reload it.
    """
    arrays = {}
    for name, tensor in model.state_dict().items():
        arrays[name] = tensor.detach().cpu().numpy()
    arrays["meta_hidden"] = np.int64(model.hidden)
    arrays["meta_card_dim"] = np.int64(model.card_dim)
    arrays["meta_attack_dim"] = np.int64(model.attack_dim)
    arrays["meta_g_dim"] = np.int64(F.G_DIM)
    arrays["meta_o_dim"] = np.int64(F.O_DIM)
    arrays["meta_max_options"] = np.int64(F.MAX_OPTIONS)
    arrays["meta_bag_len"] = np.int64(F.BAG_LEN)
    arrays["meta_bags"] = np.array(list(F.BAGS))
    with open(path, "wb") as handle:
        np.savez(handle, **arrays)
    return path
