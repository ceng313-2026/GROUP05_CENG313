"""NumPy-only inference for the exported v2 student network.

This module never imports torch: the competition bot ships with NumPy only.
It loads the ``.npz`` written by ``policy_net.export_numpy`` and reproduces the
torch forward pass within float tolerance (``< 1e-3`` on the logits).
"""

from __future__ import annotations

import numpy as np

try:  # package import
    from . import featurizer as F
except ImportError:  # pragma: no cover - flat import with the dir on sys.path
    import featurizer as F

__all__ = ["NumpyPolicy"]

_LN_EPS = 1e-5


def _relu(x):
    return np.maximum(x, 0.0)


def _softmax(scores):
    shifted = scores - scores.max(axis=-1, keepdims=True)
    weights = np.exp(shifted)
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights


class NumpyPolicy:
    """Forward pass of ``StudentNet`` in pure NumPy."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.w = {key: np.array(data[key]) for key in data.files}

        self.d = int(self.w["meta_d"])
        self.heads = int(self.w["meta_heads"])
        self.head_dim = self.d // self.heads
        self.scale = np.float32(1.0 / np.sqrt(float(self.head_dim)))

        expected = {
            "meta_g_dim": F.G_DIM,
            "meta_ctx_dim": F.CTX_DIM,
            "meta_pk_f": F.PK_F,
            "meta_op_f": F.OP_F,
            "meta_max_options": F.MAX_OPTIONS,
            "meta_card_static_dim": F.CARD_STATIC_DIM,
            "meta_n_select_types": F.N_SELECT_TYPES,
            "meta_n_select_contexts": F.N_SELECT_CONTEXTS,
        }
        for key, value in expected.items():
            if key in self.w and int(self.w[key]) != int(value):
                raise ValueError(f"weight file {key}={int(self.w[key])} does not match {value}")

    # -- primitives -------------------------------------------------------
    def _linear(self, x, name):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def _layer_norm(self, x, name):
        mean = x.mean(axis=-1, keepdims=True)
        centred = x - mean
        variance = (centred * centred).mean(axis=-1, keepdims=True)
        normed = centred / np.sqrt(variance + np.float32(_LN_EPS))
        return normed * self.w[name + ".weight"] + self.w[name + ".bias"]

    def _attend(self, q, k, v, key_mask=None):
        # q, k, v: [T, H, hd]
        q = q.transpose(1, 0, 2)  # [H, T, hd]
        k = k.transpose(1, 0, 2)
        v = v.transpose(1, 0, 2)
        scores = (q @ k.transpose(0, 2, 1)) * self.scale
        if key_mask is not None:
            scores = np.where(key_mask.reshape(1, 1, -1), scores, np.float32(-1e9))
        weights = _softmax(scores)
        out = weights @ v  # [H, T, hd]
        return out.transpose(1, 0, 2).reshape(out.shape[1], self.d)

    def _block(self, x, prefix, key_mask=None):
        hidden = self._layer_norm(x, prefix + ".ln1")
        qkv = self._linear(hidden, prefix + ".qkv")
        q, k, v = np.split(qkv, 3, axis=-1)
        tokens = x.shape[0]
        q = q.reshape(tokens, self.heads, self.head_dim)
        k = k.reshape(tokens, self.heads, self.head_dim)
        v = v.reshape(tokens, self.heads, self.head_dim)
        attended = self._attend(q, k, v, key_mask)
        x = x + self._linear(attended, prefix + ".proj")
        hidden = self._layer_norm(x, prefix + ".ln2")
        hidden = _relu(self._linear(hidden, prefix + ".ffn.0"))
        hidden = self._linear(hidden, prefix + ".ffn.2")
        return x + hidden

    # -- model pieces -----------------------------------------------------
    def _card_vec(self, card_ids):
        static = self.w["card_static"][card_ids]
        return self.w["card_emb.weight"][card_ids] + self._linear(static, "static_proj")

    def _global_vector(self, g, ctx):
        ctx_sum = (
            self.w["select_type_emb.weight"][ctx[0]]
            + self.w["select_context_emb.weight"][ctx[1]]
            + self.w["card_emb.weight"][ctx[2]]
            + self.w["card_emb.weight"][ctx[3]]
            + self.w["card_emb.weight"][ctx[4]]
            + self.w["attack_emb.weight"][ctx[5]]
            + self.w["attack_emb.weight"][ctx[6]]
            + self.w["card_emb.weight"][ctx[7]]
        )
        return self._linear(g, "g_proj") + self._linear(ctx_sum, "ctx_proj")

    def _tokens(self, feat, global_vec):
        pk_i = np.asarray(feat["pk_i"], np.int64).reshape(-1, 4)
        pk_f = np.asarray(feat["pk_f"], np.float32).reshape(-1, F.PK_F)
        cd_i = np.asarray(feat["cd_i"], np.int64).reshape(-1, 3)

        if pk_i.shape[0]:
            pk_ids = np.clip(pk_i[:, 0], 0, F.VOCAB_CARDS - 1)
            pk_zone = np.clip(pk_i[:, 1], 0, 12)
            tools = np.clip(pk_i[:, 2:4], 0, F.VOCAB_CARDS - 1)
            pk_vec = self._card_vec(pk_ids)
            tool_vec = self.w["card_emb.weight"][tools].sum(axis=1)
            pk_tok = (
                self._linear(np.concatenate([pk_vec, tool_vec], axis=-1), "token_proj")
                + self.w["zone_emb.weight"][pk_zone]
                + self.w["kind_emb.weight"][0]
                + self._linear(pk_f, "pk_proj")
            )
        else:
            pk_tok = np.zeros((0, self.d), np.float32)

        if cd_i.shape[0]:
            cd_ids = np.clip(cd_i[:, 0], 0, F.VOCAB_CARDS - 1)
            cd_zone = np.clip(cd_i[:, 1], 0, 12)
            copies = cd_i[:, 2:3].astype(np.float32) / np.float32(10.0)
            cd_vec = self._card_vec(cd_ids)
            zero_tool = np.zeros_like(cd_vec)
            cd_tok = (
                self._linear(np.concatenate([cd_vec, zero_tool], axis=-1), "token_proj")
                + self.w["zone_emb.weight"][cd_zone]
                + self.w["kind_emb.weight"][1]
                + self._linear(copies, "cd_proj")
            )
        else:
            cd_tok = np.zeros((0, self.d), np.float32)

        readout = self.w["readout"].reshape(1, -1).astype(np.float32)
        tokens = np.concatenate([pk_tok, cd_tok, readout], axis=0)
        return tokens + global_vec.reshape(1, -1)

    # -- public API -------------------------------------------------------
    def logits(self, feat):
        """Return float32[N + 1] masked logits for one ``featurize`` output."""
        g = np.asarray(feat["g"], np.float32).reshape(-1)
        ctx = np.asarray(feat["ctx"], np.int64).reshape(-1)
        global_vec = self._global_vector(g, ctx)
        tokens = self._tokens(feat, global_vec)

        for layer in range(int(self.w["meta_layers"])):
            tokens = self._block(tokens, f"blocks.{layer}")

        trunk = tokens[:-1]
        readout = tokens[-1]
        d = self.d
        table = np.concatenate([np.zeros((1, d), np.float32), trunk], axis=0)

        op_i = np.asarray(feat["op_i"], np.int64).reshape(-1, 6)
        op_f = np.asarray(feat["op_f"], np.float32).reshape(-1, F.OP_F)
        n_options = op_i.shape[0]
        if n_options:
            ptr1 = np.clip(op_i[:, 3], 0, trunk.shape[0])
            ptr2 = np.clip(op_i[:, 4], 0, trunk.shape[0])
            gathered1 = table[ptr1]
            gathered2 = table[ptr2]
            option_ids = np.clip(op_i[:, 1], 0, F.VOCAB_CARDS - 1)
            attack_ids = np.clip(op_i[:, 2], 0, F.VOCAB_ATTACKS - 1)
            query_in = np.concatenate(
                [
                    self.w["option_type_emb.weight"][np.clip(op_i[:, 0], 0, F.N_OPTION_TYPES - 1)],
                    gathered1,
                    gathered2,
                    self._card_vec(option_ids),
                    self.w["attack_emb.weight"][attack_ids],
                    op_f,
                ],
                axis=-1,
            )
            queries = self._linear(query_in, "q_proj")
        else:
            queries = np.zeros((0, d), np.float32)

        stop = self.w["stop_query"].reshape(1, -1).astype(np.float32)
        option_seq = np.concatenate([queries, stop], axis=0)

        mask = np.asarray(feat["mask"], bool).reshape(-1)
        if mask.size != option_seq.shape[0]:
            fixed = np.zeros(option_seq.shape[0], bool)
            fixed[: min(mask.size, fixed.size)] = mask[: fixed.size]
            mask = fixed
        key_mask = mask
        if not key_mask.any():
            key_mask = np.ones_like(mask)

        option_seq = self._block(option_seq, "option_block", key_mask=key_mask)

        readout_expanded = np.broadcast_to(readout, option_seq.shape)
        scored = np.concatenate(
            [option_seq, readout_expanded, option_seq * readout_expanded], axis=-1
        )
        logits = self._linear(_relu(self._linear(scored, "scorer.0")), "scorer.2").reshape(-1)
        logits = logits.astype(np.float32)
        logits[~mask] = np.float32(-1e9)
        return logits

    def value(self, feat):
        """Return P(win) for one ``featurize`` output."""
        g = np.asarray(feat["g"], np.float32).reshape(-1)
        ctx = np.asarray(feat["ctx"], np.int64).reshape(-1)
        global_vec = self._global_vector(g, ctx)
        tokens = self._tokens(feat, global_vec)
        for layer in range(int(self.w["meta_layers"])):
            tokens = self._block(tokens, f"blocks.{layer}")
        readout = tokens[-1]
        logit = float(self._linear(readout.reshape(1, -1), "value_head").reshape(-1)[0])
        if logit >= 0:
            return float(1.0 / (1.0 + np.exp(-logit)))
        exponent = np.exp(logit)
        return float(exponent / (1.0 + exponent))
