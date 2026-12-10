"""Torch network for the v2 student agent (+ NumPy export).

``StudentNet`` reads the ragged ``featurize`` samples through ``batching``:
per-Pokemon and per-card tokens go through a small pre-LN transformer with a
readout token; option queries (derived from the option type, the trunk output
at ``ptr1``/``ptr2``, card/attack embeddings and ``op_f``) then attend to each
other together with a learned STOP query, so the options are scored jointly.

``export_numpy`` writes the weights (including the static card table buffer)
to an ``.npz`` that ``policy_np.NumpyPolicy`` can run without torch.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as torch_f

try:  # package import
    from . import featurizer as F
except ImportError:  # pragma: no cover - flat import with the dir on sys.path
    import featurizer as F

__all__ = ["StudentNet", "export_numpy"]

_ZONE_VOCAB = 13


class _Block(torch.nn.Module):
    """Pre-LN transformer block: x + attn(ln1(x)); x + ffn(ln2(x))."""

    def __init__(self, d, heads, ffn):
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d={d} is not divisible by heads={heads}")
        self.d = d
        self.heads = heads
        self.head_dim = d // heads
        self.ln1 = torch.nn.LayerNorm(d, eps=1e-5)
        self.qkv = torch.nn.Linear(d, 3 * d)
        self.proj = torch.nn.Linear(d, d)
        self.ln2 = torch.nn.LayerNorm(d, eps=1e-5)
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(d, ffn),
            torch.nn.ReLU(),
            torch.nn.Linear(ffn, d),
        )

    def forward(self, x, key_mask=None):
        batch, tokens, _ = x.shape
        hidden = self.ln1(x)
        qkv = self.qkv(hidden)
        q, k, v = qkv.split(self.d, dim=-1)
        q = q.view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, tokens, self.heads, self.head_dim).transpose(1, 2)
        attn_mask = None
        if key_mask is not None:
            attn_mask = key_mask.view(batch, 1, 1, tokens)
        attended = torch_f.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0
        )
        attended = attended.transpose(1, 2).reshape(batch, tokens, self.d)
        x = x + self.proj(attended)
        x = x + self.ffn(self.ln2(x))
        return x


class StudentNet(torch.nn.Module):
    """Policy/value network over the v2 ragged feature samples."""

    def __init__(self, d=192, layers=3, heads=6, ffn=512, card_dim=64):
        super().__init__()
        self.ctor = {
            "d": int(d),
            "layers": int(layers),
            "heads": int(heads),
            "ffn": int(ffn),
            "card_dim": int(card_dim),
        }
        self.d = int(d)
        self.heads = int(heads)

        self.card_emb = torch.nn.Embedding(F.VOCAB_CARDS, card_dim, padding_idx=0)
        self.attack_emb = torch.nn.Embedding(F.VOCAB_ATTACKS, card_dim, padding_idx=0)
        self.select_type_emb = torch.nn.Embedding(F.N_SELECT_TYPES, card_dim)
        self.select_context_emb = torch.nn.Embedding(F.N_SELECT_CONTEXTS, card_dim)
        self.option_type_emb = torch.nn.Embedding(F.N_OPTION_TYPES, card_dim)
        self.zone_emb = torch.nn.Embedding(_ZONE_VOCAB, d)
        self.kind_emb = torch.nn.Embedding(2, d)

        self.static_proj = torch.nn.Linear(F.CARD_STATIC_DIM, card_dim)
        self.token_proj = torch.nn.Linear(2 * card_dim, d)
        self.pk_proj = torch.nn.Linear(F.PK_F, d)
        self.cd_proj = torch.nn.Linear(1, d)
        self.g_proj = torch.nn.Linear(F.G_DIM, d)
        self.ctx_proj = torch.nn.Linear(card_dim, d)

        self.readout = torch.nn.Parameter(torch.randn(d) * 0.02)
        self.stop_query = torch.nn.Parameter(torch.randn(d) * 0.02)

        self.q_proj = torch.nn.Linear(3 * card_dim + 2 * d + F.OP_F, d)

        self.blocks = torch.nn.ModuleList([_Block(d, heads, ffn) for _ in range(layers)])
        self.option_block = _Block(d, heads, ffn)

        self.scorer = torch.nn.Sequential(
            torch.nn.Linear(3 * d, d),
            torch.nn.ReLU(),
            torch.nn.Linear(d, 1),
        )
        self.value_head = torch.nn.Linear(d, 1)

        self.register_buffer(
            "card_static", torch.from_numpy(np.asarray(F.CARD_STATIC, np.float32).copy())
        )

    # -- embeddings -------------------------------------------------------
    def _card_vec(self, card_ids):
        static = self.card_static[card_ids]
        return self.card_emb(card_ids) + self.static_proj(static)

    def _global_vector(self, g, ctx):
        effect = ctx[:, 2]
        context_card = ctx[:, 3]
        stadium = ctx[:, 4]
        ctx_sum = (
            self.select_type_emb(ctx[:, 0])
            + self.select_context_emb(ctx[:, 1])
            + self.card_emb(effect)
            + self.card_emb(context_card)
            + self.card_emb(stadium)
            + self.attack_emb(ctx[:, 5])
            + self.attack_emb(ctx[:, 6])
            + self.card_emb(ctx[:, 7])
        )
        return self.g_proj(g) + self.ctx_proj(ctx_sum)

    def _tokens(self, batch, global_vec):
        pk_i = batch["pk_i"].long()
        pk_f = batch["pk_f"].float()
        cd_i = batch["cd_i"].long()

        pk_ids = pk_i[..., 0]
        pk_zone = pk_i[..., 1].clamp(0, _ZONE_VOCAB - 1)
        tools = pk_i[..., 2:4]
        pk_vec = self._card_vec(pk_ids)
        tool_vec = self.card_emb(tools).sum(dim=-2)
        pk_tok = (
            self.token_proj(torch.cat([pk_vec, tool_vec], dim=-1))
            + self.zone_emb(pk_zone)
            + self.kind_emb(torch.zeros_like(pk_zone))
            + self.pk_proj(pk_f)
        )

        cd_ids = cd_i[..., 0]
        cd_zone = cd_i[..., 1].clamp(0, _ZONE_VOCAB - 1)
        copies = cd_i[..., 2].float().unsqueeze(-1) / 10.0
        cd_vec = self._card_vec(cd_ids)
        zero_tool = torch.zeros_like(cd_vec)
        cd_tok = (
            self.token_proj(torch.cat([cd_vec, zero_tool], dim=-1))
            + self.zone_emb(cd_zone)
            + self.kind_emb(torch.ones_like(cd_zone))
            + self.cd_proj(copies)
        )

        readout = self.readout.view(1, 1, -1).expand(pk_ids.size(0), 1, -1)
        tokens = torch.cat([pk_tok, cd_tok, readout], dim=1)
        tokens = tokens + global_vec.unsqueeze(1)
        token_mask = torch.cat(
            [
                batch["pk_mask"].bool(),
                batch["cd_mask"].bool(),
                torch.ones((pk_ids.size(0), 1), dtype=torch.bool, device=pk_ids.device),
            ],
            dim=1,
        )
        return tokens, token_mask

    def forward(self, batch):
        """Return ``(logits[B, N+1], value_logit[B])``."""
        g = batch["g"].float()
        ctx = batch["ctx"].long()
        op_i = batch["op_i"].long()
        op_f = batch["op_f"].float()
        mask = batch["mask"].bool()

        global_vec = self._global_vector(g, ctx)
        tokens, token_mask = self._tokens(batch, global_vec)
        for block in self.blocks:
            tokens = block(tokens, key_mask=token_mask)

        trunk = tokens[:, :-1]
        readout = tokens[:, -1]
        batch_size, token_count, d = trunk.shape
        table = torch.cat(
            [torch.zeros((batch_size, 1, d), dtype=trunk.dtype, device=trunk.device), trunk], dim=1
        )

        ptr1 = op_i[..., 3].clamp(0, token_count)
        ptr2 = op_i[..., 4].clamp(0, token_count)
        gathered1 = table.gather(1, ptr1.unsqueeze(-1).expand(-1, -1, d))
        gathered2 = table.gather(1, ptr2.unsqueeze(-1).expand(-1, -1, d))

        option_ids = op_i[..., 1]
        attack_ids = op_i[..., 2]
        query_in = torch.cat(
            [
                self.option_type_emb(op_i[..., 0].clamp(0, F.N_OPTION_TYPES - 1)),
                gathered1,
                gathered2,
                self._card_vec(option_ids),
                self.attack_emb(attack_ids),
                op_f,
            ],
            dim=-1,
        )
        queries = self.q_proj(query_in)  # [B, N, d]

        stop = self.stop_query.view(1, 1, -1).expand(batch_size, 1, -1)
        option_seq = torch.cat([queries, stop], dim=1)  # [B, N + 1, d]
        safe_mask = mask
        if safe_mask.numel() and not bool(safe_mask.any(dim=-1).all()):
            empty = ~safe_mask.any(dim=-1, keepdim=True)
            safe_mask = safe_mask | empty
        option_seq = self.option_block(option_seq, key_mask=safe_mask)

        readout_expanded = readout.unsqueeze(1).expand_as(option_seq)
        scored = torch.cat([option_seq, readout_expanded, option_seq * readout_expanded], dim=-1)
        logits = self.scorer(scored).squeeze(-1)
        logits = logits.float().masked_fill(~mask, -1e9)

        value_logit = self.value_head(readout).float().squeeze(-1)
        return logits, value_logit


def export_numpy(model, path):
    """Save weights plus layout metadata to ``path`` (written exactly as given)."""
    arrays = {}
    for name, tensor in model.state_dict().items():
        arrays[name] = tensor.detach().cpu().numpy()
    arrays.update(
        {
            "meta_d": np.int64(model.ctor["d"]),
            "meta_layers": np.int64(model.ctor["layers"]),
            "meta_heads": np.int64(model.ctor["heads"]),
            "meta_ffn": np.int64(model.ctor["ffn"]),
            "meta_card_dim": np.int64(model.ctor["card_dim"]),
            "meta_g_dim": np.int64(F.G_DIM),
            "meta_ctx_dim": np.int64(F.CTX_DIM),
            "meta_pk_f": np.int64(F.PK_F),
            "meta_op_f": np.int64(F.OP_F),
            "meta_max_options": np.int64(F.MAX_OPTIONS),
            "meta_card_static_dim": np.int64(F.CARD_STATIC_DIM),
            "meta_n_option_types": np.int64(F.N_OPTION_TYPES),
            "meta_n_select_types": np.int64(F.N_SELECT_TYPES),
            "meta_n_select_contexts": np.int64(F.N_SELECT_CONTEXTS),
            "meta_vocab_cards": np.int64(F.VOCAB_CARDS),
            "meta_vocab_attacks": np.int64(F.VOCAB_ATTACKS),
        }
    )
    with open(path, "wb") as handle:
        np.savez(handle, **arrays)
    return path
