import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPool(nn.Module):
    """Learns to pool a sequence by attending to important elements."""
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim))
        self.attention = nn.MultiheadAttention(
            dim, num_heads, batch_first=True, dropout=0.0
        )
        self._init_query()

    def _init_query(self):
        nn.init.xavier_uniform_(self.query)

    def forward(self, x):
        # x: (B, N, C)
        b = x.size(0)
        query = self.query.expand(b, -1, -1)  # (B, 1, C)
        attn_out, _ = self.attention(query, x, x)  # (B, 1, C)
        return attn_out.squeeze(1)  # (B, C)


class PoolingMLP(nn.Module):
    """MLP for learning embeddings from pre-pooled features.

    Assumes input features are already pooled to (B, in_dim).
    Pools are handled externally via AttentionPool or spatial_average_pool.
    """
    def __init__(self, in_dim=None, hidden_dim=512, out_dim=256, dropout=0.0,
                 num_layers=1, layernorm=False):
        super().__init__()
        if in_dim is None:
            raise ValueError("in_dim must be set for PoolingMLP")

        self.in_dim = in_dim
        self.out_dim = out_dim

        # num_layers = number of HIDDEN layers (num_layers=1 -> in->hidden->out,
        # the original 2-linear MLP). LayerNorm (optional) stabilises deep stacks.
        layers = [nn.Linear(in_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout)]
        for _ in range(max(0, num_layers - 1)):
            if layernorm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        # Input x should already be pooled to (B, in_dim)
        return self.mlp(x)


class TwoTower(nn.Module):
    def __init__(
        self,
        in_dim=None,
        hidden_dim=512,
        out_dim=256,
        dropout=0.0,
        interaction="dot",
    ):
        super().__init__()
        self.query_mlp = PoolingMLP(in_dim, hidden_dim, out_dim, dropout)
        self.train_mlp = PoolingMLP(in_dim, hidden_dim, out_dim, dropout)
        self.interaction = interaction

    def forward(self, q, k):
        q_emb = self.query_mlp(q)
        k_emb = self.train_mlp(k)
        if self.interaction == "dot":
            score = (q_emb * k_emb).sum(dim=-1, keepdim=True)
        elif self.interaction == "cos":
            score = F.cosine_similarity(q_emb, k_emb, dim=-1).unsqueeze(-1)
        else:
            raise ValueError(f"Unknown interaction: {self.interaction}")
        return q_emb, k_emb, score


# ---------------------------------------------------------------------------
# Similarity heads.  Each computes a (n_q, n_k) score matrix from query/key
# embeddings, used BOTH in training (within-batch, e_q = e_k = batch embeddings)
# and at inference (e_q = test embeddings, e_k = train embeddings). Relaxing the
# cosine function class is the lever that lifts teacher-fit far above cosine.
# ---------------------------------------------------------------------------
class CosineSimHead(nn.Module):
    def __init__(self, dim):
        super().__init__()

    def forward(self, eq, ek):
        return F.normalize(eq, dim=-1) @ F.normalize(ek, dim=-1).t()


class DotSimHead(nn.Module):
    def __init__(self, dim):
        super().__init__()

    def forward(self, eq, ek):
        return eq @ ek.t()


class BilinearSimHead(nn.Module):
    """score(q, k) = e_q^T W e_k.  O(N) retrieval: fold W into the query side."""
    def __init__(self, dim, symmetric=False):
        super().__init__()
        self.W = nn.Parameter(torch.eye(dim) + 0.01 * torch.randn(dim, dim))
        self.symmetric = symmetric

    def forward(self, eq, ek):
        W = 0.5 * (self.W + self.W.t()) if self.symmetric else self.W
        return (eq @ W) @ ek.t()


class LowRankBilinearSimHead(nn.Module):
    """score(q, k) = (U^T e_q)·(U^T e_k) + (d⊙e_q)·e_k.  Symmetric PSD metric in a
    learned rank-r subspace + diagonal. O(N) retrieval (project once by U)."""
    def __init__(self, dim, rank=32):
        super().__init__()
        self.U = nn.Parameter(0.1 * torch.randn(dim, rank))
        self.diag = nn.Parameter(torch.ones(dim))

    def forward(self, eq, ek):
        return (eq @ self.U) @ (ek @ self.U).t() + (eq * self.diag) @ ek.t()


class MLPInteractionSimHead(nn.Module):
    """score(q, k) = MLP([e_q, e_k, e_q⊙e_k]).  Maximally expressive; O(N·M) at
    inference (chunked over queries). Use as the representational-ceiling head."""
    def __init__(self, dim, hidden=256, chunk=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3 * dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.chunk = chunk

    def forward(self, eq, ek):
        nq, nk = eq.shape[0], ek.shape[0]
        out = eq.new_empty(nq, nk)
        for s in range(0, nq, self.chunk):
            qi = eq[s:s + self.chunk].unsqueeze(1).expand(-1, nk, -1)
            kj = ek.unsqueeze(0).expand(qi.shape[0], -1, -1)
            out[s:s + self.chunk] = self.net(torch.cat([qi, kj, qi * kj], dim=-1)).squeeze(-1)
        return out


def build_sim_head(name, dim, **kw):
    """Factory. name=None or 'cosine'/'dot' -> parameter-free; else learnable."""
    name = (name or "cosine").lower()
    if name == "cosine":
        return CosineSimHead(dim)
    if name == "dot":
        return DotSimHead(dim)
    if name == "bilinear":
        return BilinearSimHead(dim, symmetric=bool(kw.get("symmetric", False)))
    if name == "lowrank":
        return LowRankBilinearSimHead(dim, rank=int(kw.get("rank", 32)))
    if name == "mlp":
        return MLPInteractionSimHead(dim, hidden=int(kw.get("hidden", 256)))
    raise ValueError(f"unknown sim_head '{name}'")


def head_is_learnable(name):
    return (name or "cosine").lower() in ("bilinear", "lowrank", "mlp")


def spatial_average_pool(x):
    """Average pool spatial/sequence dimensions, keeping batch and channel dims.

    Handles various tensor shapes:
    - (B, N, C) -> (B, C)  [sequence pooling]
    - (B, C, H, W) -> (B, C)  [spatial pooling]
    - (B, T, C, H, W) -> (B, C)  [temporal+spatial pooling]
    - (B, C) -> (B, C)  [already pooled, no-op]
    """
    if x.ndim == 5:
        x = x.mean(dim=(1, 3, 4))  # (B, T, C, H, W) -> (B, C)
    elif x.ndim == 4:
        x = x.mean(dim=(2, 3))  # (B, C, H, W) -> (B, C)
    elif x.ndim == 3:
        x = x.mean(dim=1)  # (B, N, C) -> (B, C)
    elif x.ndim == 2:
        return x  # (B, C) -> (B, C) [already pooled]
    else:
        raise ValueError(f"Unsupported feature shape: {tuple(x.shape)}")
    return x


# Backward compatibility alias
_pool_features = spatial_average_pool
