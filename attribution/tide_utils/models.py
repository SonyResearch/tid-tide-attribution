import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionPool(nn.Module):
    """Attention pooling of a token sequence with one learned query token."""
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
    """MLP mapping pooled features (B, in_dim) to embeddings (B, out_dim)."""
    def __init__(self, in_dim=None, hidden_dim=512, out_dim=256, dropout=0.0,
                 num_layers=1, layernorm=False):
        super().__init__()
        if in_dim is None:
            raise ValueError("in_dim must be set for PoolingMLP")

        self.in_dim = in_dim
        self.out_dim = out_dim

        # num_layers hidden layers, optional LayerNorm between them
        layers = [nn.Linear(in_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout)]
        for _ in range(max(0, num_layers - 1)):
            if layernorm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, in_dim)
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


# Similarity heads: (n_q, n_k) score matrix from query/key embeddings.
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


def build_sim_head(name, dim, **kw):
    """Build a similarity head: 'cosine' (default) or 'dot'."""
    name = (name or "cosine").lower()
    if name == "cosine":
        return CosineSimHead(dim)
    if name == "dot":
        return DotSimHead(dim)
    raise ValueError(f"unknown sim_head '{name}'")


def head_is_learnable(name):
    return False  # cosine and dot need no head module


def spatial_average_pool(x):
    """Average over spatial/sequence dimensions to (B, C). Accepts (B, N, C),
    (B, C, H, W), (B, T, C, H, W), or an already pooled (B, C).
    """
    if x.ndim == 5:
        x = x.mean(dim=(1, 3, 4))  # (B, T, C, H, W) -> (B, C)
    elif x.ndim == 4:
        x = x.mean(dim=(2, 3))  # (B, C, H, W) -> (B, C)
    elif x.ndim == 3:
        x = x.mean(dim=1)  # (B, N, C) -> (B, C)
    elif x.ndim == 2:
        return x  # (B, C) -> (B, C)
    else:
        raise ValueError(f"Unsupported feature shape: {tuple(x.shape)}")
    return x


# Backward compatibility alias
_pool_features = spatial_average_pool
