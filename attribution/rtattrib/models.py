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
    def __init__(self, in_dim=None, hidden_dim=512, out_dim=256, dropout=0.0):
        super().__init__()
        if in_dim is None:
            raise ValueError("in_dim must be set for PoolingMLP")

        self.in_dim = in_dim
        self.out_dim = out_dim

        first = nn.Linear(in_dim, hidden_dim)
        self.mlp = nn.Sequential(
            first,
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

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
