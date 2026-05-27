import torch
import torch.nn.functional as F
import numpy as np


def compute_embedding_stats(embeddings_q, embeddings_k=None, temperature=0.1):
    """Compute diagnostic statistics about embeddings and their relationships."""
    if embeddings_k is None:
        embeddings_k = embeddings_q

    b, v, d = embeddings_q.shape
    q = F.normalize(embeddings_q.reshape(b * v, d), dim=-1)
    k = F.normalize(embeddings_k.reshape(b * v, d), dim=-1)

    # Embedding norms (before normalization)
    q_raw = embeddings_q.reshape(b * v, d)
    k_raw = embeddings_k.reshape(b * v, d)
    q_norms = torch.norm(q_raw, dim=-1)
    k_norms = torch.norm(k_raw, dim=-1)

    # Cosine similarities
    sims = q @ k.t()  # before temperature scaling

    # Identify positive/negative pairs
    sample_ids = torch.arange(b, device=embeddings_q.device).repeat_interleave(v)
    view_ids = torch.arange(v, device=embeddings_q.device).repeat(b)
    same_sample = sample_ids.unsqueeze(1) == sample_ids.unsqueeze(0)
    same_view = view_ids.unsqueeze(1) == view_ids.unsqueeze(0)

    pos_mask = same_sample & ~same_view
    neg_mask = ~same_sample
    self_mask = same_sample & same_view

    # Get positive and negative similarities
    pos_sims = sims[pos_mask] if pos_mask.any() else torch.tensor([], device=embeddings_q.device)
    neg_sims = sims[neg_mask] if neg_mask.any() else torch.tensor([], device=embeddings_q.device)

    stats = {
        "emb_norm_mean": q_norms.mean().item(),
        "emb_norm_std": q_norms.std().item(),
        "emb_norm_min": q_norms.min().item(),
        "emb_norm_max": q_norms.max().item(),
        "emb_var_mean": q_raw.std(dim=0).mean().item(),
        "pos_sim_mean": pos_sims.mean().item() if len(pos_sims) > 0 else 0,
        "pos_sim_std": pos_sims.std().item() if len(pos_sims) > 0 else 0,
        "neg_sim_mean": neg_sims.mean().item() if len(neg_sims) > 0 else 0,
        "neg_sim_std": neg_sims.std().item() if len(neg_sims) > 0 else 0,
        "separation": (pos_sims.mean() - neg_sims.mean()).item() if len(pos_sims) > 0 and len(neg_sims) > 0 else 0,
        "num_pos_pairs": len(pos_sims),
        "num_neg_pairs": len(neg_sims),
    }
    return stats


def multi_view_info_nce(
    embeddings_q, embeddings_k=None, temperature=0.1, weight=1.0, return_logits=False
):
    if weight == 0:
        if return_logits:
            return embeddings_q.new_tensor(0.0), None
        return embeddings_q.new_tensor(0.0)
    if embeddings_q.ndim != 3:
        raise ValueError("embeddings_q must be (B, V, D)")
    if embeddings_k is None:
        embeddings_k = embeddings_q
    if embeddings_k.ndim != 3:
        raise ValueError("embeddings_k must be (B, V, D)")
    if embeddings_k.shape != embeddings_q.shape:
        raise ValueError("embeddings_k must match embeddings_q shape")

    b, v, d = embeddings_q.shape
    q = F.normalize(embeddings_q.reshape(b * v, d), dim=-1)
    k = F.normalize(embeddings_k.reshape(b * v, d), dim=-1)

    logits = q @ k.t()
    logits = logits / temperature

    sample_ids = torch.arange(b, device=embeddings_q.device).repeat_interleave(v)
    view_ids = torch.arange(v, device=embeddings_q.device).repeat(b)
    same_sample = sample_ids.unsqueeze(1) == sample_ids.unsqueeze(0)
    same_view = view_ids.unsqueeze(1) == view_ids.unsqueeze(0)

    # Mask exact same-view comparisons; positives are same sample, different view.
    self_mask = same_sample & same_view
    logits = logits.masked_fill(self_mask, float("-inf"))

    pos_mask = same_sample & ~same_view

    log_denom = torch.logsumexp(logits, dim=1)
    pos_logits = logits.masked_fill(~pos_mask, float("-inf"))
    log_num = torch.logsumexp(pos_logits, dim=1)

    loss = -(log_num - log_denom).mean()
    loss = loss * weight
    if return_logits:
        return loss, logits
    return loss
