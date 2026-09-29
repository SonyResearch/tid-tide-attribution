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


def _rank_bce_loss(emb_sim, grad_sim, off_diag, alpha, beta):
    """Pointwise rank BCE. Per row, the B-1 off-diagonal teacher similarities are
    converted to normalized ranks pi in {1/(B-1), ..., 1}, and a BCE is applied
    between sigmoid(alpha * emb_sim + beta) and pi.

    Args:
        emb_sim:  (B, B) student similarities.
        grad_sim: (B, B) teacher similarities (constant).
        off_diag: (B, B) bool mask, True off the diagonal.
        alpha, beta: learnable affine parameters.
    """
    b = emb_sim.shape[0]
    if b < 3:
        return emb_sim.new_tensor(0.0)

    # per-row ranks of the off-diagonal teacher sims; the diagonal is set to +inf
    g = grad_sim.masked_fill(~off_diag, float("inf"))
    ranks = g.argsort(dim=1).argsort(dim=1).to(emb_sim.dtype)  # 0-based ascending
    pi = (ranks + 1.0) / (b - 1)  # off-diagonal in {1/(B-1), ..., 1}

    logits = alpha * emb_sim + beta
    return F.binary_cross_entropy_with_logits(
        logits[off_diag], pi[off_diag], reduction="mean"
    )


def _pair_diffs(emb_sim, grad_sim, off_diag):
    """Pairwise differences within each row, [i, j, k] = s_ij - s_ik, over
    candidate pairs j < k with j, k != i. Returns (D_s, D_g, valid), each (B, B, B).
    """
    B = emb_sim.shape[0]
    D_s = emb_sim.unsqueeze(2) - emb_sim.unsqueeze(1)  # [i, j, k] = s_ij - s_ik
    D_g = grad_sim.unsqueeze(2) - grad_sim.unsqueeze(1)
    eye = torch.eye(B, dtype=torch.bool, device=emb_sim.device)
    cand = ~eye  # j != i (as [i, j])
    valid = cand.unsqueeze(2) & cand.unsqueeze(1)  # j != i and k != i
    triu = torch.triu(torch.ones(B, B, dtype=torch.bool, device=emb_sim.device), 1)
    valid &= triu.unsqueeze(0)  # j < k (each pair once)
    return D_s, D_g, valid


def _ranknet_soft_loss(emb_sim, grad_sim, off_diag, alpha):
    """Pairwise RankNet with soft targets sigmoid(D_g / tau_i), where tau_i is the
    row's off-diagonal teacher standard deviation (detached).
    """
    D_s, D_g, valid = _pair_diffs(emb_sim, grad_sim, off_diag)
    tau = grad_sim.masked_fill(~off_diag, float("nan")).nanmean(dim=1, keepdim=True)
    # row std over off-diagonal teacher sims
    g = grad_sim.clone()
    mu = tau
    var = (((g - mu) ** 2) * off_diag).sum(dim=1, keepdim=True) / off_diag.sum(dim=1, keepdim=True).clamp(min=1)
    tau = var.sqrt().clamp(min=1e-8).unsqueeze(2)  # (B,1,1)
    target = torch.sigmoid((D_g / tau).detach())
    logits = alpha * D_s
    return F.binary_cross_entropy_with_logits(logits[valid], target[valid],
                                              reduction="mean")


def _lambda_rank_loss(emb_sim, grad_sim, off_diag, alpha):
    """LambdaRank-weighted pairwise BCE. Pair direction comes from the teacher, and
    each pair is weighted by |1/log2(1+r_j) - 1/log2(1+r_k)|, with r the teacher's
    descending ranks within the row.
    """
    B = emb_sim.shape[0]
    D_s, D_g, valid = _pair_diffs(emb_sim, grad_sim, off_diag)
    # teacher descending ranks r in {1..B-1} over off-diagonal entries
    g = grad_sim.masked_fill(~off_diag, float("-inf"))
    order = g.argsort(dim=1, descending=True).argsort(dim=1).to(emb_sim.dtype)  # 0 = top
    disc = 1.0 / torch.log2(order + 2.0)  # DCG discount, (B, B) as [i, j]
    w = (disc.unsqueeze(2) - disc.unsqueeze(1)).abs().detach()
    target = (D_g > 0).to(emb_sim.dtype).detach()
    logits = alpha * D_s
    per = F.binary_cross_entropy_with_logits(logits[valid], target[valid],
                                             reduction="none")
    wv = w[valid]
    return (per * wv).sum() / wv.sum().clamp(min=1e-8)


def _listnet_loss(emb_sim, grad_sim, off_diag, temp=0.05):
    """Listwise top-one cross-entropy between the per-row softmax distributions of
    student and teacher similarities.
    """
    neg = torch.finfo(emb_sim.dtype).min
    s = emb_sim.masked_fill(~off_diag, neg)
    g = grad_sim.masked_fill(~off_diag, neg)
    return -(F.softmax(g / temp, dim=1) * F.log_softmax(s, dim=1)).sum(dim=1).mean()


def gradient_regularization_loss(
    emb, grad_sim, similarity_metric="cosine", loss_format="l2", weight=1.0,
    rank_bce_alpha=None, rank_bce_beta=None, sim_head=None, listnet_temp=0.05,
):
    """Distillation loss between embedding similarities and teacher similarities.

    Args:
        emb:               (B, D) embeddings.
        grad_sim:          (B, B) teacher similarities (constant).
        similarity_metric: 'cosine' or 'dot' for the embedding side.
        loss_format:       'l2', 'rank_bce', 'ranknet_soft', 'lambda_rank' or 'listnet'.
        weight:            loss weight; 0 disables the loss.
        rank_bce_alpha:    learnable logit scale ('rank_bce', 'ranknet_soft', 'lambda_rank').
        rank_bce_beta:     learnable logit offset ('rank_bce').
        sim_head:          optional similarity head replacing similarity_metric.
        listnet_temp:      softmax temperature for 'listnet'.
    """
    if weight == 0:
        return emb.new_tensor(0.0)

    if sim_head is not None:
        # optional similarity head; within-batch e_q = e_k
        emb_sim = sim_head(emb, emb)
    elif similarity_metric == "cosine":
        e = F.normalize(emb, dim=-1)
        emb_sim = e @ e.t()
    elif similarity_metric == "dot":
        emb_sim = emb @ emb.t()
    else:
        raise ValueError(f"Unknown similarity_metric: {similarity_metric}")

    grad_sim = grad_sim.detach().to(dtype=emb_sim.dtype, device=emb_sim.device)
    # exclude the diagonal (self-similarity)
    off_diag = ~torch.eye(emb.shape[0], dtype=torch.bool, device=emb_sim.device)

    if loss_format == "l2":
        loss = (emb_sim - grad_sim)[off_diag].pow(2).mean()
    elif loss_format == "rank_bce":
        if rank_bce_alpha is None or rank_bce_beta is None:
            raise ValueError("rank_bce requires rank_bce_alpha and rank_bce_beta")
        loss = _rank_bce_loss(emb_sim, grad_sim, off_diag, rank_bce_alpha, rank_bce_beta)
    elif loss_format == "ranknet_soft":
        if rank_bce_alpha is None:
            raise ValueError("ranknet_soft requires rank_bce_alpha")
        loss = _ranknet_soft_loss(emb_sim, grad_sim, off_diag, rank_bce_alpha)
    elif loss_format == "lambda_rank":
        if rank_bce_alpha is None:
            raise ValueError("lambda_rank requires rank_bce_alpha")
        loss = _lambda_rank_loss(emb_sim, grad_sim, off_diag, rank_bce_alpha)
    elif loss_format == "listnet":
        loss = _listnet_loss(emb_sim, grad_sim, off_diag, temp=listnet_temp)
    else:
        raise ValueError(f"Unknown grad_reg loss_format: {loss_format}")
    return loss * weight
