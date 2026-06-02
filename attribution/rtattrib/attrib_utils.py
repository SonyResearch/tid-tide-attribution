"""Shared helpers for rtattrib attribution methods."""

import torch
import torch.nn.functional as F

from .models import PoolingMLP, TwoTower, AttentionPool
from .hooks import ActivationProbe, ProbeConfig, run_with_probe
from .features import sample_sigma_and_noise, outputs_to_features


# ---------------------------------------------------------------------------
# Builder helpers (used in __init__ of both Attributor classes)
# ---------------------------------------------------------------------------

def build_embed_model(attrib_conf, similarity_metric):
    """Construct TwoTower or PoolingMLP from config."""
    kwargs = dict(
        in_dim=getattr(attrib_conf, "in_dim", None),
        hidden_dim=attrib_conf.hidden_dim,
        out_dim=attrib_conf.out_dim,
        dropout=attrib_conf.dropout,
    )
    if attrib_conf.arch == "two_tower":
        return TwoTower(**kwargs, interaction=similarity_metric)
    return PoolingMLP(**kwargs)


def build_attn_pool(conf, attrib_conf):
    """Construct AttentionPool if enabled, else None."""
    if attrib_conf.kind == "residual" and getattr(attrib_conf, "use_attn_pool", True):
        dim = (
            conf.model.arch.dit.num_channels
            if hasattr(conf, "model") and hasattr(conf.model, "arch")
            else 768
        )
        return AttentionPool(dim, num_heads=4)
    return None


def build_probe(model, attrib_conf):
    """Construct ActivationProbe for residual kind, else None."""
    if attrib_conf.kind == "residual":
        cfg = ProbeConfig(
            kind=attrib_conf.kind,
            module_name_contains=getattr(attrib_conf, "residual_patterns", None),
            detach=True,
        )
        return ActivationProbe(model, cfg)
    return None


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def extract_features(model, x, y, kind, probe, attn_pool, residual_combine, aug=None):
    """Run model forward pass and extract attribution features.

    The diffusion backbone (run_with_probe) is frozen under no_grad.
    outputs_to_features runs outside no_grad so attn_pool (a learnable module)
    can receive gradients during posthoc MLP training.

    Args:
        aug: Optional (sigma, epsilon) pair for noise alignment.
             sigma:   (1,1,1,1) tensor — noise level, broadcast to the batch.
             epsilon: (1,C,H,W) tensor — noise pattern, the SAME for every
                      sample in the batch (literal noise alignment).
             When None, sigma and noise are sampled independently per sample.
    """
    with torch.no_grad():
        if aug is None:
            sigma, x_noisy = sample_sigma_and_noise(model, x)
        else:
            sigma, epsilon = aug
            sigma   = sigma.expand(x.shape[0], 1, 1, 1).to(x.device)
            epsilon = epsilon.to(x.device)
            x_noisy = x + sigma * epsilon
        outputs = run_with_probe(model, x_noisy, sigma.view(-1), y=y, a=None, probe=probe)
    return outputs_to_features(outputs, kind, attn_pool=attn_pool, combine=residual_combine)


# ---------------------------------------------------------------------------
# TTA / noise alignment helpers
# ---------------------------------------------------------------------------

def _sample_shared_augmentations(model, img_shape, device, n_aug, use_schedule=False):
    """Pre-generate n_aug (sigma, epsilon) pairs to share across all samples.

    Every sample in the same split will receive the exact same noise tensor
    epsilon_i for augmentation i (broadcast over the batch dimension).

    Args:
        img_shape:     (C, H, W) of a single image (used to allocate epsilon).
        use_schedule:  if True, space sigmas evenly along the EDM rho schedule
                       (sigma_max → sigma_min) instead of sampling from the prior.

    Returns:
        List of n_aug (sigma, epsilon) tuples:
            sigma:   (1,1,1,1) float tensor
            epsilon: (1,C,H,W) float tensor — same noise for all samples
    """
    model_base = model.module if hasattr(model, "module") else model
    C, H, W = img_shape[-3:]
    augs = []

    if use_schedule:
        sigma_max = model_base.sampler.sigma_max
        sigma_min = model_base.sampler.sigma_min
        rho       = model_base.sampler.rho
        idx    = torch.arange(n_aug, device=device, dtype=torch.float32)
        sigmas = (
            sigma_max ** (1 / rho)
            + idx / max(n_aug - 1, 1)
            * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
        ) ** rho
        for i in range(n_aug):
            sigma   = sigmas[i].reshape(1, 1, 1, 1)
            epsilon = torch.randn(1, C, H, W, device=device)
            augs.append((sigma, epsilon))
    else:
        for _ in range(n_aug):
            if hasattr(model_base, "sigma_P_mean") and hasattr(model_base, "sigma_P_std"):
                s     = torch.randn([1, 1, 1, 1], device=device)
                sigma = (model_base.sigma_P_std * s + model_base.sigma_P_mean).exp()
            elif hasattr(model_base, "sigma") and hasattr(model_base, "epsilon_t"):
                s     = torch.rand([1, 1, 1, 1], device=device)
                sigma = model_base.sigma(1 + s * (model_base.epsilon_t - 1))
            else:
                raise NotImplementedError("Unknown noise schedule for model")
            epsilon = torch.randn(1, C, H, W, device=device)
            augs.append((sigma, epsilon))
    return augs


def _embed_with_aug(embed_fn, extract_fn, x, y, num_aug, shared_augs):
    """Compute an embedding averaged over num_aug noise augmentations.

    Args:
        embed_fn:    callable(feat) -> emb
        extract_fn:  callable(x, y, aug) -> feat
        shared_augs: list of num_aug (sigma, epsilon) pairs (noise alignment),
                     or None to sample fresh noise independently each time.
    """
    augs = shared_augs if shared_augs is not None else [None] * num_aug
    embs = [embed_fn(extract_fn(x, y, aug_i)) for aug_i in augs]
    if len(embs) == 1:
        return embs[0]
    return torch.stack(embs, dim=0).mean(dim=0)


# ---------------------------------------------------------------------------
# Embedding helpers for TwoTower asymmetry
# ---------------------------------------------------------------------------

def _embed_query(embed_model, feat):
    if isinstance(embed_model, TwoTower):
        return embed_model.query_mlp(feat)
    return embed_model(feat)


def _embed_key(embed_model, feat):
    if isinstance(embed_model, TwoTower):
        return embed_model.train_mlp(feat)
    return embed_model(feat)


# ---------------------------------------------------------------------------
# Core attribution pipeline
# ---------------------------------------------------------------------------

@torch.inference_mode()
def attribute(
    embed_model,
    dl_train,
    xgen,
    ygen,
    device,
    fabric,
    extract_fn,
    similarity_metric,
    top_k_attrib,
    symmetric=False,
    num_aug=1,
    align_noise=False,
    use_schedule_aug=False,
    model=None,
):
    """Compute attribution scores and return top-k training indices.

    Args:
        embed_model:        embedding model (PoolingMLP or TwoTower).
        dl_train:           DataLoader over the training set.
        xgen, ygen:         generated images and labels (n_query, ...).
        device:             torch device.
        fabric:             Lightning Fabric (for all_gather).
        extract_fn:         callable(x, y, sigma=None) -> features tensor.
        similarity_metric:  "cosine" or "dot".
        top_k_attrib:       number of top training samples to return per query.
        symmetric:          use same embed_fn for query and key (posthoc path);
                            False uses query_mlp/train_mlp for TwoTower.
        num_aug:            number of noise augmentations per sample (TTA).
                            Default 1 preserves original behaviour.
        align_noise:        if True, all samples within each split (train/test)
                            share the same set of sigma levels. Default False.
        use_schedule_aug:   if True, space augmentation sigmas evenly along the
                            EDM rho schedule instead of sampling from the prior.
                            Requires align_noise=True and num_aug > 1.
        model:              diffusion model; required when align_noise=True.

    Returns:
        ret_idx   (n_query, top_k_attrib) cpu LongTensor
        train_idx (n_train_global,)       cpu LongTensor
        scores    (n_query, n_train_global) cpu FloatTensor
    """
    if align_noise and num_aug > 1:
        assert model is not None, "model must be provided when align_noise=True"
        img_shape   = xgen[0].shape          # (C, H, W)
        test_augs   = _sample_shared_augmentations(model, img_shape, device, num_aug, use_schedule=use_schedule_aug)
        train_augs  = _sample_shared_augmentations(model, img_shape, device, num_aug, use_schedule=use_schedule_aug)
    else:
        test_augs = train_augs = None

    def q_fn(feat):
        return embed_model(feat) if symmetric else _embed_query(embed_model, feat)

    def k_fn(feat):
        return embed_model(feat) if symmetric else _embed_key(embed_model, feat)

    # Test embeddings
    test_embs = []
    for i in range(len(xgen)):
        xq = xgen[i].unsqueeze(0).to(device)
        yq = ygen[i].unsqueeze(0).to(device)
        test_embs.append(
            _embed_with_aug(q_fn, extract_fn, xq, yq, num_aug, test_augs)
        )
    test_embs = torch.cat(test_embs, dim=0)

    # Train embeddings (local shard)
    train_embs, train_idx = [], []
    for batch in dl_train:
        idx, x, y = batch[:3]
        x, y = x.to(device), y.to(device)
        train_embs.append(
            _embed_with_aug(k_fn, extract_fn, x, y, num_aug, train_augs)
        )
        train_idx.append(idx)
    train_embs = torch.cat(train_embs, dim=0)
    train_idx  = torch.cat(train_idx,  dim=0)

    # All-gather across DDP ranks
    local_n = train_idx.shape[0]
    all_n = fabric.all_gather(
        torch.tensor([local_n], device=device, dtype=torch.long)
    ).flatten()
    max_n = int(all_n.max().item())
    if local_n < max_n:
        pad = max_n - local_n
        train_idx  = torch.cat([train_idx,  torch.full((pad,), -1, device=device, dtype=train_idx.dtype)])
        train_embs = torch.cat([train_embs, torch.zeros((pad, train_embs.shape[1]), device=device, dtype=train_embs.dtype)])

    gathered_idx  = fabric.all_gather(train_idx)
    gathered_embs = fabric.all_gather(train_embs)
    idx_parts, emb_parts = [], []
    for i in range(gathered_idx.shape[0]):
        n_i = int(all_n[i].item())
        if n_i > 0:
            idx_parts.append(gathered_idx[i][:n_i])
            emb_parts.append(gathered_embs[i][:n_i])
    train_idx  = torch.cat(idx_parts)  if idx_parts else train_idx[:0]
    train_embs = torch.cat(emb_parts)  if emb_parts else train_embs[:0]

    # Similarity
    if similarity_metric == "cosine":
        scores = F.normalize(test_embs, dim=-1) @ F.normalize(train_embs, dim=-1).t()
    elif similarity_metric == "dot":
        scores = test_embs @ train_embs.t()
    else:
        raise ValueError(f"Unknown similarity_metric: {similarity_metric}")

    # Top-k
    ret_idx = torch.stack([
        train_idx[scores[i].argsort(descending=True)[:top_k_attrib]]
        for i in range(len(xgen))
    ])
    return ret_idx.cpu(), train_idx.cpu(), scores.cpu()
