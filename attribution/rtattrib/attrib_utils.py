"""Shared helpers for rtattrib attribution methods."""

import torch
import torch.nn.functional as F

from .models import PoolingMLP, TwoTower, AttentionPool
from .hooks import ActivationProbe, ProbeConfig, run_with_residual_probe, run_with_probes, is_sa3_layernorm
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
    return PoolingMLP(**kwargs,
                      num_layers=int(getattr(attrib_conf, "backbone_layers", 1)),
                      layernorm=bool(getattr(attrib_conf, "backbone_layernorm", False)))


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
# Factorised gradient helpers (shared with tracin.py and similar methods)
# ---------------------------------------------------------------------------

def grad_mean_pool(x: torch.Tensor) -> torch.Tensor:
    """Pool a layer activation/gradient tensor to (B, features).

    Shapes handled:
        (B, features)           → unchanged
        (B, T, features)        → mean over T   (Linear, LayerNorm)
        (B, C, H, W)            → mean over H,W (Conv2d)
        (B, C, D, H, W)         → mean over D,H,W
    """
    if x.ndim == 2:
        return x
    if x.ndim == 3:
        return x.mean(dim=1)
    if x.ndim == 4:
        return x.mean(dim=[2, 3])
    return x.mean(dim=list(range(1, x.ndim - 1)))


def grad_pool_layer(
    a: torch.Tensor,
    g: torch.Tensor,
    module,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (A, G) for use with grad_norm_sq / grad_dot_prod.

    Ghost-product layers — return 3-D (B, T, dim) tensors; no weight matrix formed:
        Linear (+bias):     A = (B, T, in_dim[+1]),  G = (B, T, out_dim)
        Conv2d (+bias):     A = x_unf.mT (B, L, C_in*kH*kW[+1]),  G = g_flat.mT (B, L, C_out)
        ConvTranspose2d:    A = x_flat.mT (B, L, C_in[+1]),  G = g_unf.mT (B, L, C_out*kH*kW)
        Embedding:          A = (B, T, vocab_size),  G = (B, T, embed_dim)

    Exact-reduction layers — return 2-D (B, D) / (B, 1); gradient already reduced over T:
        LayerNorm / InstanceNorm2d:  A = [∇γ | ∇β] (B, D),  G = ones (B, 1)

    Fallback: plain mean-pool → 2-D approximation.
    """
    B = a.shape[0]

    if isinstance(module, torch.nn.Conv1d):
        # 1D analogue of the Conv2d ghost product (groups=1).  Unfold via a dummy
        # height axis so F.unfold (4-D only) applies: kernel (kW, 1), stride (sW, 1), etc.
        (kW,) = module.kernel_size
        x4    = a.float().unsqueeze(-1)                              # (B, C_in, L, 1)
        x_unf = F.unfold(x4, kernel_size=(kW, 1),
                         dilation=(module.dilation[0], 1),
                         padding=(module.padding[0], 0),
                         stride=(module.stride[0], 1))              # (B, C_in*kW, L_out)
        if module.bias is not None:
            ones  = torch.ones(B, 1, x_unf.shape[2], device=x_unf.device, dtype=x_unf.dtype)
            x_unf = torch.cat([x_unf, ones], dim=1)                 # (B, C_in*kW+1, L_out)
        g_flat = g.float().reshape(B, g.shape[1], -1)               # (B, C_out, L_out)
        return x_unf.mT, g_flat.mT                                   # (B, L_out, C_in*kW[+1]), (B, L_out, C_out)

    if isinstance(module, torch.nn.Conv2d):
        x_unf = F.unfold(a.float(), kernel_size=module.kernel_size,
                         dilation=module.dilation, padding=module.padding,
                         stride=module.stride)                       # (B, C_in*kH*kW, L)
        if module.bias is not None:
            ones  = torch.ones(B, 1, x_unf.shape[2], device=x_unf.device, dtype=x_unf.dtype)
            x_unf = torch.cat([x_unf, ones], dim=1)                 # (B, C_in*kH*kW+1, L)
        g_flat = g.float().reshape(B, g.shape[1], -1)               # (B, C_out, L)
        return x_unf.mT, g_flat.mT                                   # (B, L, C_in*kH*kW[+1]), (B, L, C_out)

    if isinstance(module, torch.nn.ConvTranspose2d):
        kH, kW = module.kernel_size
        sH, sW = module.stride
        dH, dW = module.dilation
        pH, pW = module.padding
        H, W, C_out = a.shape[2], a.shape[3], g.shape[1]
        x_flat = a.float().reshape(B, a.shape[1], H * W)            # (B, C_in, L)
        # Re-pad g to undo the output-crop that ConvTranspose2d's padding applies,
        # restoring the full (H-1)·s+(k-1)·d+1 output for the strided extraction.
        gp = F.pad(g.float(), (pW, pW, pH, pH)) if (pH or pW) else g.float()
        patches = [
            gp[:, :, ki*dH:ki*dH + H*sH:sH, kj*dW:kj*dW + W*sW:sW].reshape(B, C_out, -1)
            for ki in range(kH) for kj in range(kW)
        ]
        g_unf = torch.stack(patches, dim=2).reshape(B, C_out * kH * kW, H * W)
        A_w   = x_flat.mT                                            # (B, L, C_in)
        G_w   = g_unf.mT                                             # (B, L, C_out*kH*kW)

        if module.bias is None:
            return A_w, G_w

        # Bias uses g_out (not g_unf) — embed weight and bias into orthogonal subspaces
        # to avoid cross-talk: extend dims and append a virtual bias token.
        #   weight positions l: A[l] = [x[l] | 0],          G[l] = [g_unf[l] | 0…]
        #   bias token    L:    A[L] = [0…0  | 1],           G[L] = [0…0 | ∇b]
        C_in  = A_w.shape[-1]
        bias_grad = g.float().reshape(B, C_out, -1).sum(-1)         # (B, C_out) = ∇b

        zeros_a = torch.zeros(B, A_w.shape[1], 1, device=a.device, dtype=torch.float32)
        A_w_ext = torch.cat([A_w, zeros_a], dim=-1)                  # (B, L, C_in+1)
        A_bias  = torch.zeros(B, 1, C_in + 1, device=a.device, dtype=torch.float32)
        A_bias[:, 0, -1] = 1.0
        A_ext = torch.cat([A_w_ext, A_bias], dim=1)                  # (B, L+1, C_in+1)

        zeros_g = torch.zeros(B, G_w.shape[1], C_out, device=g.device, dtype=torch.float32)
        G_w_ext = torch.cat([G_w, zeros_g], dim=-1)                  # (B, L, C_out*kH*kW+C_out)
        G_bias  = torch.zeros(B, 1, G_w_ext.shape[-1], device=g.device, dtype=torch.float32)
        G_bias[:, 0, -C_out:] = bias_grad
        G_ext = torch.cat([G_w_ext, G_bias], dim=1)                  # (B, L+1, C_out*kH*kW+C_out)

        return A_ext, G_ext

    if isinstance(module, (torch.nn.LayerNorm, torch.nn.InstanceNorm2d)):
        x, gf = a.float(), g.float()
        if isinstance(module, torch.nn.LayerNorm):
            x_norm     = F.layer_norm(x, module.normalized_shape, weight=None, bias=None, eps=module.eps)
            token_dims = list(range(1, x.ndim - len(module.normalized_shape)))
            reduce     = (lambda t: t.sum(token_dims)) if token_dims else (lambda t: t)
        else:
            mean   = x.mean(dim=[2, 3], keepdim=True)
            var    = x.var(dim=[2, 3], keepdim=True, unbiased=False)
            x_norm = (x - mean) / (var + module.eps).sqrt()
            reduce = lambda t: t.sum(dim=[2, 3])
        parts = [reduce(gf * x_norm).reshape(B, -1)]                # ∇γ
        if module.bias is not None:
            parts.append(reduce(gf).reshape(B, -1))                 # ∇β
        a_pool = torch.cat(parts, dim=-1)
        return a_pool, torch.ones(B, 1, device=a_pool.device, dtype=a_pool.dtype)

    if is_sa3_layernorm(module):
        # Same exact-reduction form as nn.LayerNorm, but scale/shift live in gamma/beta
        # and either may be a buffer (not trainable) — only emit grads for Parameters.
        x, gf      = a.float(), g.float()
        norm_shape = tuple(module.gamma.shape)
        x_norm     = F.layer_norm(x, norm_shape, weight=None, bias=None, eps=module.eps)
        token_dims = list(range(1, x.ndim - len(norm_shape)))
        reduce     = (lambda t: t.sum(token_dims)) if token_dims else (lambda t: t)
        parts = []
        if isinstance(module.gamma, torch.nn.Parameter):
            parts.append(reduce(gf * x_norm).reshape(B, -1))        # ∇γ
        if isinstance(module.beta, torch.nn.Parameter):
            parts.append(reduce(gf).reshape(B, -1))                 # ∇β
        a_pool = torch.cat(parts, dim=-1)
        return a_pool, torch.ones(B, 1, device=a_pool.device, dtype=a_pool.dtype)

    if isinstance(module, torch.nn.Linear):
        a_flat = a.float().reshape(B, -1, a.shape[-1])               # (B, T, in_dim)
        g_flat = g.float().reshape(B, -1, g.shape[-1])               # (B, T, out_dim)
        if module.bias is not None:
            ones   = torch.ones(B, a_flat.shape[1], 1, device=a_flat.device, dtype=a_flat.dtype)
            a_flat = torch.cat([a_flat, ones], dim=-1)               # (B, T, in_dim+1)
        return a_flat, g_flat                                         # (B, T, in_dim[+1]), (B, T, out_dim)

    if isinstance(module, torch.nn.Embedding):
        a_flat = a.float().reshape(B, -1, a.shape[-1])               # (B, T, vocab_size)
        g_flat = g.float().reshape(B, -1, g.shape[-1])               # (B, T, embed_dim)
        return a_flat, g_flat                                         # (B, T, vocab_size), (B, T, embed_dim)

    raise NotImplementedError(f"Unknown module type for grad pooling: {type(module)}")


def grad_norm_sq(a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Per-sample ||∇params||^2 (B,).

    3-D (ghost product): Σ_{t,s} (g[t]·g[s])(a[t]·a[s]) = sum((A@Aᵀ) ⊙ (G@Gᵀ))
    2-D (exact-reduction layers): ||a||^2 * ||g||^2
    """
    if a.ndim == 3:
        return ((a @ a.mT) * (g @ g.mT)).sum((-2, -1))
    return (a ** 2).sum(-1) * (g ** 2).sum(-1)


def grad_dot_prod(
    a_q: torch.Tensor, g_q: torch.Tensor,
    a_z: torch.Tensor, g_z: torch.Tensor,
    looped: bool = False,
    materialized: bool = True,
) -> torch.Tensor:
    """<∇params_q, ∇params_z> as (n_q, n_z).

    3-D modes (ghost product layers):
      materialized: materialise ∇W = gᵀ@a per sample, then flat @ flat.T  [fast, O(n·out·in) mem]
      looped:       per-query Gram matrices (n_z,T,T)                      [safe,  O(n_z·T²) mem]
      default:      fully vectorised (n_q,n_z,T,T) einsum                  [fastest, O(n_q·n_z·T²) mem]
    2-D (exact-reduction layers): (a_q @ a_z.T) * (g_q @ g_z.T)
    """
    if a_q.ndim == 3:
        if materialized:
            # ∇W_i = g_q[i]ᵀ @ a_q[i]  →  (n_q, out_dim, in_dim[+1])
            flat_q = torch.bmm(g_q.transpose(1, 2), a_q).reshape(a_q.shape[0], -1)
            flat_z = torch.bmm(g_z.transpose(1, 2), a_z).reshape(a_z.shape[0], -1)
            return flat_q @ flat_z.T
        if looped:
            # Peak memory: (n_z, T, T) — safe when n_q * n_z * T² would OOM
            n_q, n_z = a_q.shape[0], a_z.shape[0]
            scores = torch.zeros(n_q, n_z, device=a_q.device, dtype=a_q.dtype)
            for i in range(n_q):
                AA = torch.einsum('tl,jsl->jts', a_q[i], a_z)       # (n_z, T, T)
                GG = torch.einsum('tk,jsk->jts', g_q[i], g_z)       # (n_z, T, T)
                scores[i] = (AA * GG).sum((-2, -1))
            return scores
        # Vectorised: peak memory 2 × (n_q, n_z, T, T)
        AA = torch.einsum('itl,jsl->ijts', a_q, a_z)                # (n_q, n_z, T, T)
        GG = torch.einsum('itk,jsk->ijts', g_q, g_z)                # (n_q, n_z, T, T)
        return (AA * GG).sum((-2, -1))                               # (n_q, n_z)
    return (a_q @ a_z.t()) * (g_q @ g_z.t())


def get_grad_similarity(factorized_grads, named_mods, style="tracin", eps=1e-8):
    """Within-batch pairwise similarity of per-sample training-loss gradients.

    Args:
        factorized_grads: {layer_name: (a, g)} from GradientProbe.
        named_mods:       dict(model.named_modules()) for the SAME model the
                          probe was registered on (names must match).
        style:            sim function on the gradient side:
                          "tracin" — cosine similarity of full gradients
                          "dot"    — raw dot product of full gradients

    Returns:
        (B, B) detached float tensor.
    """
    dot, norm_sq = None, None
    with torch.no_grad():
        for name, (a, g) in factorized_grads.items():
            if a is None or g is None or not a.is_floating_point():
                continue
            module = named_mods.get(name)
            if module is None:
                continue
            A, G = grad_pool_layer(a, g, module)
            layer_dot = grad_dot_prod(A, G, A, G, materialized=True)
            dot = layer_dot if dot is None else dot + layer_dot
            if style == "tracin":
                layer_norm = grad_norm_sq(A, G)
                norm_sq = layer_norm if norm_sq is None else norm_sq + layer_norm
    if dot is None:
        raise ValueError("No factorized gradients captured; check GradientProbe")
    if style == "dot":
        return dot
    if style == "tracin":
        norm = norm_sq.clamp_min(eps).sqrt()
        return dot / (norm.unsqueeze(0) * norm.unsqueeze(1))
    raise ValueError(f"Unknown grad_reg_style: {style}")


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
        outputs = run_with_residual_probe(model, x_noisy, sigma.view(-1), y=y, a=None, probe=probe)
    return outputs_to_features(outputs, kind, attn_pool=attn_pool, combine=residual_combine)


def extract_features_and_grads(
    model, x, y, kind, probe, attn_pool, residual_combine,
    grad_probe, named_mods, grad_reg_style="tracin", aug=None,
    grad_loss="edm", kfac_estimator=None,
):
    """Like extract_features, but additionally backpropagates the EDM training
    loss in the same pass and returns within-batch pairwise gradient
    similarities (the regularization target).

    Sigma/noise sampling is identical to extract_features, so the returned
    features follow the same distribution as the plain contrastive views.

    Returns:
        feat:     attribution features (differentiable w.r.t. attn_pool only).
        grad_sim: (B, B) detached gradient similarity matrix.
    """
    if aug is None:
        sigma, x_noisy = sample_sigma_and_noise(model, x)
    else:
        sigma, epsilon = aug
        sigma   = sigma.expand(x.shape[0], 1, 1, 1).to(x.device)
        epsilon = epsilon.to(x.device)
        x_noisy = x + sigma * epsilon
    outputs = run_with_probes(
        model, x_noisy, sigma.view(-1), x, y=y, a=None,
        residual_probe=probe, grad_probe=grad_probe, grad_loss=grad_loss,
    )
    feat = outputs_to_features(outputs, kind, attn_pool=attn_pool, combine=residual_combine)
    if kfac_estimator is not None:
        from attribution.rtattrib.kfac_reg import pool_and_prenorm
        pooled = pool_and_prenorm(outputs["factorized_grads"], named_mods)
        if kfac_estimator.mode == "streaming":
            kfac_estimator.stream_step(pooled)
        grad_sim = kfac_estimator.grad_similarity(pooled)
    else:
        grad_sim = get_grad_similarity(outputs["factorized_grads"], named_mods, style=grad_reg_style)
    return feat, grad_sim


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
    sim_head=None,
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

    # Similarity — learned head if given, else cosine/dot. The head must be the
    # SAME one used in training (loaded into the Attributor).
    if sim_head is not None:
        with torch.no_grad():
            scores = sim_head(test_embs, train_embs)
    elif similarity_metric == "cosine":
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
