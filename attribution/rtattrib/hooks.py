from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import re

import torch


@dataclass
class ProbeConfig:
    kind: str
    module_name_contains: Optional[List[str]] = None
    detach: bool = True


class ActivationProbe:
    def __init__(self, model, config: ProbeConfig):
        self.model = model
        self.config = config
        self._hooks = []
        self._activations: Dict[str, torch.Tensor] = {}
        self._enabled = False

    def enable(self):
        if self._enabled:
            return
        if self.config.kind == "residual":
            self._register_residual_hooks()
        self._enabled = True

    def disable(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []
        self._enabled = False

    def clear(self):
        self._activations = {}

    def get_activations(self) -> Dict[str, torch.Tensor]:
        return self._activations

    def __enter__(self):
        self.clear()
        self.enable()
        return self

    def __exit__(self, *args):
        self.disable()

    def _register_residual_hooks(self):
        patterns = self.config.module_name_contains or []
        if not patterns:
            patterns = default_residual_patterns(self.model)

        def matches(name):
            prefixes = ("module.", "_orig_mod.", "_forward_module.", "model.")
            changed = True
            while changed:
                changed = False
                for prefix in prefixes:
                    if name.startswith(prefix):
                        name = name[len(prefix):]
                        changed = True
            return any(re.search(p, name) for p in patterns)

        for name, module in self.model.named_modules():
            if patterns and matches(name):
                self._hooks.append(module.register_forward_hook(self._hook(name)))

    def _hook(self, name):
        def _fn(_module, _inp, out):
            if isinstance(out, (tuple, list)):
                out = out[0]
            if self.config.detach:
                out = out.detach()
            self._activations[name] = out
        return _fn


# Stable-Audio-3 defines its own LayerNorm (transformer.LayerNorm) that does NOT subclass
# torch.nn.LayerNorm but is functionally identical (affine over the last dim via
# F.layer_norm, with scale/shift stored as `gamma`/`beta`).  Import the class directly so
# the probe can hook and reconstruct it; set to None when SA3 isn't importable.
try:
    from stable_audio_3.models.transformer import LayerNorm as SA3LayerNorm
except Exception:
    SA3LayerNorm = None


def is_sa3_layernorm(module) -> bool:
    """True iff `module` is Stable-Audio-3's custom LayerNorm (transformer.LayerNorm).

    SA3's LayerNorm does not subclass torch.nn.LayerNorm, so the isinstance-based hooks
    would otherwise miss it; we match it directly against the imported class.  Returns
    False when the SA3 package isn't importable in this environment.
    """
    return SA3LayerNorm is not None and isinstance(module, SA3LayerNorm)


class GradientProbe:
    """Captures factorized per-layer gradients for all linear-type layers.

    For a Linear layer y = xW^T, the full weight gradient factors as ∇W = g^T @ a,
    where a = input activation and g = ∂L/∂y (output pre-activation gradient).
    Storing (a, g) per layer avoids materializing the full gradient tensor while
    preserving enough information to reconstruct per-sample gradient similarities.

    Covers torch.nn.Linear, torch.nn.Embedding, torch.nn.LayerNorm, the conv family
    (Conv1d/Conv2d/ConvTranspose2d), InstanceNorm2d, and Stable-Audio-3's custom
    LayerNorm (SA3LayerNorm) when that package is importable.
    """

    TARGET_TYPES = tuple(t for t in (
        torch.nn.Linear,
        torch.nn.Embedding,
        torch.nn.LayerNorm,
        torch.nn.InstanceNorm2d,
        torch.nn.Conv1d,
        torch.nn.Conv2d,
        torch.nn.ConvTranspose2d,
        SA3LayerNorm,
    ) if t is not None)

    def __init__(self, model):
        self.model = model
        self._hooks: List = []
        self._inputs: Dict[str, torch.Tensor] = {}
        self._grad_outputs: Dict[str, torch.Tensor] = {}
        self._enabled = False

    def enable(self):
        if self._enabled:
            return
        for name, module in self.model.named_modules():
            if isinstance(module, self.TARGET_TYPES):
                self._hooks.append(
                    module.register_forward_hook(self._fwd_hook(name))
                )
                self._hooks.append(
                    module.register_full_backward_hook(self._bwd_hook(name))
                )
        self._enabled = True

    def disable(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []
        self._enabled = False

    def clear(self):
        self._inputs = {}
        self._grad_outputs = {}

    def get_factorized_gradients(self) -> Dict[str, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]:
        """Return {layer_name: (input_activation a, output_grad g)} for all captured layers."""
        names = set(self._inputs) | set(self._grad_outputs)
        return {n: (self._inputs.get(n), self._grad_outputs.get(n)) for n in sorted(names)}

    def __enter__(self):
        self.clear()
        self.enable()
        return self

    def __exit__(self, *args):
        self.disable()

    def _fwd_hook(self, name):
        def _fn(module, inp, _out):
            # inp[0]: (B, ..., in_features) for Linear/LayerNorm, or (B, ...) int for Embedding
            if inp and inp[0] is not None:
                a = inp[0]
                if isinstance(module, torch.nn.Embedding) and not a.is_floating_point():
                    # Convert integer indices to one-hot so (a, g) is trackable.
                    # ∇W = one_hot(idx)^T @ g, matching the true sparse embedding gradient.
                    a = torch.nn.functional.one_hot(a, num_classes=module.num_embeddings).float()
                self._inputs[name] = a.detach()
        return _fn

    def _bwd_hook(self, name):
        def _fn(_module, _grad_input, grad_output):
            # grad_output[0]: (B, ..., out_features) — gradient of loss w.r.t. module output
            if grad_output and grad_output[0] is not None:
                self._grad_outputs[name] = grad_output[0].detach()
        return _fn


def materialize_grad(module: torch.nn.Module, a: torch.Tensor, g: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Reconstruct parameter gradients from probe's (a, g) using closed-form formulas.

    Never calls the module or any backward pass.  Only the module *type* is
    inspected to pick the right gradient formula.

    Returns {param_name: reconstructed_grad} for parameters of this module only
    (recurse=False).  Returns {} for unsupported types or parameter-less layers.
    """
    if a is None or g is None:
        return {}

    import torch.nn.functional as F  # local to avoid circular import at module level

    # Embedding: two cases depending on what the probe captured as 'a'
    if isinstance(module, torch.nn.Embedding):
        gf = g.float().detach().reshape(-1, g.shape[-1])  # (B*T, embed_dim)
        if a.is_floating_point():
            # a is a float representation (e.g. one-hot): ∇W = a^T @ g
            af = a.float().detach().reshape(-1, a.shape[-1])  # (B*T, vocab)
            return {"weight": af.T @ gf}
        else:
            # a is integer indices: ∇W[i] = Σ_{pos: a[pos]==i} g[pos]
            idx    = a.detach().reshape(-1).long()
            grad_w = torch.zeros_like(module.weight)
            grad_w.index_add_(0, idx, gf)
            return {"weight": grad_w}

    if not a.is_floating_point():
        return {}

    a = a.float().detach()
    g = g.float().detach()
    B = a.shape[0]

    if isinstance(module, torch.nn.Linear):
        a_flat = a.reshape(-1, a.shape[-1])           # (B*T, in_dim)
        g_flat = g.reshape(-1, g.shape[-1])           # (B*T, out_dim)
        result = {"weight": g_flat.T @ a_flat}
        if module.bias is not None:
            result["bias"] = g_flat.sum(0)
        return result

    if isinstance(module, torch.nn.Conv1d):
        # a: (B, C_in, L), g: (B, C_out, L_out). Defer the weight-grad to torch's own
        # kernel so stride / padding / dilation / groups (e.g. the conformer depthwise
        # conv with groups=C) are handled exactly — the 1D analogue of the Conv2d path.
        from torch.nn import grad as nn_grad
        grad_w = nn_grad.conv1d_weight(
            a, module.weight.shape, g,
            stride=module.stride, padding=module.padding,
            dilation=module.dilation, groups=module.groups,
        )
        result = {"weight": grad_w}
        if module.bias is not None:
            result["bias"] = g.reshape(B, g.shape[1], -1).sum(dim=[0, 2])
        return result

    if isinstance(module, torch.nn.Conv2d):
        x_unf  = F.unfold(a, kernel_size=module.kernel_size,
                          dilation=module.dilation, padding=module.padding,
                          stride=module.stride)                    # (B, C_in*kH*kW, L)
        g_flat = g.reshape(B, g.shape[1], -1)                     # (B, C_out, L)
        grad_w = torch.bmm(g_flat, x_unf.mT).sum(0)              # (C_out, C_in*kH*kW)
        result = {"weight": grad_w.reshape_as(module.weight)}
        if module.bias is not None:
            result["bias"] = g_flat.sum(dim=[0, 2])
        return result

    if isinstance(module, torch.nn.ConvTranspose2d) and all(p == 0 for p in module.padding):
        kH, kW = module.kernel_size
        sH, sW = module.stride
        dH, dW = module.dilation
        H, W, C_out = a.shape[2], a.shape[3], g.shape[1]
        x_flat = a.reshape(B, a.shape[1], H * W)                  # (B, C_in, L)
        patches = [
            g[:, :, ki*dH:ki*dH + H*sH:sH, kj*dW:kj*dW + W*sW:sW].reshape(B, C_out, -1)
            for ki in range(kH) for kj in range(kW)
        ]
        g_unf  = torch.stack(patches, dim=2).reshape(B, C_out * kH * kW, H * W)
        grad_w = torch.bmm(x_flat, g_unf.mT).sum(0)               # (C_in, C_out*kH*kW)
        result = {"weight": grad_w.reshape_as(module.weight)}
        if module.bias is not None:
            result["bias"] = g.reshape(B, C_out, -1).sum(dim=[0, 2])
        return result

    if isinstance(module, torch.nn.LayerNorm):
        x_norm   = F.layer_norm(a, module.normalized_shape,
                                weight=None, bias=None, eps=module.eps)
        sum_dims = list(range(a.ndim - len(module.normalized_shape)))
        result = {}
        if module.weight is not None:
            result["weight"] = (g * x_norm).sum(sum_dims)
        if module.bias is not None:
            result["bias"] = g.sum(sum_dims)
        return result

    if is_sa3_layernorm(module):
        # Same affine-over-last-dim formula as nn.LayerNorm, but the scale/shift live in
        # `gamma`/`beta`.  Emit grads only for the ones that are actual Parameters —
        # `beta` (and `gamma`, when fix_scale) may be registered as buffers.
        normalized_shape = tuple(module.gamma.shape)
        x_norm   = F.layer_norm(a, normalized_shape, weight=None, bias=None, eps=module.eps)
        sum_dims = list(range(a.ndim - len(normalized_shape)))
        result = {}
        if isinstance(module.gamma, torch.nn.Parameter):
            result["gamma"] = (g * x_norm).sum(sum_dims)
        if isinstance(module.beta, torch.nn.Parameter):
            result["beta"] = g.sum(sum_dims)
        return result

    if isinstance(module, torch.nn.InstanceNorm2d) and module.affine:
        mean   = a.mean(dim=[2, 3], keepdim=True)
        var    = a.var(dim=[2, 3], keepdim=True, unbiased=False)
        x_norm = (a - mean) / (var + module.eps).sqrt()
        result = {}
        if module.weight is not None:
            result["weight"] = (g * x_norm).sum(dim=[0, 2, 3])
        if module.bias is not None:
            result["bias"] = g.sum(dim=[0, 2, 3])
        return result

    return {}


def run_with_gradient_probe(
    model,
    x_noisy: torch.Tensor,
    sigma: torch.Tensor,
    x_clean: torch.Tensor,
    y=None,
    a=None,
    probe: Optional[GradientProbe] = None,
) -> Dict[str, Dict]:
    """Run a forward + backward pass to capture factorized gradients.

    Uses the EDM denoising loss (weighted MSE between model output and x_clean)
    to produce gradients consistent with training.  Must be called outside of
    torch.inference_mode() / torch.no_grad().

    Args:
        model: the diffusion model
        x_noisy: noisy input (B, C, H, W)
        sigma:   noise level (B,)
        x_clean: clean target (B, C, H, W)
        y, a:    conditioning and augmentation labels
        probe:   GradientProbe to populate; if None, only runs forward/backward

    Returns:
        dict with key "factorized_grads" if probe is provided
    """
    if probe is not None:
        probe.clear()
        probe.enable()

    # Temporarily enable grads even if caller is inside no_grad context
    with torch.enable_grad():
        x_noisy = x_noisy.detach().requires_grad_(False)
        loss, _ = model.loss(x_clean, y=y, a=a)
        loss.backward()

    outputs = {}
    if probe is not None:
        outputs["factorized_grads"] = probe.get_factorized_gradients()
        probe.disable()
    return outputs


def run_with_probes(
    model,
    x_noisy: torch.Tensor,
    sigma: torch.Tensor,
    x_clean: torch.Tensor,
    y=None,
    a=None,
    residual_probe: Optional["ActivationProbe"] = None,
    grad_probe: Optional[GradientProbe] = None,
    grad_loss: str = "edm",
) -> Dict:
    """Single forward + backward capturing residuals and factorized gradients.

    Runs the model on x_noisy (same forward as run_with_residual_probe, so the
    residual activations are identical for a given sigma/noise draw), then
    backpropagates the EDM training loss to populate the gradient probe.
    Per-sample gradients are recoverable from (a, g) because the loss
    decomposes as a sum over samples (the 1/B·CHW mean scaling is uniform).

    Args:
        x_noisy: noisy input x_clean + sigma * eps (B, C, H, W)
        sigma:   noise level (B,)
        x_clean: clean target (B, C, H, W)

    Returns:
        dict with "denoised", "pred_noise" (both detached), "residual" if
        residual_probe given, "factorized_grads" if grad_probe given.
    """
    for p in (residual_probe, grad_probe):
        if p is not None:
            p.clear()
            p.enable()

    model_base = model.module if hasattr(model, "module") else model
    if not hasattr(model_base, "sigma_data"):
        raise NotImplementedError(
            "run_with_probes only supports EDM-style models (sigma_data weighting)"
        )

    with torch.enable_grad():
        x_hat = model(x_noisy, sigma, y=y, a=a)
        reduce_dims = list(range(1, x_hat.ndim))
        if grad_loss == "edm":
            sigma4 = sigma.view(-1, 1, 1, 1)
            weight = (sigma4**2 + model_base.sigma_data**2) / (sigma4 * model_base.sigma_data) ** 2
            loss = (weight * (x_hat - x_clean).pow(2)).mean()
        elif grad_loss == "l2":
            loss = (x_hat.float() - x_clean.float()).pow(2).mean(dim=reduce_dims).sum()
        elif grad_loss == "sum":
            loss = x_hat.float().mean(dim=reduce_dims).sum()
        else:
            raise ValueError(f"Unknown grad_loss: {grad_loss}")
        loss.backward()
    model.zero_grad(set_to_none=True)

    x_hat = x_hat.detach()
    outputs = {"denoised": x_hat}
    if residual_probe is not None:
        outputs["residual"] = residual_probe.get_activations()
    outputs["pred_noise"] = _pred_noise_from_denoised(x_noisy, x_hat, sigma)
    if grad_probe is not None:
        outputs["factorized_grads"] = grad_probe.get_factorized_gradients()
        grad_probe.disable()
    return outputs


def run_with_residual_probe(model, x_noisy, sigma, y=None, a=None, probe=None):
    if probe is not None:
        probe.clear()
        probe.enable()

    x_hat = model(x_noisy, sigma, y=y, a=a)

    outputs = {"denoised": x_hat}
    if probe is not None:
        outputs["residual"] = probe.get_activations()
    outputs["pred_noise"] = _pred_noise_from_denoised(x_noisy, x_hat, sigma)
    return outputs


def _pred_noise_from_denoised(x_noisy, x_hat, sigma):
    while sigma.ndim < x_noisy.ndim:
        sigma = sigma.view(-1, *([1] * (x_noisy.ndim - 1)))
    return (x_noisy - x_hat) / sigma


def default_residual_patterns(model):
    name = model.__class__.__name__.lower()
    if "dit" in name:
        return ["dit_backbone", "dit_final"]
    if "unet" in name:
        return ["enc.", "dec."]
    return []
