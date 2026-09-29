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


# Stable-Audio-3's LayerNorm (not a torch.nn.LayerNorm subclass); None if unavailable
try:
    from stable_audio_3.models.transformer import LayerNorm as SA3LayerNorm
except Exception:
    SA3LayerNorm = None


def is_sa3_layernorm(module) -> bool:
    """True iff `module` is Stable-Audio-3's LayerNorm (False when that package is
    not importable).
    """
    return SA3LayerNorm is not None and isinstance(module, SA3LayerNorm)


class GradientProbe:
    """Captures factorized per-layer gradients (a, g), with a the layer input and g
    the gradient w.r.t. the layer output, so that grad_W = g^T a.

    Covers Linear, Embedding, LayerNorm, Conv1d/Conv2d/ConvTranspose2d,
    InstanceNorm2d, and Stable-Audio-3's LayerNorm when importable.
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
        """Return {layer_name: (a, g)} for all captured layers."""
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
            # inp[0]: (B, ..., in_features), or integer indices for Embedding
            if inp and inp[0] is not None:
                a = inp[0]
                if isinstance(module, torch.nn.Embedding) and not a.is_floating_point():
                    # integer indices -> one-hot, so that grad_W = one_hot(idx)^T g
                    a = torch.nn.functional.one_hot(a, num_classes=module.num_embeddings).float()
                self._inputs[name] = a.detach()
        return _fn

    def _bwd_hook(self, name):
        def _fn(_module, _grad_input, grad_output):
            # grad_output[0]: (B, ..., out_features)
            if grad_output and grad_output[0] is not None:
                self._grad_outputs[name] = grad_output[0].detach()
        return _fn


def materialize_grad(module: torch.nn.Module, a: torch.Tensor, g: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Reconstruct the parameter gradients of `module` from the probe's (a, g) with
    closed-form formulas. Returns {param_name: grad}, or {} for unsupported or
    parameter-less layers.
    """
    if a is None or g is None:
        return {}

    import torch.nn.functional as F  # local import avoids a circular import

    # Embedding: a is either one-hot floats or integer indices
    if isinstance(module, torch.nn.Embedding):
        gf = g.float().detach().reshape(-1, g.shape[-1])  # (B*T, embed_dim)
        if a.is_floating_point():
            # float a (e.g. one-hot): grad_W = a^T g
            af = a.float().detach().reshape(-1, a.shape[-1])  # (B*T, vocab)
            return {"weight": af.T @ gf}
        else:
            # integer a: grad_W[i] = sum of g over positions with a == i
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
        a_flat = a.reshape(-1, a.shape[-1])  # (B*T, in_dim)
        g_flat = g.reshape(-1, g.shape[-1])  # (B*T, out_dim)
        result = {"weight": g_flat.T @ a_flat}
        if module.bias is not None:
            result["bias"] = g_flat.sum(0)
        return result

    if isinstance(module, torch.nn.Conv1d):
        # weight gradient via torch's conv1d weight-grad kernel (stride, padding, dilation, groups)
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
                          stride=module.stride)  # (B, C_in*kH*kW, L)
        g_flat = g.reshape(B, g.shape[1], -1)  # (B, C_out, L)
        grad_w = torch.bmm(g_flat, x_unf.mT).sum(0)  # (C_out, C_in*kH*kW)
        result = {"weight": grad_w.reshape_as(module.weight)}
        if module.bias is not None:
            result["bias"] = g_flat.sum(dim=[0, 2])
        return result

    if isinstance(module, torch.nn.ConvTranspose2d) and all(p == 0 for p in module.padding):
        kH, kW = module.kernel_size
        sH, sW = module.stride
        dH, dW = module.dilation
        H, W, C_out = a.shape[2], a.shape[3], g.shape[1]
        x_flat = a.reshape(B, a.shape[1], H * W)  # (B, C_in, L)
        patches = [
            g[:, :, ki*dH:ki*dH + H*sH:sH, kj*dW:kj*dW + W*sW:sW].reshape(B, C_out, -1)
            for ki in range(kH) for kj in range(kW)
        ]
        g_unf  = torch.stack(patches, dim=2).reshape(B, C_out * kH * kW, H * W)
        grad_w = torch.bmm(x_flat, g_unf.mT).sum(0)  # (C_in, C_out*kH*kW)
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
        # scale/shift stored as gamma/beta; gradients only for actual Parameters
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
    """Forward + backward of the EDM denoising loss to capture factorized gradients.
    Must be called outside torch.inference_mode() / torch.no_grad().

    Args:
        model:   the diffusion model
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

    # enable grads even inside a no_grad context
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
    """Single forward + backward capturing residual activations and factorized
    gradients of the EDM training loss.

    Args:
        x_noisy: noisy input x_clean + sigma * eps (B, C, H, W)
        sigma:   noise level (B,)
        x_clean: clean target (B, C, H, W)

    Returns:
        dict with "denoised" and "pred_noise" (detached), "residual" if
        residual_probe is given, and "factorized_grads" if grad_probe is given.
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
