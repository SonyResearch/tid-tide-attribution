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


class GradientProbe:
    """Captures factorized per-layer gradients for all linear-type layers.

    For a Linear layer y = xW^T, the full weight gradient factors as ∇W = g^T @ a,
    where a = input activation and g = ∂L/∂y (output pre-activation gradient).
    Storing (a, g) per layer avoids materializing the full gradient tensor while
    preserving enough information to reconstruct per-sample gradient similarities.

    Covers torch.nn.Linear, torch.nn.Embedding, and torch.nn.LayerNorm.
    """

    TARGET_TYPES = (
        torch.nn.Linear,
        torch.nn.Embedding,
        torch.nn.LayerNorm,
        torch.nn.InstanceNorm2d,
        torch.nn.Conv2d,
        torch.nn.ConvTranspose2d,
    )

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
    """Reconstruct parameter gradients from captured (a, g) by replaying through the module.

    For any deterministic module, running `module(a).backward(g)` yields the same
    param.grad as the original backward pass, because `a` and `g` are exactly the
    input activation and output pre-activation gradient recorded during that pass.

    Works for: nn.Linear, nn.Conv2d, nn.ConvTranspose2d, nn.LayerNorm,
               nn.InstanceNorm2d, nn.Embedding, and custom wrappers thereof.

    Returns {param_name: reconstructed_grad} for parameters of this module only
    (recurse=False).  Returns {} if the module has no learnable parameters or if
    the output does not depend on any parameter (e.g. affine=False norms).
    """
    if a is None or g is None:
        return {}
    a = a.detach()
    g = g.detach()

    param_req = {}
    for name, p in module.named_parameters(recurse=False):
        param_req[name] = p.requires_grad
        p.requires_grad_(True)
        p.grad = None

    grads = {}
    try:
        with torch.enable_grad():
            if isinstance(module, torch.nn.Embedding) and a.is_floating_point():
                # a is one-hot float: use matrix multiply to replay (module(int) won't accept floats)
                out = a @ module.weight
            else:
                out = module(a)
            if not out.requires_grad:
                return {}
            out.backward(g)
        for name, p in module.named_parameters(recurse=False):
            if p.grad is not None:
                grads[name] = p.grad.clone()
    finally:
        for name, p in module.named_parameters(recurse=False):
            p.grad = None
            p.requires_grad_(param_req[name])

    return grads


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


def run_with_probe(model, x_noisy, sigma, y=None, a=None, probe=None):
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
