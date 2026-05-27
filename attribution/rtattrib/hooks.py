from dataclasses import dataclass
from typing import Dict, List, Optional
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
