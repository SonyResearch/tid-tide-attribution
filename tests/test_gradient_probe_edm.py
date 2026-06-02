"""
Test GradientProbe on the real DiT-EDM model initialized from the CIFAR10 config.

For every captured layer, verifies that replaying the forward pass through the
module with `a` (captured input) and backpropagating `g` (captured output grad)
reproduces the exact same param.grad as the original loss.backward() call.

This covers: nn.Linear, nn.Embedding, nn.LayerNorm, nn.InstanceNorm2d,
             nn.Conv2d, nn.ConvTranspose2d.

Run via:
    srun --partition=sharedp --account=mt --gres=gpu:1 python tests/test_gradient_probe_edm.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from attribution.rtattrib.hooks import GradientProbe, materialize_grad

CONF_PATH = "configs/cifar10_dit_edm_fast200.yaml"
LOSS_SEED  = 0   # fixed so both passes use identical noise samples

# ---------------------------------------------------------------------------
# Model setup
# ---------------------------------------------------------------------------

def build_model(device):
    conf = OmegaConf.load(CONF_PATH)
    metadata = {
        "image_size": torch.Size([3, 32, 32]),
        "image_mean": torch.zeros(3, 1, 1),
        "image_std":  torch.ones(3, 1, 1),
        "label_dim":  10,
    }
    model_module = importlib.import_module("models." + conf.model.name)
    model = model_module.Model(conf.model, metadata).to(device)
    model.eval()
    return model, conf, metadata

# ---------------------------------------------------------------------------
# Gradient collection
# ---------------------------------------------------------------------------

def collect_traditional_grads(model, x, y):
    """Standard backward; returns {(layer_name, param_name): grad} for all params."""
    model.zero_grad()
    torch.manual_seed(LOSS_SEED)
    with torch.enable_grad():
        loss, _ = model.loss(x, y=y)
        loss.backward()
    result = {}
    for layer_name, module in model.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if param.grad is not None:
                result[(layer_name, param_name)] = param.grad.clone()
    return result



def collect_factorized_grads(model, x, y):
    """GradientProbe context; returns {(layer_name, param_name): materialized_grad}."""
    model.zero_grad()
    probe = GradientProbe(model)
    torch.manual_seed(LOSS_SEED)
    with probe:
        with torch.enable_grad():
            loss, _ = model.loss(x, y=y)
            loss.backward()

    named = dict(model.named_modules())
    result = {}
    for layer_name, (a, g) in probe.get_factorized_gradients().items():
        module = named.get(layer_name)
        if module is None or a is None or g is None:
            continue
        for param_name, grad in materialize_grad(module, a, g).items():
            result[(layer_name, param_name)] = grad
    return result

# ---------------------------------------------------------------------------
# Main test
# ---------------------------------------------------------------------------

def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    model, conf, _ = build_model(device)
    print(f"Model: {conf.model.name}, params={sum(p.numel() for p in model.parameters()):,}\n")

    B = 8
    torch.manual_seed(42)
    x = torch.randn(B, 3, 32, 32, device=device)
    y = torch.zeros(B, 10, device=device)
    y[torch.arange(B), torch.randint(10, (B,))] = 1.0

    trad  = collect_traditional_grads(model, x, y)
    facto = collect_factorized_grads(model, x, y)

    # Report any params that appear only in one side
    only_trad  = sorted(set(trad) - set(facto))
    only_facto = sorted(set(facto) - set(trad))
    if only_trad:
        print(f"WARNING — in traditional only (probe missed): {only_trad}")
    if only_facto:
        print(f"WARNING — in factorized only (spurious): {only_facto}")

    common = sorted(set(trad) & set(facto))
    print(f"{'Layer.Param':<65} {'max_diff':>10}  {'rel_diff':>10}  status")
    print("-" * 95)

    all_ok = True
    for layer_name, param_name in common:
        t = trad[(layer_name, param_name)]
        f = facto[(layer_name, param_name)]
        max_diff = (t - f).abs().max().item()
        rel_diff = max_diff / (t.abs().max().item() + 1e-8)
        ok = max_diff < 1e-4
        if not ok:
            all_ok = False
        key = f"{layer_name}.{param_name}"
        print(f"{key:<65} {max_diff:>10.2e}  {rel_diff:>10.2e}  {'OK' if ok else 'FAIL'}")

    print()
    missed = len(only_trad)
    if all_ok and missed == 0:
        print(f"All {len(common)} parameters passed.")
    elif all_ok and missed > 0:
        print(f"{len(common)} parameters passed, but {missed} were not captured by the probe.")
    else:
        print("FAILED — see rows above.")

    # Full named_parameters audit: list every param that is not verified or failed
    failed_keys  = {(ln, pn) for ln, pn in common
                    if (trad[(ln,pn)] - facto[(ln,pn)]).abs().max().item() >= 1e-4}
    verified_keys = set(common)
    all_param_keys = {(ln, pn)
                      for ln, mod in model.named_modules()
                      for pn, _ in mod.named_parameters(recurse=False)}
    not_verified = sorted(all_param_keys - verified_keys)

    print()
    print("=" * 60)
    print("Parameters not verified or failed:")
    print("=" * 60)
    for ln, pn in sorted(failed_keys):
        print(f"  FAIL     {ln}.{pn}")
    for ln, pn in not_verified:
        print(f"  UNVERIFIED  {ln}.{pn}")
    if not failed_keys and not not_verified:
        print("  (none)")

    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    run()
