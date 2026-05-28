"""
Test GradientProbe on the real DiT-EDM model initialized from the CIFAR10 config.

For every nn.Linear layer, verifies that g^T @ a equals W.grad from a standard
loss.backward() call, using synthetic data shaped like real CIFAR10 batches.

Run via SLURM (GPU required for the model):
    sbatch tests/test_gradient_probe_edm.sh
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import importlib
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from attribution.rtattrib.hooks import GradientProbe

# ---------------------------------------------------------------------------
# Config + model setup
# ---------------------------------------------------------------------------

CONF_PATH = "configs/cifar10_dit_edm_fast200.yaml"

def build_model(device):
    conf = OmegaConf.load(CONF_PATH)
    # Minimal metadata matching CIFAR10 preprocessed dataset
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
# Gradient comparison helpers
# ---------------------------------------------------------------------------

LOSS_SEED = 0  # fixed so both passes use identical noise samples


def collect_traditional_grads(model, x, y, device):
    model.zero_grad()
    torch.manual_seed(LOSS_SEED)
    with torch.enable_grad():
        loss, _ = model.loss(x, y=y)
        loss.backward()
    return {
        name: module.weight.grad.clone()
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and module.weight.grad is not None
    }


def collect_factorized_grads(model, x, y, device):
    model.zero_grad()
    probe = GradientProbe(model)
    torch.manual_seed(LOSS_SEED)
    with probe:
        with torch.enable_grad():
            loss, _ = model.loss(x, y=y)
            loss.backward()

    named = dict(model.named_modules())
    result = {}
    for name, (a, g) in probe.get_factorized_gradients().items():
        if name not in named or not isinstance(named[name], nn.Linear):
            continue
        if a is None or g is None:
            continue
        a_flat = a.reshape(-1, a.shape[-1])
        g_flat = g.reshape(-1, g.shape[-1])
        result[name] = g_flat.T @ a_flat
    return result

# ---------------------------------------------------------------------------
# Main test
# ---------------------------------------------------------------------------

def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    model, conf, metadata = build_model(device)
    print(f"Model: {conf.model.name}, params={sum(p.numel() for p in model.parameters()):,}\n")

    # Synthetic batch shaped like real CIFAR10 data
    B = 8
    torch.manual_seed(42)
    x = torch.randn(B, 3, 32, 32, device=device)
    y = torch.zeros(B, 10, device=device)
    y[torch.arange(B), torch.randint(10, (B,))] = 1.0

    trad  = collect_traditional_grads(model, x, y, device)
    facto = collect_factorized_grads(model, x, y, device)

    assert set(trad) == set(facto), (
        f"Layer sets differ:\n  traditional only: {sorted(set(trad)-set(facto))}"
        f"\n  factorized only:  {sorted(set(facto)-set(trad))}"
    )

    print(f"{'Layer':<55} {'max_diff':>10}  {'rel_diff':>10}  status")
    print("-" * 85)

    all_ok = True
    for name in sorted(trad):
        t = trad[name]
        f = facto[name]
        max_diff = (t - f).abs().max().item()
        rel_diff = max_diff / (t.abs().max().item() + 1e-8)
        ok = max_diff < 1e-3
        if not ok:
            all_ok = False
        print(f"{name:<55} {max_diff:>10.2e}  {rel_diff:>10.2e}  {'OK' if ok else 'FAIL'}")

    print()
    if all_ok:
        print(f"All {len(trad)} Linear layers passed.")
    else:
        print("FAILED — see rows above.")
        sys.exit(1)


if __name__ == "__main__":
    run()
