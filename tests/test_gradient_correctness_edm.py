"""
Test GradientProbe on the real DiT-EDM model from the CIFAR10 config.

A single loss.backward() is run with the probe active.  That one pass sets
param.grad on every parameter AND lets the probe hooks record (a, g) for every
tracked layer.  We then reconstruct each parameter's gradient directly from
(a, g) using the closed-form formulas — no second backward, no module(a).backward(g).

Covered layer types:
  nn.Linear, nn.LayerNorm, nn.InstanceNorm2d, nn.Conv2d, nn.ConvTranspose2d

nn.Embedding is skipped: the probe captures integer indices for 'a', so a
direct formula requires index_add bookkeeping that is out of scope here.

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
LOSS_SEED  = 0


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model(device):
    conf = OmegaConf.load(CONF_PATH)
    meta = {
        "image_size": torch.Size([3, 32, 32]),
        "image_mean": torch.zeros(3, 1, 1),
        "image_std":  torch.ones(3, 1, 1),
        "label_dim":  10,
    }
    m = importlib.import_module("models." + conf.model.name)
    model = m.Model(conf.model, meta).to(device)
    model.eval()
    return model, conf




# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    model, conf = build_model(device)
    print(f"Model: {conf.model.name}, params={sum(p.numel() for p in model.parameters()):,}\n")

    B = 8
    torch.manual_seed(42)
    x = torch.randn(B, 3, 32, 32, device=device)
    y = torch.zeros(B, 10, device=device)
    y[torch.arange(B), torch.randint(10, (B,))] = 1.0

    for p in model.parameters():
        p.requires_grad_(True)

    # Single backward pass: probe hooks fire during this pass, param.grad is also set here.
    model.zero_grad()
    probe = GradientProbe(model)
    torch.manual_seed(LOSS_SEED)
    with probe:
        with torch.enable_grad():
            loss, _ = model.loss(x, y=y)
            loss.backward()

    named_mods = dict(model.named_modules())

    # Collect param.grad (from the single backward above)
    true_grads = {
        (lname, pname): p.grad.clone()
        for lname, mod in named_mods.items()
        for pname, p in mod.named_parameters(recurse=False)
        if p.grad is not None
    }

    # Reconstruct gradients from (a, g) — no second backward
    recon_grads = {}
    for lname, (a, g) in probe.get_factorized_gradients().items():
        mod = named_mods.get(lname)
        if mod is None:
            continue
        for pname, grad in materialize_grad(mod, a, g).items():
            recon_grads[(lname, pname)] = grad

    # Report coverage
    only_true  = sorted(set(true_grads) - set(recon_grads))
    only_recon = sorted(set(recon_grads) - set(true_grads))
    if only_true:
        print(f"Not reconstructed (probe skipped): {only_true}\n")
    if only_recon:
        print(f"Spurious reconstructions: {only_recon}\n")

    common = sorted(set(true_grads) & set(recon_grads))
    print(f"{'Layer.Param':<65} {'max_diff':>10}  {'rel_diff':>10}  status")
    print("-" * 95)

    all_ok = True
    failed_keys = set()
    for lname, pname in common:
        t = true_grads[(lname, pname)]
        r = recon_grads[(lname, pname)]
        max_diff = (t - r).abs().max().item()
        rel_diff = max_diff / (t.abs().max().item() + 1e-8)
        ok = max_diff < 1e-4
        if not ok:
            all_ok = False
            failed_keys.add((lname, pname))
        print(f"{lname}.{pname:<65} {max_diff:>10.2e}  {rel_diff:>10.2e}  {'OK' if ok else 'FAIL'}")

    # Audit
    all_param_keys = {
        (ln, pn)
        for ln, mod in named_mods.items()
        for pn, _ in mod.named_parameters(recurse=False)
    }
    not_verified = sorted(all_param_keys - set(common))

    print()
    print("=" * 60)
    print("Parameters not verified or failed:")
    print("=" * 60)
    for ln, pn in sorted(failed_keys):
        print(f"  FAIL       {ln}.{pn}")
    for ln, pn in not_verified:
        print(f"  UNVERIFIED {ln}.{pn}")
    if not failed_keys and not not_verified:
        print("  (none)")

    print()
    print(f"Verified: {len(common)}  Failed: {len(failed_keys)}  Unverified: {len(not_verified)}")

    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    run()
