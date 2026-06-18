"""Sanity checks for the GradientProbe gradient helpers.

Two independent code paths are verified, each with its own tiny single-layer models:

1. grad_pool_layer / grad_norm_sq / grad_dot_prod  (the KFAC ghost-product path):
   Two samples (B=1 each) are run through forward+backward; the probe-based
   ||∇params||² and <∇params_q, ∇params_z> are compared against the true per-sample
   param.grad values.  For layers with bias, the comparison includes both weight.grad
   and bias.grad (probe packs them via the augmented-input / concatenation trick).

2. materialize_grad  (the closed-form per-layer reconstruction path):
   One forward+backward (B>1, random upstream grad) is run; the parameter gradients
   reconstructed from the captured (a, g) are compared element-wise against autograd's
   param.grad.  Covers every type materialize_grad supports — including the newly added
   Conv1d (plain / strided+dilated / depthwise-grouped) and Stable-Audio-3's custom
   LayerNorm (with and without bias).

Run via:
    python tests/test_grad_helpers.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Stable-Audio-3 (vendored) is needed for the SA3 LayerNorm materialize case.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stable-audio-3"))

import torch
import torch.nn as nn

from attribution.rtattrib.hooks import GradientProbe, materialize_grad, SA3LayerNorm
from attribution.rtattrib.attrib_utils import grad_pool_layer, grad_norm_sq, grad_dot_prod

TOL = 1e-3


# ---------------------------------------------------------------------------
# Tiny single-layer wrappers
# ---------------------------------------------------------------------------

class _Wrap(nn.Module):
    """Wraps a single layer; loss = layer(x).sum() so ∂loss/∂output = ones."""
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        return self.layer(x).sum()


# (case_name, nn.Module, sample_shape).  Only layer types grad_pool_layer supports.
# Conv1d here is groups=1 (the ghost product, like Conv2d, assumes a dense weight; the
# depthwise/grouped case is covered only by the materialize_grad section below).
CASES = [
    ("Linear (L=1)",           nn.Linear(16, 32),                                   (1, 16)),
    ("Linear (L=1, no bias)",  nn.Linear(16, 32, bias=False),                       (1, 16)),
    ("Linear (seq L=8)",       nn.Linear(16, 32),                                   (1, 8, 16)),
    ("Conv1d",                 nn.Conv1d(3, 8, kernel_size=3, padding=1),            (1, 3, 16)),
    ("Conv1d (no bias)",       nn.Conv1d(3, 8, kernel_size=3, padding=1, bias=False),(1, 3, 16)),
    ("Conv2d",                 nn.Conv2d(3, 8, kernel_size=2, stride=2),             (1, 3, 16, 16)),
    ("Conv2d (no bias)",       nn.Conv2d(3, 8, kernel_size=2, stride=2, bias=False), (1, 3, 16, 16)),
    ("ConvTranspose2d",        nn.ConvTranspose2d(4, 8, kernel_size=2, stride=2),    (1, 4, 8, 8)),
    ("ConvTranspose2d (no b)", nn.ConvTranspose2d(4, 8, 2, stride=2, bias=False),   (1, 4, 8, 8)),
    ("LayerNorm",              nn.LayerNorm(16),                                     (1, 8, 16)),
    ("LayerNorm (no bias)",    nn.LayerNorm(16, elementwise_affine=True),            (1, 8, 16)),
    ("InstanceNorm2d",         nn.InstanceNorm2d(4, affine=True),                   (1, 4, 8, 8)),
]

if SA3LayerNorm is not None:
    CASES.append(("SA3 LayerNorm",        SA3LayerNorm(16, bias=False), (1, 8, 16)))
    CASES.append(("SA3 LayerNorm (bias)", SA3LayerNorm(16, bias=True),  (1, 8, 16)))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def collect_one(model, probe, x):
    """Run one forward+backward (B=1) and return (param_grads, factorized).

    param_grads: dict {(layer_name, param_name): grad_tensor}
    factorized:  dict {layer_name: (a, g)}  from GradientProbe
    """
    model.zero_grad()
    probe.clear()
    probe.enable()
    with torch.enable_grad():
        model(x).backward()
    probe.disable()

    param_grads = {
        (lname, pname): p.grad.clone()
        for lname, mod in model.named_modules()
        for pname, p in mod.named_parameters(recurse=False)
        if p.grad is not None
    }
    return param_grads, probe.get_factorized_gradients()


def true_norm(grads, lname):
    """Σ_p ||∇p||²_F  over every parameter of the layer (weight/bias, gamma/beta, …)."""
    return sum(
        gr.float().pow(2).sum().item()
        for key, gr in grads.items()
        if key[0] == lname
    )


def true_dot(grads1, grads2, lname):
    """Σ_p ∇p₁·∇p₂  over every parameter of the layer, both samples."""
    return sum(
        (grads1[key].float().flatten() @ grads2[key].float().flatten()).item()
        for key in grads1
        if key[0] == lname and key in grads2
    )


def relerr(pred, ref):
    return abs(pred - ref) / (abs(ref) + 1e-8)


# ---------------------------------------------------------------------------
# materialize_grad cases  (closed-form param-grad reconstruction)
# ---------------------------------------------------------------------------

# (case_name, layer, sample_shape).  sample_shape is None for Embedding (int indices).
MATERIALIZE_CASES = [
    ("Linear",                 nn.Linear(16, 8),                                                 (4, 16)),
    ("Linear (no bias)",       nn.Linear(16, 8, bias=False),                                     (4, 16)),
    ("Linear (seq)",           nn.Linear(16, 8),                                                 (4, 5, 16)),
    ("Embedding",              nn.Embedding(20, 8),                                              None),
    ("Conv1d",                 nn.Conv1d(6, 10, kernel_size=5, padding=2),                       (4, 6, 32)),
    ("Conv1d (strided/dil)",   nn.Conv1d(6, 10, 3, stride=2, dilation=2, padding=3, bias=False), (4, 6, 32)),
    ("Conv1d (depthwise)",     nn.Conv1d(6, 6, 7, groups=6, padding=3, bias=False),              (4, 6, 32)),
    ("Conv2d",                 nn.Conv2d(3, 8, kernel_size=2, stride=2),                         (4, 3, 16, 16)),
    ("Conv2d (no bias)",       nn.Conv2d(3, 8, kernel_size=2, stride=2, bias=False),             (4, 3, 16, 16)),
    ("ConvTranspose2d",        nn.ConvTranspose2d(4, 8, kernel_size=2, stride=2),                (4, 4, 8, 8)),
    ("ConvTranspose2d (no b)", nn.ConvTranspose2d(4, 8, 2, stride=2, bias=False),                (4, 4, 8, 8)),
    ("LayerNorm",              nn.LayerNorm(16),                                                 (4, 5, 16)),
    ("InstanceNorm2d",         nn.InstanceNorm2d(4, affine=True),                                (4, 4, 8, 8)),
]

if SA3LayerNorm is not None:
    MATERIALIZE_CASES.append(("SA3 LayerNorm",        SA3LayerNorm(16, bias=False), (4, 5, 16)))
    MATERIALIZE_CASES.append(("SA3 LayerNorm (bias)", SA3LayerNorm(16, bias=True),  (4, 5, 16)))


def materialize_one(layer, x_shape):
    """Run one B>1 forward+backward with a random upstream grad; return
    (reconstructed_grads, true_grads) keyed by parameter name.

    Loss = (out * w).sum() with w ~ N(0,1) makes ∂loss/∂out = w (non-trivial, varying),
    and — being linear in `out` — makes the full param.grad equal the batch-summed
    gradient that materialize_grad reconstructs from a single (a, g) pair.
    """
    for p in layer.parameters():
        p.requires_grad_(True)
    layer.zero_grad(set_to_none=True)

    if isinstance(layer, nn.Embedding):
        x = torch.randint(0, layer.num_embeddings, (4, 5))
    else:
        x = torch.randn(*x_shape)

    probe = GradientProbe(layer)
    with probe:
        out = layer(x)
        (out.float() * torch.randn_like(out.float())).sum().backward()

    fg = probe.get_factorized_gradients()
    assert len(fg) == 1, f"expected exactly one captured layer, got {list(fg)}"
    (a, g), = fg.values()
    rec  = materialize_grad(layer, a, g)
    true = {pn: p.grad for pn, p in layer.named_parameters()
            if p.requires_grad and p.grad is not None}
    return rec, true


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run():
    torch.manual_seed(0)
    all_ok = True

    hdr = f"{'Case':<30} {'norm_err':>10}  {'dot_err':>10}  status"
    print(hdr)
    print("-" * len(hdr))

    for case_name, layer, x_shape in CASES:
        model = _Wrap(layer)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(True)

        probe = GradientProbe(model)
        named_mods = dict(model.named_modules())

        x1 = torch.randn(*x_shape)
        x2 = torch.randn(*x_shape)

        grads1, fz1 = collect_one(model, probe, x1)
        grads2, fz2 = collect_one(model, probe, x2)

        if "layer" not in fz1 or "layer" not in fz2:
            print(f"{case_name:<30}  SKIP (not captured)")
            continue

        a1, g1 = fz1["layer"]
        a2, g2 = fz2["layer"]

        if a1 is None or g1 is None or not a1.is_floating_point():
            print(f"{case_name:<30}  SKIP (integer/None)")
            continue

        mod = named_mods["layer"]

        a1p, g1p = grad_pool_layer(a1, g1, mod)
        a2p, g2p = grad_pool_layer(a2, g2, mod)
        probe_n = grad_norm_sq(a1p, g1p).item()
        probe_d = grad_dot_prod(a1p, g1p, a2p, g2p).item()

        true_n = true_norm(grads1, "layer")
        true_d = true_dot(grads1, grads2, "layer")

        n_err = relerr(probe_n, true_n)
        d_err = relerr(probe_d, true_d)

        ok = n_err < TOL and d_err < TOL
        all_ok = all_ok and ok

        status = "OK" if ok else "FAIL"
        print(f"{case_name:<30} {n_err:>10.2e}  {d_err:>10.2e}  {status}")

    return all_ok


def run_materialize():
    """Verify materialize_grad reconstructs autograd's param.grad for every supported type."""
    torch.manual_seed(0)
    all_ok = True

    hdr = f"{'Case':<30} {'params':>22} {'max_relerr':>12}  status"
    print(hdr)
    print("-" * len(hdr))

    for case_name, layer, x_shape in MATERIALIZE_CASES:
        rec, true = materialize_one(layer, x_shape)

        missing = [pn for pn in true if pn not in rec]
        worst   = 0.0
        for pn, tg in true.items():
            if pn in rec:
                worst = max(worst, relerr_tensor(rec[pn], tg))

        ok = (not missing) and worst < TOL
        all_ok = all_ok and ok

        pnames = ",".join(true.keys()) or "(none)"
        result = f"MISSING {missing}" if missing else f"{worst:.2e}"
        status = "OK" if ok else "FAIL"
        print(f"{case_name:<30} {pnames:>22} {result:>12}  {status}")

    return all_ok


def relerr_tensor(pred, ref):
    return ((pred - ref).abs().max() / (ref.abs().max() + 1e-8)).item()


if __name__ == "__main__":
    print("=" * 70)
    print("grad_pool_layer / grad_norm_sq / grad_dot_prod")
    print("=" * 70)
    ok_pool = run()

    print("\n" + "=" * 70)
    print("materialize_grad — reconstructed param grads vs autograd")
    print("=" * 70)
    ok_mat = run_materialize()

    print()
    if ok_pool and ok_mat:
        print("All assertions passed.")
    else:
        print("FAILURES detected.")
        sys.exit(1)
