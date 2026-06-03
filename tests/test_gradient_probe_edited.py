"""
Verify that GradientProbe captures factorized gradients that match the
materialised weight gradients from a standard loss.backward() call.

For a Linear layer y = x W^T + b:
    W.grad  =  g^T @ a   (sum over batch and sequence dims)

where a = input activation and g = output pre-activation gradient.

This identity holds exactly for nn.Linear.  LayerNorm and Embedding are
captured by the probe but their reconstruction is different, so we only
check Linear layers here.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from attribution.attrib_utils import compute_loss
import torch
import torch.nn as nn
from torch.func import vmap
from torch.utils.checkpoint import checkpoint

from attribution.rtattrib.hooks import GradientProbe


# ---------------------------------------------------------------------------
# Small model with both 2-D (MLP) and 3-D (sequence) linear paths
# ---------------------------------------------------------------------------

class SmallTransformerBlock(nn.Module):
    def __init__(self, d=32, heads=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.qkv   = nn.Linear(d, 3 * d)
        self.proj  = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.mlp1  = nn.Linear(d, d * 4)
        self.mlp2  = nn.Linear(d * 4, d)
        self.heads = heads

    def forward(self, x):
        B, T, d = x.shape
        h = self.heads
        # Self-attention (no masking for simplicity)
        qkv = self.qkv(self.norm1(x)).reshape(B, T, 3, h, d // h)
        q, k, v = qkv.unbind(2)
        attn = (q @ k.transpose(-2, -1)) / (d // h) ** 0.5
        attn = attn.softmax(-1)
        out = (attn @ v).reshape(B, T, d)
        x = x + self.proj(out)
        # MLP
        x = x + self.mlp2(torch.relu(self.mlp1(self.norm2(x))))
        return x


class TestModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(8, 32)
        self.block = SmallTransformerBlock(d=32)
        self.head  = nn.Linear(32, 4)

    def forward(self, x):
        if x.dim() < 2: # For vmap test, add a dummy sequence dimension
            x = x.unsqueeze(0)  # (1, 8)
        x = self.embed(x).unsqueeze(1).expand(-1, 6, -1)  # (B, T, 32)
        x = self.block(x)
        # x = checkpoint(self.block, x)  # Test that checkpointing works with GradientProbe
        return self.head(x.mean(1))                        # (B, 4)


# ---------------------------------------------------------------------------

def collect_traditional_grads(model, x, target):
    """Standard backward pass; returns {name: W.grad} for all Linear layers."""
    model.zero_grad()
    loss = ((model(x) - target) ** 2).mean()
    loss.backward()
    return {
        name: module.weight.grad.clone()
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and module.weight.grad is not None
    }

def collect_factorized_grads(model, x, target):
    """GradientProbe context manager; reconstructs W.grad from (a, g)."""
    model.zero_grad()
    probe = GradientProbe(model)
    with probe:
        loss = ((model(x) - target) ** 2).mean()
        loss.backward()

    result = {}
    named = dict(model.named_modules())
    for name, (a, g) in probe.get_factorized_gradients().items():
        if name not in named or not isinstance(named[name], nn.Linear):
            continue
        if a is None or g is None:
            continue
        # Flatten batch + sequence dims, leaving feature dims last
        a_flat = a.reshape(-1, a.shape[-1])   # (N, in_features)
        g_flat = g.reshape(-1, g.shape[-1])   # (N, out_features)
        result[name] = g_flat.T @ a_flat      # (out_features, in_features)
    return result


def collect_factorized_grads_persample(model, x, target):
    """GradientProbe context manager; reconstructs W.grad from (a, g)."""
    model.zero_grad()
    probe = GradientProbe(model)
    with probe:
        loss = ((model(x) - target) ** 2).mean()
        loss.backward()

    result = {}
    named = dict(model.named_modules())
    for name, (a, g) in probe.get_factorized_gradients().items():
        if name not in named or not isinstance(named[name], nn.Linear):
            continue
        if a is None or g is None:
            continue
        # Flatten batch + sequence dims, leaving feature dims last
        a_flat = a.reshape(-1, a.shape[-1])   # (N, in_features)
        g_flat = g.reshape(-1, g.shape[-1])   # (N, out_features)
        # result[name] = g_flat.T @ a_flat      # (out_features, in_features)
        result[name] = torch.einsum("bo,bi->boi", g_flat, a_flat)    # (in_features, out_features) matches nn.Linear's weight shape
    return result

def compute_loss(model,
                 weights,
                 buffers,
                 x,
                 target,
                 ):
    # Forward pass
    output = torch.func.functional_call(
        model, (weights, buffers), args=(x)
        )

    loss = ((output - target) ** 2).mean()
    return loss

def run():
    batch_size = 18
    torch.manual_seed(0)
    model  = TestModel()
    x      = torch.randn(batch_size, 8)
    target = torch.randn(batch_size, 4)

    trad  = collect_traditional_grads(model, x, target)
    facto = collect_factorized_grads(model, x, target)
    facto_ps = collect_factorized_grads_persample(model, x, target)

    weights = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    grads_fn = torch.func.grad(compute_loss, has_aux=False, argnums=1)    
    gs = vmap(grads_fn,
                in_dims=(None, None, None, 0, 0),
                randomness='different')(
                    model,
                    weights,
                    buffers,
                    x,
                    target
                )    
    # print(f'{gs.keys()=}')
    # print(f'{facto.keys()=}')
    # print(f'{facto_ps.keys()=}')

    # print(f'{gs["embed.weight"].shape=}')
    # print(f'{facto["embed"].shape=}')
    # print(f'{facto_ps["embed"].shape=}')

    print(f'{gs["embed.weight"]/batch_size=}')
    print(f'{facto_ps["embed"]=}')
    assert torch.allclose(gs["embed.weight"]/batch_size, facto_ps["embed"]), "Per-sample factorized gradients do not match vmap-computed gradients."

    assert set(trad) == set(facto), (
        f"Layer mismatch:\n  traditional: {sorted(trad)}\n  factorized:  {sorted(facto)}"
    )

    # all_ok = True
    # for name in sorted(trad):
    #     t = trad[name]
    #     f = facto[name]
    #     max_diff = (t - f).abs().max().item()
    #     rel_diff = max_diff / (t.abs().max().item() + 1e-8)
    #     status = "OK" if max_diff < 1e-4 else "FAIL"
    #     if status == "FAIL":
    #         all_ok = False
    #     print(f"[{status}] {name:40s}  max_diff={max_diff:.2e}  rel_diff={rel_diff:.2e}")

    # assert all_ok, "One or more layers failed the gradient check."
    # print("\nAll Linear layers match.")


if __name__ == "__main__":
    run()
