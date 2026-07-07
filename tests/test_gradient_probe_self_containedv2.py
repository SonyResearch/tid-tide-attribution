import torch
import torch.nn as nn
import torch.optim as optim
import random
from torch.func import vmap
from torch.utils.checkpoint import checkpoint
from typing import Dict, List, Optional, Tuple
import torch.nn.functional as F
# from torch.autograd.function import once_differentiable

# Set a fixed seed for reproducibility
seed = 42
torch.manual_seed(seed)
random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # For multi-GPU setups
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Define a simple Transformer model
class SimpleTransformer(nn.Module):
    def __init__(self, input_dim, model_dim, num_heads, num_layers, output_dim):
        super(SimpleTransformer, self).__init__()
        self.src_embedding = nn.Embedding(input_dim, model_dim)
        self.tgt_embedding = nn.Embedding(input_dim, model_dim)
        self.transformer = nn.Transformer(d_model=model_dim, nhead=num_heads, num_encoder_layers=num_layers)
        self.fc_out = nn.Linear(model_dim, output_dim)

    def forward(self, src, tgt):
        src = self.src_embedding(src)
        tgt = self.tgt_embedding(tgt)
        output = self.transformer(src, tgt)
        # output = checkpoint(self.transformer, src, tgt, use_reentrant=False)
        return self.fc_out(output)

def compute_loss(model,
                 weights,
                 buffers,
                 src,
                 tgt,
                 ):

    # Forward pass
    output = torch.func.functional_call(
        model, (weights, buffers), args=(src.unsqueeze(1), tgt[:-1].unsqueeze(1))
        )

    # Reshape output and target for loss calculation
    output = output.view(-1, output_dim)
    tgt = tgt[1:].view(-1)  # Shift target sequence by one
    loss = criterion_mean(output, tgt)
    return loss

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


def materialize_grad(module: torch.nn.Module, a: torch.Tensor, g: torch.Tensor, batch_first=True, aggregation=True) -> Dict[str, torch.Tensor]:
    """Reconstruct parameter gradients from probe's (a, g) using closed-form formulas.

    Never calls the module or any backward pass.  Only the module *type* is
    inspected to pick the right gradient formula.

    Returns {param_name: reconstructed_grad} for parameters of this module only
    (recurse=False).  Returns {} for unsupported types or parameter-less layers.
    """
    if a is None or g is None:
        return {}

    import torch.nn.functional as F  # local to avoid circular import at module level

    if batch_first:
        B = a.shape[1]
    else:
        a = a.transpose(0, 1)  # (B, ...) -> (..., B)
        g = g.transpose(0, 1)
        B = a.shape[0]        

    # Embedding: two cases depending on what the probe captured as 'a'
    if isinstance(module, torch.nn.Embedding):
        if aggregation==True:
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
        else:
            if a.is_floating_point():
                # (B,T,V) @ (B,T,D)
                return {
                    "weight": torch.bmm(
                        a.transpose(1,2),
                        g
                    )
                }
            else:
                B = a.shape[0]
                D = g.shape[-1]

                grad_w = torch.zeros(
                    B,
                    module.num_embeddings,
                    D,
                    device=g.device,
                    dtype=g.dtype,
                )

                for b in range(B):
                    grad_w[b].index_add_(
                        0,
                        a[b].reshape(-1).long(),
                        g[b].reshape(-1,D),
                    )

                return {"weight": grad_w}  


    if not a.is_floating_point():
        return {}

    a = a.float().detach()
    g = g.float().detach()
    B = a.shape[0]

    if isinstance(module, torch.nn.Linear):
        if aggregation==True:
            a_flat = a.reshape(-1, a.shape[-1])           # (B*T, in_dim)
            g_flat = g.reshape(-1, g.shape[-1])           # (B*T, out_dim)
            result = {"weight": g_flat.T @ a_flat}
            if module.bias is not None:
                result["bias"] = g_flat.sum(0)
        else:
            # Weight gradient: g^T @ a → (B, out_features, in_features)
            if a.dim() < 3:
                result= {"weight": torch.einsum("bo,bi->boi", g, a)}
            else:
                result= {"weight": torch.einsum("bto,bti->boi", g, a)}

            # Bias gradient: sum g over sequence dim → (B, out_features)
            if module.bias is not None:
                if g.dim() < 3:
                    result["bias"] = g  # already (B, out_features)
                else:
                    result["bias"] = g.sum(dim=1)  # sum over seq → (B, out_features)            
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

def collect_factorized_grads(model, src, tgt_raw, batch_first=False, aggregation=False):
    """GradientProbe context manager; reconstructs W.grad from (a, g)."""
    model.zero_grad()
    probe = GradientProbe(model)
    with probe:
        output = model(src, tgt_raw[:-1])  # Exclude the last token in the target sequence
        loss = criterion_mean(output.flatten(0,1), tgt_raw[1:, :].flatten(0,1))  # Shift target sequence by one
        loss.backward()

    result = {}
    named = dict(model.named_modules())
    for name, (a, g) in probe.get_factorized_gradients().items():
        grads = materialize_grad(named[name], a, g, batch_first=batch_first, aggregation=aggregation)
        for key, grad in grads.items():
            result[f"{name}.{key}"] = grad
    return result

# Hyperparameters
batch_size = 16
input_dim = 1000  # Vocabulary size
model_dim = 512   # Embedding dimension
num_heads = 8     # Number of attention heads
num_layers = 6    # Number of transformer layers
output_dim = 1000 # Output vocabulary size
seq_length = 10   # Sequence length

# Initialize model, loss function, and optimizer
model = SimpleTransformer(input_dim, model_dim, num_heads, num_layers, output_dim)
criterion_mean = nn.CrossEntropyLoss()
criterion_raw = nn.CrossEntropyLoss(reduction='none')
model.eval()  # Set model to evaluation mode to disable dropout, etc.

# Dummy data (batch_size = 2, seq_length = 10)
src = torch.randint(0, input_dim, (seq_length, batch_size))  # Source sequence
tgt_raw = torch.randint(0, output_dim, (seq_length, batch_size)) # Target sequence


facto_ps = collect_factorized_grads(model, src, tgt_raw, batch_first=False, aggregation=False)
facto = collect_factorized_grads(model, src, tgt_raw, batch_first=False, aggregation=True)
weights = dict(model.named_parameters())
buffers = dict(model.named_buffers())
grads_fn = torch.func.grad(compute_loss, has_aux=False, argnums=1)
with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
    gs = vmap(grads_fn,
                in_dims=(None, None, None, 1, 1),
                randomness='different')(
                    model,
                    weights,
                    buffers,
                    src,
                    tgt_raw
            )

success_count = 0
fail_count = 0
unsupported_count = 0
for key in gs:
    try:
        if torch.allclose(gs[f"{key}"], facto_ps[key]*batch_size, atol=1e-6, rtol=1e-8):
            print(f"{key}: passed")
            success_count += 1
        else:
            print(f"{key}: Per-sample factorized gradients do not match vmap-computed gradients.")
            fail_count += 1
    except Exception as e:
        print(f"Error comparing gradients for {key}: {e}")
        unsupported_count += 1

print(f"Total successful comparisons: {success_count}")
print(f"Total failed comparisons: {fail_count}")
print(f"Total unsupported comparisons: {unsupported_count}")


print("================Aggregated gradients:")
success_count = 0
fail_count = 0
unsupported_count = 0
for key in gs:
    try:
        if torch.allclose(gs[f"{key}"].sum(0), facto[key]*batch_size, atol=1e-6, rtol=1e-8):
            print(f"{key}: passed")
            success_count += 1
        else:
            # print(f"{key}: Aggregated factorized gradients do not match vmap-computed gradients.")
            fail_count += 1
    except Exception as e:
        # print(f"Error comparing gradients for {key}: {e}")
        unsupported_count += 1

print(f"Total successful comparisons: {success_count}")
print(f"Total failed comparisons: {fail_count}")
print(f"Total unsupported comparisons: {unsupported_count}")


# export to file
# torch.save(gs, 'groundtruth_vmap_grads.pt')