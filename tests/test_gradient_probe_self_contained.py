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


def collect_factorized_grads_persample(model, src, tgt_raw):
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
        if name not in named or not isinstance(named[name], nn.Linear):
            continue
        if a is None or g is None:
            continue

        # Weight gradient: g^T @ a → (B, out_features, in_features)
        if a.dim() < 3:
            result[f"{name}.weight"] = torch.einsum("bo,bi->boi", g, a)
        else:
            result[f"{name}.weight"] = torch.einsum("tbo,tbi->boi", g, a)

        # Bias gradient: sum g over sequence dim → (B, out_features)
        if named[name].bias is not None:
            if g.dim() < 3:
                result[f"{name}.bias"] = g  # already (B, out_features)
            else:
                result[f"{name}.bias"] = g.sum(dim=0)  # sum over seq → (B, out_features)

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


facto_ps = collect_factorized_grads_persample(model, src, tgt_raw)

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

for key in facto_ps:
    try:
        if torch.allclose(gs[f"{key}"], facto_ps[key]*batch_size, atol=1e-6, rtol=1e-8):
            print(f"{key}: passed")
        else:
            print(f"{key}: Per-sample factorized gradients do not match vmap-computed gradients.")
    except Exception as e:
        print(f"Error comparing gradients for {key}: {e}")

# export to file
# torch.save(gs, 'groundtruth_vmap_grads.pt')