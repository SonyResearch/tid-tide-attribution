"""K-FAC-preconditioned within-batch (B, B) teacher scores for TIDE distillation:

    score(i, j) = sum_l tr(A_l^{-1} grad_W_i^T G_l^{-1} grad_W_j),

with per-sample normalized (a, g) factors, K-FAC factors accumulated over
training samples, and full inverses with relative damping alpha * mean(eig).
Factors are estimated either once before training ("preprocessed") or during
training with periodic inverse rebuilds ("streaming").
"""

import os
import torch

from attribution.tide_utils.attrib_utils import grad_pool_layer, grad_dot_prod


_KFAC_TYPES = (
    torch.nn.Linear,
    torch.nn.Embedding,
    torch.nn.Conv2d,
    torch.nn.ConvTranspose2d,
)
_FIM_TYPES = (
    torch.nn.LayerNorm,
    torch.nn.InstanceNorm2d,
)


def _layer_kind(mod) -> str:
    if isinstance(mod, _KFAC_TYPES):
        return "kfac"
    if isinstance(mod, _FIM_TYPES):
        return "fim"
    return "unknown"


def _normalize(a_pool: torch.Tensor, g_pool: torch.Tensor):
    """Normalize (a, g) per sample by their Frobenius norms."""
    a_norm = a_pool.norm(dim=list(range(1, a_pool.ndim)), keepdim=True).clamp(min=1e-8)
    g_norm = g_pool.norm(dim=list(range(1, g_pool.ndim)), keepdim=True).clamp(min=1e-8)
    return a_pool / a_norm, g_pool / g_norm


def _eig_factor(acc: torch.Tensor, count: int):
    """Eigendecompose the undamped factor mean M = acc / count."""
    M = acc.double().cpu() / max(count, 1)
    M = (M + M.T) * 0.5
    vals, vecs = torch.linalg.eigh(M)
    return vals, vecs.float()


def _inv_from_eig(vals: torch.Tensor, vecs: torch.Tensor, alpha: float) -> torch.Tensor:
    """Full inverse M^{-1} with relative damping alpha * mean(vals)."""
    vals = vals.double().clamp(min=0.0)
    damp = (alpha * vals.mean()).clamp(min=1e-30).item()
    inv  = 1.0 / (vals + damp)
    Q    = vecs.double()
    return ((Q * inv.unsqueeze(0)) @ Q.T).float()


def _whiten_pools_full(a_pool, g_pool, layer_inv):
    """Apply the full-inverse whitening to (a_pool, g_pool)."""
    dev = a_pool.device
    if layer_inv["kind"] == "kfac":
        return a_pool @ layer_inv["A_inv"].to(dev), g_pool @ layer_inv["G_inv"].to(dev)
    return a_pool @ layer_inv["F_inv"].to(dev), g_pool


def pool_and_normalize(factorized_grads, named_mods):
    """{layer: (a, g)} -> {layer: (kind, a_pool, g_pool)} with per-sample
    normalization, for K-FAC/FIM layers with floating-point gradients.
    """
    pooled = {}
    # pool under no_grad: the targets are detached
    with torch.no_grad():
        for lname, (a, g) in factorized_grads.items():
            if a is None or g is None or not a.is_floating_point():
                continue
            mod = named_mods.get(lname)
            kind = _layer_kind(mod)
            if kind == "unknown":
                continue
            a_pool, g_pool = grad_pool_layer(a, g, mod)
            a_pool, g_pool = _normalize(a_pool.detach(), g_pool.detach())
            pooled[lname] = (kind, a_pool, g_pool)
    return pooled


class KFACEstimator:
    """Accumulates K-FAC factors and computes (B, B) teacher score matrices."""

    def __init__(self, mode="preprocessed", alpha=0.1, rebuild_every=50,
                 device="cuda", normalize=False):
        assert mode in ("preprocessed", "streaming")
        self.mode          = mode
        self.alpha         = float(alpha)
        self.rebuild_every = int(rebuild_every)
        self.device        = device
        # normalize=True divides by sqrt(diag_i * diag_j), giving values in [-1, 1]
        self.normalize     = bool(normalize)
        self._accum = {}  # lname -> {"kind", "A"/"G" or "F", "count"}
        self._inv   = {}  # lname -> {"kind", "A_inv"/"G_inv" or "F_inv"}
        self._steps = 0  # streaming: batches seen since the last rebuild

    @property
    def ready(self) -> bool:
        return len(self._inv) > 0

    # accumulation

    def accumulate(self, pooled):
        """Add a batch of normalized pools to the running factors."""
        for lname, (kind, a_pool, g_pool) in pooled.items():
            entry = self._accum.get(lname)
            if entry is None:
                if kind == "kfac":
                    d_in, d_out = a_pool.shape[-1], g_pool.shape[-1]
                    entry = {"kind": "kfac",
                             "A": torch.zeros(d_in, d_in, device=self.device),
                             "G": torch.zeros(d_out, d_out, device=self.device),
                             "count": 0}
                else:  # fim
                    D = a_pool.shape[-1]
                    entry = {"kind": "fim",
                             "F": torch.zeros(D, D, device=self.device),
                             "count": 0}
                self._accum[lname] = entry

            if kind == "kfac":
                B, T, d_in = a_pool.shape
                a_flat = a_pool.reshape(B * T, d_in).float()
                g_flat = g_pool.reshape(B * T, g_pool.shape[-1]).float()
                entry["A"] += a_flat.T @ a_flat
                entry["G"] += g_flat.T @ g_flat
                entry["count"] += B * T
            else:
                B = a_pool.shape[0]
                if a_pool.ndim == 2:
                    entry["F"] += a_pool.float().T @ a_pool.float()
                else:
                    g_vec = torch.bmm(g_pool.float().transpose(1, 2), a_pool.float()).reshape(B, -1)
                    entry["F"] += g_vec.T @ g_vec
                entry["count"] += B

    def build_inverse(self):
        """Eigendecompose the current accumulators and build full inverses."""
        inv = {}
        for lname, e in self._accum.items():
            if e["kind"] == "kfac":
                A_vals, A_vecs = _eig_factor(e["A"], e["count"])
                G_vals, G_vecs = _eig_factor(e["G"], e["count"])
                inv[lname] = {"kind": "kfac",
                              "A_inv": _inv_from_eig(A_vals, A_vecs, self.alpha),
                              "G_inv": _inv_from_eig(G_vals, G_vecs, self.alpha)}
            else:
                F_vals, F_vecs = _eig_factor(e["F"], e["count"])
                inv[lname] = {"kind": "fim",
                              "F_inv": _inv_from_eig(F_vals, F_vecs, self.alpha)}
        self._inv = inv

    def to(self, device):
        """Move the inverses to `device`."""
        for e in self._inv.values():
            for k in list(e):
                if torch.is_tensor(e[k]):
                    e[k] = e[k].to(device, non_blocking=True)
        return self

    # persistence

    def save_inverse(self, path, meta=None):
        """Save the inverse together with alpha and meta."""
        if not self._inv:
            return
        tmp = path + ".tmp"
        torch.save({"inv": self._inv, "alpha": self.alpha, "meta": meta or {}}, tmp)
        os.replace(tmp, path)  # atomic write

    def load_inverse(self, path, meta=None):
        """Load a cached inverse if it matches the current alpha and meta.
        Returns True on success and False otherwise.
        """
        try:
            obj = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            return False
        if abs(float(obj.get("alpha", -1.0)) - self.alpha) > 1e-12:
            return False
        if meta is not None and obj.get("meta", {}) != meta:
            return False
        if not obj.get("inv"):
            return False
        self._inv = obj["inv"]
        return True

    # streaming updates

    def stream_step(self, pooled):
        """Accumulate this batch, and rebuild the inverse after the first batch and
        every `rebuild_every` batches.
        """
        self.accumulate(pooled)
        self._steps += 1
        if not self.ready or (self._steps % self.rebuild_every == 0):
            self.build_inverse()

    # teacher scores

    def grad_similarity(self, pooled):
        """(B, B) teacher scores: whiten one side, dot with the raw side, sum over
        layers. Returns a detached tensor, or None if no inverse is built yet.
        """
        if not self.ready:
            return None
        # optional profiling: profile=True records the timing in last_sim_s
        _prof = getattr(self, "profile", False)
        if _prof:
            import time as _t
            torch.cuda.synchronize(); _t0 = _t.time()
        sim = None
        with torch.no_grad():
            for lname, (kind, a_pool, g_pool) in pooled.items():
                linv = self._inv.get(lname)
                if linv is None:
                    continue
                a_w, g_w = _whiten_pools_full(a_pool, g_pool, linv)
                layer = grad_dot_prod(a_w, g_w, a_pool, g_pool, materialized=True)
                sim = layer if sim is None else sim + layer
            if sim is not None and self.normalize:
                d = sim.diagonal().clamp(min=1e-12).sqrt()
                sim = sim / (d.unsqueeze(0) * d.unsqueeze(1))
        if _prof:
            torch.cuda.synchronize(); self.last_sim_s = _t.time() - _t0
        return sim
