"""KFAC-preconditioned gradient-similarity targets for rtattrib_posthoc's
counterfactual regularization.

Produces a within-batch (B, B) pairwise influence matrix computed *exactly* like
the kfac_{das,trak}_prenorm_rel_fast attribution variants:

    score(i, j) = vec(∇W_i)ᵀ (G ⊗ A)⁻¹ vec(∇W_j) = tr(A⁻¹ ∇W_iᵀ G⁻¹ ∇W_j)

with, per layer,
  * per-sample Frobenius prenormalisation of the (a, g) ghost-product pools,
  * KFAC factors A = Σ aᵀa, G = Σ gᵀg accumulated over training samples,
  * a FULL inverse with relative damping  damp = alpha · mean(eig),
  * one-sided whitening (whiten side i, leave side j raw) + grad_dot_prod,
  * summation over layers.

The KFAC factors can be estimated in two styles (see KFACEstimator.mode):
  "preprocessed" — one pass over the training set before MLP training; frozen.
  "streaming"    — accumulated batch-by-batch during MLP training, with the
                   inverse rebuilt every `rebuild_every` batches.

The per-sample loss whose gradient is used (L2/MSE for kfac_trak, sum-of-output
for kfac_das) is selected upstream via run_with_probes(grad_loss=...); this
module is agnostic to it and only consumes the captured factorized gradients.
"""

import os
import torch

from attribution.rtattrib.attrib_utils import grad_pool_layer, grad_dot_prod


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


def _prenorm(a_pool: torch.Tensor, g_pool: torch.Tensor):
    """Normalise (a, g) per sample by their individual Frobenius norms."""
    a_norm = a_pool.norm(dim=list(range(1, a_pool.ndim)), keepdim=True).clamp(min=1e-8)
    g_norm = g_pool.norm(dim=list(range(1, g_pool.ndim)), keepdim=True).clamp(min=1e-8)
    return a_pool / a_norm, g_pool / g_norm


def _eig_factor(acc: torch.Tensor, count: int):
    """Eigendecompose the UNDAMPED factor mean M = acc / count."""
    M = acc.double().cpu() / max(count, 1)
    M = (M + M.T) * 0.5
    vals, vecs = torch.linalg.eigh(M)
    return vals, vecs.float()


def _inv_from_eig(vals: torch.Tensor, vecs: torch.Tensor, alpha: float) -> torch.Tensor:
    """FULL inverse M^{-1} with relative damping  damp = alpha · mean(vals)."""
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


def pool_and_prenorm(factorized_grads, named_mods):
    """{layer: (a, g)} → {layer: (kind, a_pool, g_pool)} with per-sample prenorm.

    Only KFAC/FIM layers with valid floating gradients are kept.
    """
    pooled = {}
    # The captured activations carry an autograd graph (the model params require
    # grad), and the target is detached regardless — so pool under no_grad to
    # avoid building a (large) graph for every layer on every batch.
    with torch.no_grad():
        for lname, (a, g) in factorized_grads.items():
            if a is None or g is None or not a.is_floating_point():
                continue
            mod = named_mods.get(lname)
            kind = _layer_kind(mod)
            if kind == "unknown":
                continue
            a_pool, g_pool = grad_pool_layer(a, g, mod)
            a_pool, g_pool = _prenorm(a_pool.detach(), g_pool.detach())
            pooled[lname] = (kind, a_pool, g_pool)
    return pooled


class KFACEstimator:
    """Accumulates KFAC factors and produces prenorm-rel influence matrices."""

    def __init__(self, mode="preprocessed", alpha=0.1, rebuild_every=50,
                 device="cuda", normalize=False):
        assert mode in ("preprocessed", "streaming")
        self.mode          = mode
        self.alpha         = float(alpha)
        self.rebuild_every = int(rebuild_every)
        self.device        = device
        # normalize=False: raw prenorm-rel influence (exactly as the attribution
        # variants). normalize=True: divide by sqrt(diag_i·diag_j) so the target
        # is a whitened-cosine correlation in [-1, 1], comparable to a cosine
        # embedding similarity (the influence math itself is unchanged).
        self.normalize     = bool(normalize)
        self._accum = {}      # lname -> {"kind", "A"/"G" or "F", "count"}
        self._inv   = {}      # lname -> {"kind", "A_inv"/"G_inv" or "F_inv"}
        self._steps = 0       # streaming: batches seen since last rebuild signal

    @property
    def ready(self) -> bool:
        return len(self._inv) > 0

    # -- accumulation -------------------------------------------------------

    def accumulate(self, pooled):
        """Add a batch of prenorm'd pools into the running KFAC/FIM factors."""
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
        """Move the FROZEN inverses onto `device` once. Without this, a
        cache-loaded run (map_location='cpu') leaves them on CPU and
        _whiten_pools_full re-copies the whole ~2.4GB CPU->GPU every batch."""
        for e in self._inv.values():
            for k in list(e):
                if torch.is_tensor(e[k]):
                    e[k] = e[k].to(device, non_blocking=True)
        return self

    # -- persistence (so resumes skip the preprocessing pass) --------------

    def save_inverse(self, path, meta=None):
        """Persist the built inverse + the params it depends on (alpha, meta)."""
        if not self._inv:
            return
        tmp = path + ".tmp"
        torch.save({"inv": self._inv, "alpha": self.alpha, "meta": meta or {}}, tmp)
        os.replace(tmp, path)   # atomic, so a partial write is never loaded

    def load_inverse(self, path, meta=None):
        """Load a cached inverse iff it matches the current alpha/meta.

        Returns True on a successful, compatible load; False otherwise (caller
        should then compute it). Never raises on a stale/corrupt cache.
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

    # -- streaming update bookkeeping --------------------------------------

    def stream_step(self, pooled):
        """Streaming: accumulate this batch, then rebuild the inverse if due.

        The inverse is (re)built after the first batch and every `rebuild_every`
        batches thereafter, so `grad_similarity` always has an inverse to use.
        """
        self.accumulate(pooled)
        self._steps += 1
        if not self.ready or (self._steps % self.rebuild_every == 0):
            self.build_inverse()

    # -- influence target ---------------------------------------------------

    def grad_similarity(self, pooled):
        """(B, B) prenorm-rel influence: whiten one side, dot with raw side, sum.

        Returns a detached float tensor, or None if no inverse is available yet.
        """
        if not self.ready:
            return None
        # Optional profiling: set estimator.profile=True to record the CUDA-synced
        # whitening/grad_dot_prod time of this call into estimator.last_sim_s.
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
