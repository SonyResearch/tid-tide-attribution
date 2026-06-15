"""DAS attribution via KFAC-preconditioned per-sample gradients — relative damping.

Identical to kfac_trak_rel.py except for the objective the per-sample gradients
are taken of. kfac_trak backprops the MSE denoising loss; this (DAS) backprops
the mean model output:

    kfac_trak:  loss = mse(x_pred, x);  grad = ∇ loss
    kfac_das:   grad = ∇ mean(x_pred)            (no target, function-output grad)

Everything else — KFAC/FIM whitening, relative damping, caching — matches
kfac_trak_rel.py.

1. Relative damping. The absolute lamb (e.g. 100 for cifar10) is replaced by a
   per-factor damping proportional to the factor's own spectrum:

       damp = ALPHA * trace(M) / D        (= ALPHA * mean eigenvalue)

   applied independently to each KFAC A factor, each KFAC G factor, and each
   exact-FIM F matrix. This places the damping at the same relative point of
   every factor's spectrum regardless of the wildly different scales of
   activation vs gradient covariances.

2. Eigendecomposition caching. Pass 1 caches the UNDAMPED eigendecomposition
   (vals, vecs) of every factor instead of the damped inverse square roots.
   The inverse square roots are rebuilt from the cache at every run, so
   scanning ALPHA only costs Pass 2 (and the eig cache is shared across all
   ALPHA values). Score caches are tagged with the ALPHA that produced them.

   Cache files:
       kfac_das_rel_eig.pt              undamped eigendecompositions (Pass 1)
       kfac_das_rel_scores_a{ALPHA}.pt  scores for one ALPHA (Pass 2)
       kfac_das_rel_train_idx.pt        training indices (ALPHA-independent)

ALPHA defaults to 0.1 and can be overridden without editing this file via the
environment variable KFAC_DAS_REL_ALPHA.
"""

import os
import torch
import torch.nn.functional as F
import sys
from functools import partial
from tqdm import tqdm as _tqdm
tqdm = partial(_tqdm, file=sys.stdout)

from attribution.rtattrib.hooks import GradientProbe
from attribution.rtattrib.attrib_utils import grad_pool_layer, grad_norm_sq, grad_dot_prod


FORCE_ALL_CALCS = False
CACHE_PREFIX    = "kfac_das_rel"
ALPHA           = float(os.environ.get("KFAC_DAS_REL_ALPHA", "0.1"))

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
    """Return "kfac", "fim", or "unknown" for a module.

    Classification is by module type, not by tensor shape, so it stays
    correct regardless of whether the layer has a token/spatial dimension.
    """
    if isinstance(mod, _KFAC_TYPES):
        return "kfac"
    if isinstance(mod, _FIM_TYPES):
        return "fim"
    return "unknown"


# ---------------------------------------------------------------------------
# KFAC / FIM accumulator helpers
# ---------------------------------------------------------------------------

def kfac_accumulate_linear(
    a_pool: torch.Tensor,
    g_pool: torch.Tensor,
    A_acc: torch.Tensor,
    G_acc: torch.Tensor,
) -> int:
    """Accumulate KFAC outer-product sums for a 3-D ghost-product layer.

    Handles Linear (+bias), Embedding, Conv2d, ConvTranspose2d — any layer
    for which grad_pool_layer returns (B, T, d_in) and (B, T, d_out).
    The T dimension (tokens or spatial patches) is flattened with B so that
    all B*T positions are treated as independent samples.

    Args:
        a_pool: (B, T, d_in)   input activation tokens
        g_pool: (B, T, d_out)  output gradient tokens
        A_acc:  (d_in,  d_in)  running accumulator (modified in-place)
        G_acc:  (d_out, d_out) running accumulator (modified in-place)

    Returns:
        Number of effective samples added (B*T).
    """
    B, T, d_in  = a_pool.shape
    d_out = g_pool.shape[2]
    a_flat = a_pool.reshape(B * T, d_in).float()
    g_flat = g_pool.reshape(B * T, d_out).float()
    A_acc += a_flat.T @ a_flat
    G_acc += g_flat.T @ g_flat
    return B * T


def fim_accumulate(
    a_pool: torch.Tensor,
    g_pool: torch.Tensor,
    F_acc: torch.Tensor,
) -> int:
    """Accumulate exact (non-diagonal) FIM outer products for any layer.

    The FIM is F = E[g_vec g_vec^T] where g_vec is the vectorised parameter gradient.

    For 2-D inputs (B, D) — LayerNorm / InstanceNorm2d:
        a_pool IS the full parameter gradient ∇γβ (already reduced over tokens).
        g_pool = ones(B, 1) is a placeholder; ignored here.
        g_vec = a_pool  →  F_acc += a_pool^T @ a_pool   (D × D)
        Count = B.

    For 3-D inputs (B, T, d_in / d_out) — Linear, Embedding, Conv2d, …:
        Materialise ∇W_i = G_i^T @ A_i per sample  →  vectorise to (out*in,).
        F_acc += g_vec^T @ g_vec   ((out*in) × (out*in))
        Count = B.

    Args:
        a_pool: (B, T, d_in) or (B, D)   'a' output from grad_pool_layer
        g_pool: (B, T, d_out) or (B, 1)  'g' output from grad_pool_layer
        F_acc:  (D, D) or (out*in, out*in) running accumulator (modified in-place)

    Returns:
        Number of effective samples added (always B, not B*T).
    """
    B = a_pool.shape[0]
    if a_pool.ndim == 2:
        # 2-D: gradient IS a_pool; g_pool = ones, ignored
        F_acc += a_pool.float().T @ a_pool.float()
    else:
        # 3-D: materialise ∇W_i = G_i^T @ A_i  →  (B, out_dim, in_dim)
        g_vec = torch.bmm(
            g_pool.float().transpose(1, 2),  # (B, d_out, T)
            a_pool.float(),                  # (B, T, d_in)
        ).reshape(B, -1)                     # (B, d_out * d_in)
        F_acc += g_vec.T @ g_vec
    return B


# ---------------------------------------------------------------------------
# Eigendecomposition / inversion helpers
# ---------------------------------------------------------------------------

def eig_factor(acc: torch.Tensor, count: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Eigendecompose the UNDAMPED factor mean M = acc / count.

    No damping is applied here — damping is chosen at inversion time so the
    cached eigendecomposition can be reused for any ALPHA.

    Returns:
        vals: (D,)   float64 eigenvalues, ascending
        vecs: (D, D) float32 eigenvectors (columns)
    """
    M = acc.double().cpu() / max(count, 1)
    M = (M + M.T) * 0.5                              # enforce symmetry
    vals, vecs = torch.linalg.eigh(M)
    return vals, vecs.float()


def inv_sqrt_from_eig(
    vals: torch.Tensor,
    vecs: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, float, float]:
    """Build M^{-1/2} with relative damping from a cached eigendecomposition.

        damp     = alpha * mean(vals)          (= alpha * trace(M) / D)
        M^{-1/2} = Q diag(1/sqrt(vals + damp)) Q^T

    Returns:
        inv_sqrt:   (D, D) float32
        damp:       the damping value used
        frac_above: fraction of eigenvalues above damp (whitening activity;
                    ~0 means the factor acts as a scaled identity)
    """
    vals = vals.double().clamp(min=0.0)
    damp = (alpha * vals.mean()).clamp(min=1e-30).item()
    inv  = 1.0 / (vals + damp).sqrt()
    frac_above = (vals > damp).double().mean().item()
    Q = vecs.double()
    return ((Q * inv.unsqueeze(0)) @ Q.T).float(), damp, frac_above


# ---------------------------------------------------------------------------
# Whitening helpers
# ---------------------------------------------------------------------------

def whiten_pools(
    a_pool: torch.Tensor,
    g_pool: torch.Tensor,
    layer_inv: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply whitening transform to (a_pool, g_pool).

    KFAC (3-D layers):
        Ã = a_pool @ A_inv_sqrt    (B, T, d_in) @ (d_in, d_in) → (B, T, d_in)
        G̃ = g_pool @ G_inv_sqrt    (B, T, d_out) @ (d_out, d_out) → (B, T, d_out)

    FIM (2-D, LayerNorm):
        ã = a_pool @ F_inv_sqrt    (B, D) @ (D, D) → (B, D)
        g̃ = g_pool unchanged       (B, 1)

    After whitening, grad_dot_prod(Ã_q, G̃_q, Ã_z, G̃_z) recovers
    the F^{-1}-preconditioned inner product vec(∇W_q)^T F^{-1} vec(∇W_z).
    """
    dev  = a_pool.device
    kind = layer_inv["kind"]
    if kind == "kfac":
        A_inv_sqrt = layer_inv["A_inv_sqrt"].to(dev)
        G_inv_sqrt = layer_inv["G_inv_sqrt"].to(dev)
        return a_pool @ A_inv_sqrt, g_pool @ G_inv_sqrt
    else:  # "fim": F_inv_sqrt is a (D, D) matrix
        F_inv_sqrt = layer_inv["F_inv_sqrt"].to(dev)
        return a_pool @ F_inv_sqrt, g_pool


# ---------------------------------------------------------------------------
# Attributor
# ---------------------------------------------------------------------------

class Attributor:

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cuda",
        batch_size=64,
        num_workers=8,
    ):
        self.conf        = conf
        self.fabric      = fabric
        self.model       = model
        self.method_path = method_path
        self.device      = device
        self.batch_size  = batch_size
        self.num_workers = num_workers
        self.alpha       = ALPHA

        if conf.data.name == "cifar2":
            self.loss_time_samples = 10
        elif conf.data.name == "cifar10":
            self.loss_time_samples = 100
        else:
            self.loss_time_samples = 50

    # ------------------------------------------------------------------ #
    # Entry point
    # ------------------------------------------------------------------ #

    def run(self, dl_train, samp_gen_attrib_x, samp_gen_attrib_y, extra, top_k_attrib):
        self.model.to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(True)
        self.fabric.print(f"KFAC-DAS (rel, alpha={self.alpha:g}) started on {self.device}")
        named_mods = dict(self.model.named_modules())
        self._print_layer_info(samp_gen_attrib_x[:1], samp_gen_attrib_y[:1], named_mods)

        ds_train = dl_train.dataset
        dl_train = torch.utils.data.DataLoader(
            ds_train, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, drop_last=False,
            persistent_workers=False, pin_memory=True,
        )
        dl_train = self.fabric.setup_dataloaders(dl_train)

        gen_x = samp_gen_attrib_x.cpu()
        gen_y = samp_gen_attrib_y.cpu()
        n_gen = gen_x.shape[0]

        timesteps = self._make_timesteps()
        probe     = GradientProbe(self.model)

        self.fabric.print(
            f"  {n_gen} gen samples, {len(timesteps)} timesteps"
        )

        # ── Pass 1: accumulate and eigendecompose (undamped) ───────────────
        eig_path = os.path.join(self.method_path, f"{CACHE_PREFIX}_eig.pt")
        if not FORCE_ALL_CALCS and os.path.exists(eig_path):
            self.fabric.print("Loading cached factor eigendecompositions ...")
            eig_cache = torch.load(eig_path, weights_only=False, map_location="cpu")
        else:
            self.fabric.print("Pass 1: accumulating KFAC/FIM factors ...")
            eig_cache = self._accumulate_and_eig(dl_train, timesteps, probe, named_mods)
            torch.save(eig_cache, eig_path)
            self.fabric.print(f"  Saved eigendecompositions → {eig_path}")

        # ── Invert with relative damping (cheap; redone for every alpha) ───
        kfac_inv = self._build_inv(eig_cache)
        del eig_cache

        # ── Pass 2: stream TRAK scores ──────────────────────────────────────
        scores_path    = os.path.join(
            self.method_path, f"{CACHE_PREFIX}_scores_a{self.alpha:g}.pt"
        )
        train_idx_path = os.path.join(self.method_path, f"{CACHE_PREFIX}_train_idx.pt")
        if not FORCE_ALL_CALCS and os.path.exists(scores_path):
            self.fabric.print(f"Loading cached scores ({scores_path}) ...")
            scores    = torch.load(scores_path, weights_only=True, map_location=self.device)
            train_idx = torch.load(train_idx_path, weights_only=True, map_location="cpu")
        else:
            self.fabric.print("Pass 2: computing TRAK scores ...")
            scores, train_idx = self._stream_scores(
                dl_train, timesteps, probe, named_mods,
                gen_x, gen_y, n_gen, kfac_inv,
            )
            torch.save(scores.cpu(), scores_path)
            torch.save(train_idx,    train_idx_path)
            self.fabric.print(f"  Saved scores → {scores_path}")
        self.fabric.print(f"Scores: {scores.shape}")

        ids     = torch.argsort(scores, dim=-1, descending=True)[:, :top_k_attrib].cpu()
        ret_idx = torch.stack([train_idx[ids[i]] for i in range(n_gen)])
        return ret_idx, train_idx, scores

    # ------------------------------------------------------------------ #
    # Pass 1: accumulate and eigendecompose
    # ------------------------------------------------------------------ #

    def _accumulate_and_eig(self, dl_train, timesteps, probe, named_mods):
        """One pass over training × timesteps to build KFAC/FIM accumulators,
        then eigendecompose the UNDAMPED factor means.

        Layer classification based on the rank of a_pool returned by grad_pool_layer:
          3-D (B, T, dim): KFAC (Linear, Embedding, Conv2d, ConvTranspose2d)
          2-D (B, D):      exact FIM (LayerNorm, InstanceNorm2d)

        Returns:
            {layer_name: {"kind": "kfac", "A_vals", "A_vecs", "G_vals", "G_vecs"}
                       | {"kind": "fim",  "F_vals", "F_vecs"}}
        """
        accum: dict = {}   # layer → {kind, accumulators, count}

        for _, batch in tqdm(enumerate(dl_train), total=len(dl_train), desc="KFAC/FIM pass 1"):
            if len(batch) >= 3:
                _, x, y = batch[:3]
            else:
                x, y = batch[0], batch[1]
            x, y = x.to(self.device), y.to(self.device)

            for index_t, t in enumerate(timesteps):
                raw = self._forward_backward_at_t(x, y, t, index_t, probe, named_mods)
                for lname, (a_pool, g_pool) in raw.items():
                    if lname not in accum:
                        mod  = named_mods.get(lname)
                        kind = _layer_kind(mod)
                        if kind == "kfac":
                            d_in  = a_pool.shape[-1]
                            d_out = g_pool.shape[-1]
                            accum[lname] = {
                                "kind":  "kfac",
                                "A":     torch.zeros(d_in,  d_in,  device=self.device),
                                "G":     torch.zeros(d_out, d_out, device=self.device),
                                "count": 0,
                            }
                        elif kind == "fim":
                            D = a_pool.shape[-1]
                            accum[lname] = {
                                "kind":  "fim",
                                "F":     torch.zeros(D, D, device=self.device),
                                "count": 0,
                            }
                        else:
                            continue  # unsupported module type

                    entry = accum[lname]
                    if entry["kind"] == "kfac":
                        n = kfac_accumulate_linear(a_pool, g_pool, entry["A"], entry["G"])
                    else:
                        n = fim_accumulate(a_pool, g_pool, entry["F"])
                    entry["count"] += n

        eig_cache = {}
        for lname, entry in accum.items():
            if entry["kind"] == "kfac":
                A_vals, A_vecs = eig_factor(entry["A"], entry["count"])
                G_vals, G_vecs = eig_factor(entry["G"], entry["count"])
                eig_cache[lname] = {
                    "kind":   "kfac",
                    "A_vals": A_vals, "A_vecs": A_vecs,
                    "G_vals": G_vals, "G_vecs": G_vecs,
                }
            else:
                F_vals, F_vecs = eig_factor(entry["F"], entry["count"])
                eig_cache[lname] = {
                    "kind":   "fim",
                    "F_vals": F_vals, "F_vecs": F_vecs,
                }

        n_kfac = sum(1 for v in eig_cache.values() if v["kind"] == "kfac")
        n_fim  = sum(1 for v in eig_cache.values() if v["kind"] == "fim")
        self.fabric.print(
            f"  Eigendecomposed {len(eig_cache)} layers ({n_kfac} KFAC, {n_fim} exact FIM)"
        )
        return eig_cache

    # ------------------------------------------------------------------ #
    # Inversion with relative damping (+ spectrum diagnostics)
    # ------------------------------------------------------------------ #

    def _build_inv(self, eig_cache):
        """Build {layer: inv_sqrt tensors} from cached eigendecompositions.

        Prints, per factor type, how much of the spectrum sits above the
        damping — the sanity check that the whitening is actually active
        (frac_above ≈ 0 everywhere means scaled-identity collapse, i.e. the
        damping is too large relative to the factor spectra).
        """
        kfac_inv = {}
        stats    = {"A": [], "G": [], "F": []}
        for lname, e in eig_cache.items():
            if e["kind"] == "kfac":
                A_inv, dA, fA = inv_sqrt_from_eig(e["A_vals"], e["A_vecs"], self.alpha)
                G_inv, dG, fG = inv_sqrt_from_eig(e["G_vals"], e["G_vecs"], self.alpha)
                kfac_inv[lname] = {
                    "kind":       "kfac",
                    "A_inv_sqrt": A_inv,
                    "G_inv_sqrt": G_inv,
                }
                stats["A"].append((fA, dA, lname))
                stats["G"].append((fG, dG, lname))
            else:
                F_inv, dF, fF = inv_sqrt_from_eig(e["F_vals"], e["F_vecs"], self.alpha)
                kfac_inv[lname] = {
                    "kind":       "fim",
                    "F_inv_sqrt": F_inv,
                }
                stats["F"].append((fF, dF, lname))

        self.fabric.print(f"  Relative damping: alpha = {self.alpha:g}")
        for key, lst in stats.items():
            if not lst:
                continue
            fracs = torch.tensor([f for f, _, _ in lst])
            f_min, _, n_min = min(lst)
            self.fabric.print(
                f"    {key} factors: n={len(lst)}, eigs-above-damp "
                f"median={fracs.median():.3f} min={f_min:.3f} ({n_min})"
            )
            if fracs.median() < 0.01:
                self.fabric.print(
                    f"    WARNING: {key} factors are ~scaled identity; "
                    f"whitening inactive at alpha={self.alpha:g}"
                )
        return kfac_inv

    # ------------------------------------------------------------------ #
    # Pass 2: streaming TRAK scores
    # ------------------------------------------------------------------ #

    def _stream_scores(self, dl_train, timesteps, probe, named_mods,
                       gen_x, gen_y, n_gen, kfac_inv):
        """Outer loop over timesteps, inner over training batches.

        score(q, z) = (1/T) Σ_t Σ_l grad_dot_prod(Ã_q^t, G̃_q^t, Ã_z^t, G̃_z^t)

        Mirrors TracIn _stream_scores: one timestep's gen embeddings at a time,
        freed after each iteration to keep GPU memory flat.
        """
        n_train   = len(dl_train.dataset)
        scores    = torch.zeros(n_gen, n_train, device=self.device)
        train_idx = None

        for index_t in tqdm(range(len(timesteps)), desc="TRAK timesteps"):
            t = timesteps[index_t]

            # Whitened gen pools for this timestep (kept until end of iteration)
            gen_t = self._whitened_pools_at_t(
                gen_x.to(self.device), gen_y.to(self.device),
                t, index_t, probe, named_mods, kfac_inv,
            )

            col     = 0
            all_idx = []
            for _, batch in tqdm(enumerate(dl_train), total=len(dl_train),
                                  desc=f"  t={index_t}", leave=False):
                if len(batch) >= 3:
                    idx, x, y = batch[:3]
                else:
                    x, y = batch[0], batch[1]
                    idx  = None
                x, y = x.to(self.device), y.to(self.device)
                bsz  = x.shape[0]

                if index_t == 0 and idx is not None:
                    all_idx.append(idx.cpu())

                train_t = self._whitened_pools_at_t(
                    x, y, t, index_t, probe, named_mods, kfac_inv,
                )
                for lname, (a_q, g_q) in gen_t.items():
                    if lname not in train_t:
                        continue
                    a_z, g_z = train_t[lname]
                    scores[:, col:col + bsz] += grad_dot_prod(a_q, g_q, a_z, g_z)
                col += bsz

            if train_idx is None and all_idx:
                train_idx = torch.cat(all_idx)

            del gen_t
            torch.cuda.empty_cache()

        scores /= self.loss_time_samples
        if train_idx is None:
            train_idx = torch.arange(n_train)
        return scores, train_idx

    # ------------------------------------------------------------------ #
    # Forward + backward at one timestep
    # ------------------------------------------------------------------ #

    def _forward_backward_at_t(self, x, y, t, index_t, probe, named_mods):
        """DAS objective forward+backward; return raw grad_pool_layer outputs.

        Gradient is of the mean model output (no target), unlike kfac_trak which
        backprops the MSE denoising loss. Noise is globally aligned: a single
        epsilon broadcast to all samples, seeded by index_t (same convention as
        tracin.py).

        Returns:
            {layer_name: (a_pool, g_pool)} for all included layers.
        """
        bsz     = x.shape[0]
        sigma   = t.expand(bsz)
        gen     = torch.Generator(device=self.device)
        gen.manual_seed(index_t)

        x        = x.float()
        sigma_4d = sigma.float().view(-1, 1, 1, 1)
        epsilon  = torch.randn(1, *x.shape[1:], device=x.device,
                               dtype=torch.float32, generator=gen)
        noisy_x  = (x + sigma_4d * epsilon).detach()

        probe.clear()
        probe.enable()
        with torch.enable_grad():
            x_pred = self.model(noisy_x, sigma.float(), y)
            x_pred.mean(dim=list(range(1, x_pred.ndim))).sum().backward()
        probe.disable()
        self.model.zero_grad()

        result = {}
        for lname, (a, g) in probe.get_factorized_gradients().items():
            if a is None or g is None or not a.is_floating_point():
                continue
            mod = named_mods.get(lname)
            if not self._include_layer(mod):
                continue
            a_pool, g_pool = grad_pool_layer(a, g, mod)
            result[lname] = (a_pool.detach(), g_pool.detach())
        return result

    def _whitened_pools_at_t(self, x, y, t, index_t, probe, named_mods, kfac_inv):
        """Forward+backward → grad_pool_layer → whiten → gradient-norm normalise.

        The whitened gradient norm is computed across all layers jointly (same as
        TracIn), then a_pool is divided by this norm so that the final score is a
        cosine-like similarity in the whitened gradient space.

        Returns:
            {layer_name: (Ã_pool, G̃_pool)} — whitened, norm-normalised pools.
        """
        bsz = x.shape[0]
        raw = self._forward_backward_at_t(x, y, t, index_t, probe, named_mods)

        whitened = {}
        for lname, (a_pool, g_pool) in raw.items():
            if lname not in kfac_inv:
                continue
            a_w, g_w = whiten_pools(a_pool, g_pool, kfac_inv[lname])
            whitened[lname] = (a_w, g_w)

        # Per-sample whitened gradient norm, accumulated across all layers
        norm_sq = torch.zeros(bsz, device=self.device)
        for a_w, g_w in whitened.values():
            norm_sq += grad_norm_sq(a_w, g_w)
        norm = norm_sq.sqrt().clamp(min=1e-8)

        result = {}
        for lname, (a_w, g_w) in whitened.items():
            n = norm.view(bsz, *([1] * (a_w.ndim - 1)))
            result[lname] = (a_w / n, g_w)
        return result

    def _include_layer(self, mod) -> bool:
        return True

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _make_timesteps(self):
        sigma_max = self.conf.model.sampler.sigma_max
        sigma_min = self.conf.model.sampler.sigma_min
        rho       = self.conf.model.sampler.rho
        idx = torch.arange(self.loss_time_samples, device=self.device)
        return (
            sigma_max ** (1 / rho)
            + idx / (self.loss_time_samples - 1)
            * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
        ) ** rho

    def _print_layer_info(self, x_sample, y_sample, named_mods):
        x     = x_sample.to(self.device)
        y     = y_sample.to(self.device)
        sigma = torch.ones(x.shape[0], device=self.device)

        probe = GradientProbe(self.model)
        probe.clear()
        probe.enable()
        with torch.enable_grad():
            x_pred = self.model(x, sigma, y)
            x_pred.mean(dim=list(range(1, x_pred.ndim))).sum().backward()
        probe.disable()
        self.model.zero_grad()

        kfac_rows, fim_rows, skipped = [], [], []
        for name, (a, g) in probe.get_factorized_gradients().items():
            if a is None or g is None or not a.is_floating_point():
                reason = "integer" if (a is not None and not a.is_floating_point()) else "no a/g"
                skipped.append(f"  {name}  [{reason}]")
                continue
            mod  = named_mods.get(name)
            kind = _layer_kind(mod)
            a_pool, g_pool = grad_pool_layer(a, g, mod)
            if kind == "kfac":
                kfac_rows.append(
                    f"  {name}  a:{tuple(a_pool.shape[1:])}  g:{tuple(g_pool.shape[1:])}"
                )
            elif kind == "fim":
                D = a_pool.shape[-1]
                fim_rows.append(
                    f"  {name}  grad:{tuple(a_pool.shape[1:])}  [exact FIM {D}×{D}]"
                )
            else:
                skipped.append(f"  {name}  [unsupported type: {type(mod).__name__}]")

        self.fabric.print(f"\n[KFAC-DAS-REL] KFAC layers ({len(kfac_rows)}):")
        for s in kfac_rows:
            self.fabric.print(s)
        self.fabric.print(f"\n[KFAC-DAS-REL] Exact-FIM layers ({len(fim_rows)}):")
        for s in fim_rows:
            self.fabric.print(s)
        self.fabric.print(f"\n[KFAC-DAS-REL] Skipped (no grad) ({len(skipped)}):")
        for s in skipped:
            self.fabric.print(s)
        self.fabric.print("")
