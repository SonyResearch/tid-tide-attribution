"""KFAC-DAS prenorm + relative damping — one-sided whitening (exact speedup).

Numerically identical to kfac_das_prenorm_rel.py, but faster in Pass 2.

Because the prenorm variant applies NO normalisation in the whitened space, the
per-layer score is a pure bilinear form

    score(q, z) = vec(∇W_q)ᵀ (G⊗A)⁻¹ vec(∇W_z) = tr(A⁻¹ ∇W_qᵀ G⁻¹ ∇W_z).

kfac_das_prenorm_rel computes this by applying M^{-1/2} to BOTH sides (Ã=a@A^{-1/2},
G̃=g@G^{-1/2}) so a plain dot product reconstructs the score. With no nonlinearity
between the halves we can instead apply the FULL inverse to the gen side only and
leave the (50 000-sample) train side raw:

    gen:   a_q @ A⁻¹ , g_q @ G⁻¹
    train: a_z , g_z              (raw prenorm'd pools, no matmul)
    score: grad_dot_prod(whitened gen, raw train)

This eliminates every train-side whitening matmul (the dominant-volume side),
keeping only a cheap full-inverse whiten on the 20 gen samples per timestep.
The result equals kfac_das_prenorm_rel up to float rounding — same scores, same
ranking, just less compute. (This trick only works because prenorm skips the
whitened-space cosine; kfac_das_rel normalises there and cannot use it.)

Caching:
  * Pass 1 (factor eigendecomposition) is identical to kfac_das_prenorm_rel, so
    this script REUSES the sibling --post_kfac_das_prenorm_rel/<prefix>_eig.pt if
    present, skipping Pass 1 entirely. Otherwise it computes and saves its own.
  * Scores cached per-ALPHA: kfac_das_prenorm_rel_fast_scores_a{ALPHA}.pt

ALPHA defaults to 0.1, overridable via env var KFAC_DAS_PRENORM_REL_FAST_ALPHA.
"""

import os
import re
import torch
import torch.nn.functional as F
import sys
from functools import partial
from tqdm import tqdm as _tqdm
tqdm = partial(_tqdm, file=sys.stdout)

from attribution.rtattrib.hooks import GradientProbe
from attribution.rtattrib.attrib_utils import grad_pool_layer, grad_dot_prod


FORCE_ALL_CALCS = False
CACHE_PREFIX    = "kfac_das_prenorm_rel_fast_t1"
# Single-timestep ablation: Pass-1 factors differ from any multi-step sibling,
# so this variant always computes its own eig cache (the regex below will not
# match the "_t1" suffix, disabling sibling reuse).
SIBLING_PREFIX  = "kfac_das_prenorm_rel"
ALPHA           = float(os.environ.get("KFAC_DAS_PRENORM_REL_FAST_ALPHA", "0.1"))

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
    """Return "kfac", "fim", or "unknown" for a module."""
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


# ---------------------------------------------------------------------------
# KFAC / FIM accumulator helpers
# ---------------------------------------------------------------------------

def kfac_accumulate_linear(
    a_pool: torch.Tensor,
    g_pool: torch.Tensor,
    A_acc: torch.Tensor,
    G_acc: torch.Tensor,
) -> int:
    """Accumulate KFAC outer-product sums for a 3-D ghost-product layer."""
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
    """Accumulate exact (non-diagonal) FIM outer products for any layer."""
    B = a_pool.shape[0]
    if a_pool.ndim == 2:
        F_acc += a_pool.float().T @ a_pool.float()
    else:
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
    """Eigendecompose the UNDAMPED factor mean M = acc / count."""
    M = acc.double().cpu() / max(count, 1)
    M = (M + M.T) * 0.5                              # enforce symmetry
    vals, vecs = torch.linalg.eigh(M)
    return vals, vecs.float()


def inv_from_eig(
    vals: torch.Tensor,
    vecs: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, float, float]:
    """Build the FULL inverse M^{-1} (not M^{-1/2}) with relative damping.

        damp  = alpha * mean(vals)          (= alpha * trace(M) / D)
        M^{-1} = Q diag(1/(vals + damp)) Q^T

    Returns (inv, damp, frac_above) where frac_above is the fraction of
    eigenvalues above damp (whitening activity; ~0 means scaled identity).
    """
    vals = vals.double().clamp(min=0.0)
    damp = (alpha * vals.mean()).clamp(min=1e-30).item()
    inv  = 1.0 / (vals + damp)                       # NO sqrt: full inverse
    frac_above = (vals > damp).double().mean().item()
    Q = vecs.double()
    return ((Q * inv.unsqueeze(0)) @ Q.T).float(), damp, frac_above


# ---------------------------------------------------------------------------
# Whitening helper (applies the FULL inverse; used on the gen side only)
# ---------------------------------------------------------------------------

def whiten_pools_full(
    a_pool: torch.Tensor,
    g_pool: torch.Tensor,
    layer_inv: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the full-inverse whitening to (a_pool, g_pool).

    KFAC: Ã = a_pool @ A_inv,  G̃ = g_pool @ G_inv
    FIM:  ã = a_pool @ F_inv,  g̃ = g_pool (unchanged)
    """
    dev  = a_pool.device
    if layer_inv["kind"] == "kfac":
        A_inv = layer_inv["A_inv"].to(dev)
        G_inv = layer_inv["G_inv"].to(dev)
        return a_pool @ A_inv, g_pool @ G_inv
    F_inv = layer_inv["F_inv"].to(dev)
    return a_pool @ F_inv, g_pool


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

        # Sibling dir whose Pass-1 eig cache we can reuse (identical Pass 1).
        self.sibling_path = re.sub(
            rf"(--post_{SIBLING_PREFIX})_fast$", r"\1", method_path
        )

        if conf.data.name == "cifar2":
            self.loss_time_samples = 10
        elif conf.data.name == "cifar10":
            self.loss_time_samples = 100
        else:
            self.loss_time_samples = 50
            # 64x64+ images (artbench etc.) have ~4x the DiT tokens of cifar;
            # shrink the batch so KFAC activations fit. Batch size does not
            # affect results (accumulators sum over all samples regardless).
            self.batch_size = 16

    # ------------------------------------------------------------------ #
    # Entry point
    # ------------------------------------------------------------------ #

    def run(self, dl_train, samp_gen_attrib_x, samp_gen_attrib_y, extra, top_k_attrib):
        import time as _time
        _t0 = _time.time()
        self.model.to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(True)
        self.fabric.print(
            f"KFAC-DAS (prenorm-rel-fast, alpha={self.alpha:g}) started on {self.device}"
        )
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

        self.fabric.print(f"  {n_gen} gen samples, {len(timesteps)} timesteps")

        # ── Pass 1: load eig cache (own → sibling → compute) ───────────────
        _t_p1 = _time.time()
        eig_cache = self._load_or_compute_eig(dl_train, timesteps, probe, named_mods)

        # ── Build full inverses with relative damping (cheap per alpha) ────
        kfac_inv = self._build_inv(eig_cache)
        del eig_cache
        _pass1_s = _time.time() - _t_p1
        _t_p2 = _time.time()

        # ── Pass 2: stream TRAK scores (one-sided whitening) ───────────────
        scores_path    = os.path.join(
            self.method_path, f"{CACHE_PREFIX}_scores_a{self.alpha:g}.pt"
        )
        train_idx_path = os.path.join(self.method_path, f"{CACHE_PREFIX}_train_idx.pt")
        if not FORCE_ALL_CALCS and os.path.exists(scores_path):
            self.fabric.print(f"Loading cached scores ({scores_path}) ...")
            scores    = torch.load(scores_path, weights_only=True, map_location=self.device)
            train_idx = torch.load(train_idx_path, weights_only=True, map_location="cpu")
        else:
            self.fabric.print("Pass 2: computing TRAK scores (one-sided whitening)...")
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
        from utils.runtime_utils import update_runtime
        update_runtime(self.method_path, "attribution",
                       total_s=_time.time() - _t0,
                       extra={"teacher": CACHE_PREFIX, "n_timesteps": int(len(timesteps)),
                              "pass1_eig_s": round(_pass1_s, 2),
                              "pass2_scores_s": round(_time.time() - _t_p2, 2)},
                       is_global_zero=self.fabric.is_global_zero)
        return ret_idx, train_idx, scores

    # ------------------------------------------------------------------ #
    # Pass 1: eig cache (own → sibling → compute)
    # ------------------------------------------------------------------ #

    def _load_or_compute_eig(self, dl_train, timesteps, probe, named_mods):
        own_eig = os.path.join(self.method_path, f"{CACHE_PREFIX}_eig.pt")
        sib_eig = os.path.join(self.sibling_path, f"{SIBLING_PREFIX}_eig.pt")

        if not FORCE_ALL_CALCS and os.path.exists(own_eig):
            self.fabric.print(f"Loading own cached eigendecompositions ({own_eig}) ...")
            return torch.load(own_eig, weights_only=False, map_location="cpu")
        if not FORCE_ALL_CALCS and os.path.exists(sib_eig):
            self.fabric.print(f"Reusing sibling eigendecompositions ({sib_eig}) ...")
            return torch.load(sib_eig, weights_only=False, map_location="cpu")

        self.fabric.print("Pass 1: accumulating KFAC/FIM factors (prenorm)...")
        eig_cache = self._accumulate_and_eig(dl_train, timesteps, probe, named_mods)
        torch.save(eig_cache, own_eig)
        self.fabric.print(f"  Saved eigendecompositions → {own_eig}")
        return eig_cache

    def _accumulate_and_eig(self, dl_train, timesteps, probe, named_mods):
        """One pass over training × timesteps to build prenorm'd KFAC/FIM
        accumulators, then eigendecompose the UNDAMPED factor means."""
        accum: dict = {}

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
                            continue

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
    # Full inverse with relative damping (+ spectrum diagnostics)
    # ------------------------------------------------------------------ #

    def _build_inv(self, eig_cache):
        """Build {layer: full-inverse tensors} from cached eigendecompositions."""
        kfac_inv = {}
        stats    = {"A": [], "G": [], "F": []}
        for lname, e in eig_cache.items():
            if e["kind"] == "kfac":
                A_inv, dA, fA = inv_from_eig(e["A_vals"], e["A_vecs"], self.alpha)
                G_inv, dG, fG = inv_from_eig(e["G_vals"], e["G_vecs"], self.alpha)
                kfac_inv[lname] = {"kind": "kfac", "A_inv": A_inv, "G_inv": G_inv}
                stats["A"].append((fA, dA, lname))
                stats["G"].append((fG, dG, lname))
            else:
                F_inv, dF, fF = inv_from_eig(e["F_vals"], e["F_vecs"], self.alpha)
                kfac_inv[lname] = {"kind": "fim", "F_inv": F_inv}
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
    # Pass 2: streaming TRAK scores (gen whitened, train raw)
    # ------------------------------------------------------------------ #

    def _stream_scores(self, dl_train, timesteps, probe, named_mods,
                       gen_x, gen_y, n_gen, kfac_inv):
        n_train   = len(dl_train.dataset)
        scores    = torch.zeros(n_gen, n_train, device=self.device)
        train_idx = None

        for index_t in tqdm(range(len(timesteps)), desc="TRAK timesteps"):
            t = timesteps[index_t]

            # Gen pools whitened with the FULL inverse (kept until iter end).
            gen_t = self._whiten_gen_at_t(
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

                # Train side: RAW prenorm'd pools, no whitening matmul.
                train_t = self._forward_backward_at_t(x, y, t, index_t, probe, named_mods)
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
        """DAS objective forward+backward; per-sample prenormalised pools.

        Gradient is of the mean model output (no target). Returns
        {layer_name: (a_pool, g_pool)} — unit-norm per sample (raw, the train
        side uses these directly).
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
            a_pool, g_pool = _prenorm(a_pool.detach(), g_pool.detach())
            result[lname] = (a_pool, g_pool)
        return result

    def _whiten_gen_at_t(self, x, y, t, index_t, probe, named_mods, kfac_inv):
        """Whiten the gen pools with the FULL inverse; no normalisation."""
        raw = self._forward_backward_at_t(x, y, t, index_t, probe, named_mods)
        result = {}
        for lname, (a_pool, g_pool) in raw.items():
            if lname not in kfac_inv:
                continue
            a_w, g_w = whiten_pools_full(a_pool, g_pool, kfac_inv[lname])
            result[lname] = (a_w, g_w)
        return result

    def _include_layer(self, mod) -> bool:
        return True

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _make_timesteps(self):
        # Ablation: a SINGLE timestep at the midpoint of the Karras sigma
        # schedule (representative mid-noise level), instead of the dense
        # multi-step grid used by the parent kfac_das_prenorm_rel_fast.
        sigma_max = self.conf.model.sampler.sigma_max
        sigma_min = self.conf.model.sampler.sigma_min
        rho       = self.conf.model.sampler.rho
        sigma_mid = (
            sigma_max ** (1 / rho)
            + 0.5 * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
        ) ** rho
        return torch.tensor([sigma_mid], device=self.device)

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

        self.fabric.print(f"\n[KFAC-DAS-PRENORM-REL-FAST] KFAC layers ({len(kfac_rows)}):")
        for s in kfac_rows:
            self.fabric.print(s)
        self.fabric.print(f"\n[KFAC-DAS-PRENORM-REL-FAST] Exact-FIM layers ({len(fim_rows)}):")
        for s in fim_rows:
            self.fabric.print(s)
        self.fabric.print(f"\n[KFAC-DAS-PRENORM-REL-FAST] Skipped (no grad) ({len(skipped)}):")
        for s in skipped:
            self.fabric.print(s)
        self.fabric.print("")
