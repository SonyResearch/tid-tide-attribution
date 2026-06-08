"""TracIn attribution via factorized per-sample gradients (GradientProbe).

For each sample z at each diffusion timestep t, we collect the factorized
gradient representation using GradientProbe:

    (ā_l, ḡ_l) for each captured layer l,

where ā_l is the mean-pooled input activation and ḡ_l is the mean-pooled
output gradient of layer l under the denoising loss.

For a linear layer, the full per-sample gradient is ḡ_l ⊗ ā_l (outer product),
so the dot product between two samples' gradients factors exactly as:

    <∇W_q, ∇W_z> ≈ (ḡ_q · ḡ_z) * (ā_q · ā_z)

The TracIn influence score between query q and training sample z is:

    TracIn(q, z) = (1/T) * sum_t sum_l (ā_q_l^t · ā_z_l^t) * (ḡ_q_l^t · ḡ_z_l^t)

Crucially, the dot products are computed at each timestep t BEFORE averaging,
so mean_t[(a_t · a_z_t) * (g_t · g_z_t)] rather than mean(a)·mean(a_z) * mean(g)·mean(g_z).

Configs mirror DAS: same loss_time_samples and noise schedule per dataset.
Noise is globally aligned: a single (1, C, H, W) epsilon is broadcast to all
samples within each split at each timestep, so gradient differences between
samples reflect content rather than noise realisation.
"""

import os
import torch
import torch.nn.functional as F
import sys
from functools import partial
from tqdm import tqdm as _tqdm
tqdm = partial(_tqdm, file=sys.stdout)

from attribution.attrib_utils import GenDataset
from attribution.rtattrib.hooks import GradientProbe
from attribution.rtattrib.attrib_utils import grad_pool_layer, grad_norm_sq, grad_dot_prod


FORCE_ALL_CALCS = False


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
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.similarity_metric = "cosine"

        if conf.data.name == "cifar2":
            self.loss_time_samples = 10
        elif conf.data.name == "cifar10":
            self.loss_time_samples = 100
        elif conf.data.name in ("celeba", "coco", "wikiart"):
            self.loss_time_samples = 50
        else:
            self.loss_time_samples = 50

    # ------------------------------------------------------------------ #
    # Public entry point
    # ------------------------------------------------------------------ #

    def run(self, dl_train, samp_gen_attrib_x, samp_gen_attrib_y, extra, top_k_attrib):
        self.model.to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(True)
        self.fabric.print(f"TracIn started on {self.device}")
        named_mods = dict(self.model.named_modules())
        self._print_layer_info(samp_gen_attrib_x[:1], samp_gen_attrib_y[:1], named_mods)

        ds_train = dl_train.dataset
        dl_train = torch.utils.data.DataLoader(
            ds_train,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False,
            persistent_workers=False,
            pin_memory=True,
        )
        dl_train = self.fabric.setup_dataloaders(dl_train)

        # Cache gen samples in CPU memory — small set, avoids reloading T times
        gen_x = samp_gen_attrib_x.cpu()
        gen_y = samp_gen_attrib_y.cpu()
        n_gen = gen_x.shape[0]

        timesteps = self._make_timesteps()
        probe = GradientProbe(self.model)

        self.fabric.print(
            f"  {n_gen} gen samples, {len(timesteps)} timesteps, "
            f"outer loop over timesteps (memory-efficient)"
        )

        scores_path    = os.path.join(self.method_path, "tracin_scores.pt")
        train_idx_path = os.path.join(self.method_path, "tracin_train_idx.pt")
        if not FORCE_ALL_CALCS and os.path.exists(scores_path):
            self.fabric.print("Loading cached scores...")
            scores    = torch.load(scores_path,    weights_only=True, map_location=self.device)
            train_idx = torch.load(train_idx_path, weights_only=True, map_location="cpu")
        else:
            self.fabric.print("Computing scores (outer: timesteps, inner: training batches)...")
            scores, train_idx = self._stream_scores(
                dl_train, timesteps, probe, named_mods, gen_x, gen_y, n_gen
            )
            torch.save(scores.cpu(),  scores_path)
            torch.save(train_idx,     train_idx_path)
            self.fabric.print(f"Saved scores → {scores_path}")
        self.fabric.print(f"Scores: {scores.shape}")

        ids = torch.argsort(scores, dim=-1, descending=True)[:, :top_k_attrib].cpu()
        ret_idx = torch.stack([train_idx[ids[i]] for i in range(len(samp_gen_attrib_x))])
        return ret_idx, train_idx, scores

    # ------------------------------------------------------------------ #
    # Streaming scorer — outer: timesteps, inner: training batches
    # ------------------------------------------------------------------ #

    def _stream_scores(self, dl_train, timesteps, probe, named_mods, gen_x, gen_y, n_gen):
        """Accumulate per-timestep scores; only ONE timestep's gen embeddings on GPU.

        score(q, z) = (1/T) * Σ_t Σ_l (ā_q_l^t · ā_z_l^t) * (ḡ_q_l^t · ḡ_z_l^t)

        Outer loop over timesteps keeps GPU memory flat regardless of T.
        """
        n_train   = len(dl_train.dataset)
        scores    = torch.zeros(n_gen, n_train, device=self.device)
        train_idx = None

        for index_t in tqdm(range(len(timesteps)), desc="TracIn timesteps"):
            t = timesteps[index_t]

            # Gen embeddings for this timestep only — freed at end of iteration
            gen_t = self._pools_at_t(
                gen_x.to(self.device), gen_y.to(self.device),
                t, index_t, probe, named_mods,
            )

            col = 0
            all_idx = []
            for _, batch in tqdm(enumerate(dl_train), total=len(dl_train), desc=f"  t={index_t}", leave=False):
                if len(batch) >= 3:
                    idx, x, y = batch[:3]
                else:
                    x, y = batch[0], batch[1]
                    idx  = None

                x   = x.to(self.device)
                y   = y.to(self.device)
                bsz = x.shape[0]

                if index_t == 0 and idx is not None:
                    all_idx.append(idx.cpu())

                train_t = self._pools_at_t(x, y, t, index_t, probe, named_mods)
                for layer_name, (A_tr, G_tr, _) in train_t.items():
                    if layer_name not in gen_t:
                        continue
                    A_gen, G_gen, _ = gen_t[layer_name]
                    scores[:, col:col + bsz] += grad_dot_prod(A_gen, G_gen, A_tr, G_tr)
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
    # Single-timestep forward + pool (no accumulation)
    # ------------------------------------------------------------------ #

    def _pools_at_t(self, x, y, t, index_t, probe, named_mods):
        """One forward+backward at timestep t.

        Returns {layer_name: (a_pool_normalized, g_pool, layer_type)} GPU tensors.
        a_pool is divided by the full per-sample gradient norm across all layers.
        """
        bsz = x.shape[0]
        sigma = torch.tensor([t] * bsz, device=self.device).long()
        generator = torch.Generator(device=self.device)
        generator.manual_seed(index_t)

        x = x.float()
        sigma_4d = sigma.float().view(-1, 1, 1, 1)
        epsilon  = torch.randn(1, *x.shape[1:], device=x.device,
                               dtype=torch.float32, generator=generator)
        noisy_x  = (x + sigma_4d * epsilon).detach()

        probe.clear()
        probe.enable()
        with torch.enable_grad():
            x_pred = self.model(noisy_x, sigma.float(), y)
            loss   = F.mse_loss(x_pred.float(), x.float(), reduction="none")
            loss.mean(dim=list(range(1, loss.ndim))).sum().backward()
        probe.disable()
        self.model.zero_grad()

        layer_pools = {}
        for layer_name, (a, g) in probe.get_factorized_gradients().items():
            if a is None or g is None or not a.is_floating_point():
                continue
            mod = named_mods.get(layer_name)
            if not self._include_layer(mod):
                continue
            a_pool, g_pool = grad_pool_layer(a, g, mod)
            layer_pools[layer_name] = (a_pool.detach(), g_pool.detach(), type(mod).__name__)

        norm_sq = torch.zeros(bsz, device=self.device)
        for a_pool, g_pool, _ in layer_pools.values():
            norm_sq += grad_norm_sq(a_pool, g_pool)
        norm = norm_sq.sqrt().clamp(min=1e-8)

        result = {}
        for layer_name, (a_pool, g_pool, layer_type) in layer_pools.items():
            n = norm.view(bsz, *([1] * (a_pool.ndim - 1)))
            result[layer_name] = (a_pool / n, g_pool, layer_type)
        return result

    def _include_layer(self, mod) -> bool:
        return True

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _print_layer_info(self, x_sample, y_sample, named_mods):
        x = x_sample.to(self.device)
        y = y_sample.to(self.device)
        sigma = torch.ones(x.shape[0], device=self.device)

        probe = GradientProbe(self.model)
        probe.clear()
        probe.enable()
        with torch.enable_grad():
            x_pred = self.model(x, sigma, y)
            loss = F.mse_loss(x_pred.float(), x.float())
            loss.backward()
        probe.disable()
        self.model.zero_grad()

        tracked, skipped = [], []
        for name, (a, g) in probe.get_factorized_gradients().items():
            if a is None or g is None or not a.is_floating_point():
                skipped.append(
                    f"  {name}  [{'integer input' if (a is not None and not a.is_floating_point()) else 'no activation/grad'}]"
                )
            else:
                mod            = named_mods.get(name)
                a_pool, g_pool = grad_pool_layer(a, g, mod)
                tracked.append(f"  {name}  a:{tuple(a_pool.shape[1:])}  g:{tuple(g_pool.shape[1:])}")

        self.fabric.print(f"\n[TracIn] Tracked layers ({len(tracked)}):")
        for s in tracked:
            self.fabric.print(s)
        self.fabric.print(f"\n[TracIn] Skipped layers ({len(skipped)}):")
        for s in skipped:
            self.fabric.print(s)
        self.fabric.print("")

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
