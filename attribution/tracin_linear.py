"""TracIn attribution via factorized per-sample gradients (GradientProbe).

For each sample z at each diffusion timestep t, we collect the factorized
gradient representation using GradientProbe:

    (a_bar_l, g_bar_l) for each captured layer l,

where a_bar_l is the mean-pooled input activation and g_bar_l is the mean-pooled
output gradient of layer l under the denoising loss.

For a linear layer, the full per-sample gradient is g_bar_l (x) a_bar_l (outer product),
so the dot product between two samples' gradients factors exactly as:

    <gradW_q, gradW_z> ~= (g_bar_q . g_bar_z) * (a_bar_q . a_bar_z)

The TracIn influence score between query q and training sample z is therefore:

    TracIn(q, z) = (1/T) * sum_t sum_l sim(a_bar_q_l, a_bar_z_l) * sim(g_bar_q_l, g_bar_z_l)

Configs mirror DAS: same loss_time_samples and noise schedule per dataset.
Noise is globally aligned: a single (1, C, H, W) epsilon is broadcast to all
samples within each split at each timestep, so gradient differences between
samples reflect content rather than noise realisation.
Train embeddings are cached to disk so the attribution phase can be resumed.
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
import sys
from functools import partial
from tqdm import tqdm as _tqdm
tqdm = partial(_tqdm, file=sys.stdout)

from attribution.attrib_utils import GenDataset
from attribution.rtattrib.hooks import GradientProbe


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
        # similarity_metric="cosine",
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.similarity_metric = "cosine"

        # Per-dataset settings, mirroring DAS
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

        ds_gen = GenDataset(samp_gen_attrib_x, samp_gen_attrib_y)
        dl_gen = torch.utils.data.DataLoader(
            ds_gen, batch_size=self.batch_size, shuffle=False
        )

        timesteps = self._make_timesteps()
        probe = GradientProbe(self.model)

        # Train embeddings: cache to disk
        train_path = os.path.join(self.method_path, "tracin_train_embeds.pt")
        train_idx_path = os.path.join(self.method_path, "tracin_train_idx.pt")
        if not FORCE_ALL_CALCS and os.path.exists(train_path):
            self.fabric.print("Loading cached train embeddings...")
            train_embeds = torch.load(train_path, weights_only=False, map_location="cpu")
            train_idx = torch.load(train_idx_path, weights_only=True, map_location="cpu")
        else:
            self.fabric.print("Computing train embeddings...")
            train_embeds, train_idx = self._collect_embeddings(
                dl_train, timesteps, probe, named_mods, return_idx=True,
            )
            torch.save(train_embeds, train_path)
            torch.save(train_idx, train_idx_path)
            self.fabric.print(f"Saved train embeddings -> {train_path}")

        # Gen embeddings (small set, always recompute)
        self.fabric.print("Computing gen embeddings...")
        gen_embeds, _ = self._collect_embeddings(
            dl_gen, timesteps, probe, named_mods, return_idx=False,
        )

        # Scores
        self.fabric.print("Computing TracIn scores...")
        scores = self._score(gen_embeds, train_embeds)   # (n_gen, n_train)
        self.fabric.print(f"Scores: {scores.shape}")

        ids = torch.argsort(scores, dim=-1, descending=True)[:, :top_k_attrib]
        ret_idx = torch.stack([train_idx[ids[i]] for i in range(len(samp_gen_attrib_x))])
        return ret_idx, train_idx, scores

    # ------------------------------------------------------------------ #
    # Embedding collection
    # ------------------------------------------------------------------ #

    def _collect_embeddings(self, dataloader, timesteps, probe, named_mods, return_idx=False):
        """Collect factorized gradient embeddings aggregated over timesteps.

        At each timestep t, the full gradient norm is computed across all layers:
            norm_t = sqrt( sum_l ||a_l||^2 * ||g_l||^2 )
        Each layer's activation is divided by norm_t (full-gradient normalisation).
        The results are averaged over T timesteps.

        Returns:
            embeds  dict {layer_name: (A, G)} with (N, dim) CPU tensors
            idx     (N,) LongTensor or None
        """
        A_acc: dict = {}   # layer_name -> list[(B, in_dim)]
        G_acc: dict = {}   # layer_name -> list[(B, out_dim)]
        all_idx = []

        for _, batch in tqdm(
            enumerate(dataloader), total=len(dataloader), desc="TracIn embeddings"
        ):
            if len(batch) >= 3:
                idx, x, y = batch[:3]
            else:
                x, y = batch[0], batch[1]
                idx = None

            x = x.to(self.device)
            y = y.to(self.device)
            bsz = x.shape[0]

            if return_idx and idx is not None:
                all_idx.append(idx.cpu())

            # Accumulate over timesteps
            A_step: dict = {}
            G_step: dict = {}

            for index_t, t in enumerate(timesteps):
                # Fixed noise seed per timestep
                sigma = torch.tensor([t] * bsz, device=self.device).long()
                generator = torch.Generator(device=self.device)
                generator.manual_seed(index_t)

                sigma_4d = sigma.float().view(-1, 1, 1, 1)
                # noise = sigma_4d * torch.randn(
                #     x.shape, device=x.device, dtype=x.dtype, generator=generator
                # )

                # Aligned noise: same epsilon broadcast to every sample in the split
                epsilon = torch.randn(
                    1, *x.shape[1:], device=x.device, dtype=x.dtype, generator=generator
                )
                noise = sigma_4d * epsilon  # broadcasts over batch dim
                noisy_x = (x + noise).detach()

                # Forward + backward with probe
                probe.clear()
                probe.enable()
                with torch.enable_grad():
                    x_pred = self.model(noisy_x, sigma.float(), y)
                    loss = F.mse_loss(x_pred.float(), x.float(), reduction="none")
                    loss = loss.mean(dim=list(range(1, loss.ndim)))  # (B,)
                    loss.sum().backward()
                probe.disable()
                self.model.zero_grad()

                # Collect all layers first so we can compute the full gradient norm
                layer_pools = {}
                for layer_name, (a, g) in probe.get_factorized_gradients().items():
                    if a is None or g is None or not a.is_floating_point():
                        continue
                    mod    = named_mods.get(layer_name)
                    a_pool = _pool_and_augment(a, mod).detach()  # (B, in_dim[+1])
                    g_pool = _mean_pool(g).float().detach()       # (B, out_dim)
                    layer_pools[layer_name] = (a_pool, g_pool)

                # Full gradient norm per sample: ||G||^2 = sum_l ||a_l||^2 * ||g_l||^2
                norm_sq = torch.zeros(bsz, device=self.device)
                for a_pool, g_pool in layer_pools.values():
                    norm_sq += (a_pool ** 2).sum(-1) * (g_pool ** 2).sum(-1)
                norm = norm_sq.sqrt().clamp(min=1e-8).unsqueeze(-1)  # (B, 1)

                # Normalize by full gradient norm (put entirely on a), then accumulate
                for layer_name, (a_pool, g_pool) in layer_pools.items():
                    a_pool = a_pool / norm
                    if layer_name not in A_step:
                        A_step[layer_name] = a_pool
                        G_step[layer_name] = g_pool
                    else:
                        A_step[layer_name] = A_step[layer_name] + a_pool
                        G_step[layer_name] = G_step[layer_name] + g_pool

            # Average over timesteps; move to CPU
            for layer_name in A_step:
                a_avg = (A_step[layer_name] / self.loss_time_samples).cpu()
                g_avg = (G_step[layer_name] / self.loss_time_samples).cpu()
                A_acc.setdefault(layer_name, []).append(a_avg)
                G_acc.setdefault(layer_name, []).append(g_avg)

        embeds = {
            name: (torch.cat(A_acc[name], dim=0), torch.cat(G_acc[name], dim=0))
            for name in A_acc
        }
        idx_out = torch.cat(all_idx, dim=0) if (return_idx and all_idx) else None
        return embeds, idx_out

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #

    def _score(self, gen_embeds, train_embeds, chunk_size=1024):
        """Compute (n_gen, n_train) TracIn score matrix.

        score(q, z) = sum_l (a_bar_q_l . a_bar_z_l) * (g_bar_q_l . g_bar_z_l)

        where a_bar and g_bar are the time-averaged, full-gradient-norm-normalised
        representations (no per-layer normalisation).
        Processes training samples in chunks to avoid GPU OOM.
        """
        common_layers = sorted(set(gen_embeds.keys()) & set(train_embeds.keys()))
        self.fabric.print(f"  Scoring over {len(common_layers)} layers")

        n_gen   = next(iter(gen_embeds.values()))[0].shape[0]
        n_train = next(iter(train_embeds.values()))[0].shape[0]
        scores = torch.zeros(n_gen, n_train)

        for layer_name in common_layers:
            A_gen, G_gen = gen_embeds[layer_name]
            A_train, G_train = train_embeds[layer_name]

            A_gen = A_gen.to(self.device)
            G_gen = G_gen.to(self.device)

            for start in range(0, n_train, chunk_size):
                end = min(start + chunk_size, n_train)
                A_chunk = A_train[start:end].to(self.device)
                G_chunk = G_train[start:end].to(self.device)

                layer_scores = (A_gen @ A_chunk.t()) * (G_gen @ G_chunk.t())
                scores[:, start:end] = scores[:, start:end] + layer_scores.cpu()

        return scores

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    def _print_layer_info(self, x_sample, y_sample, named_mods):
        """Run one dummy forward+backward to report tracked vs skipped layers."""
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
                skipped.append(f"  {name}  [{'integer input' if (a is not None and not a.is_floating_point()) else 'no activation/grad'}]")
            else:
                mod    = named_mods.get(name)
                a_pool = _pool_and_augment(a, mod)
                g_pool = _mean_pool(g)
                bias_tag = "+bias" if (isinstance(mod, torch.nn.Linear) and getattr(mod, "bias", None) is not None) else ""
                tracked.append(f"  {name}  a:{tuple(a_pool.shape[1:])}{bias_tag}  g:{tuple(g_pool.shape[1:])}")

        self.fabric.print(f"\n[TracIn] Tracked layers ({len(tracked)}):")
        for s in tracked:
            self.fabric.print(s)
        self.fabric.print(f"\n[TracIn] Skipped layers ({len(skipped)}):")
        for s in skipped:
            self.fabric.print(s)
        self.fabric.print("")

    def _make_timesteps(self):
        """EDM sigma schedule -- identical to DAS."""
        sigma_max = self.conf.model.sampler.sigma_max
        sigma_min = self.conf.model.sampler.sigma_min
        rho       = self.conf.model.sampler.rho
        idx = torch.arange(self.loss_time_samples, device=self.device)
        return (
            sigma_max ** (1 / rho)
            + idx / (self.loss_time_samples - 1)
            * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
        ) ** rho


# ------------------------------------------------------------------ #
# Module-level helpers
# ------------------------------------------------------------------ #

def _pool_and_augment(a: torch.Tensor, module) -> torch.Tensor:
    """Mean-pool activation; append a bias column (ones) for nn.Linear with bias.

    For a Linear layer y = xW^T + b, augmenting a -> [a | 1] makes the outer
    product g^T @ a_aug = [gradW | gradb], so the dot-product similarity includes
    both weight and bias gradient contributions exactly.
    """
    a_pool = _mean_pool(a).float()
    if isinstance(module, torch.nn.Linear) and module.bias is not None:
        ones = torch.ones(a_pool.shape[0], 1, device=a_pool.device, dtype=a_pool.dtype)
        a_pool = torch.cat([a_pool, ones], dim=-1)
    return a_pool


def _mean_pool(x: torch.Tensor) -> torch.Tensor:
    """Pool a layer activation/gradient tensor to (B, features).

    Shapes handled:
        (B, features)           -> unchanged
        (B, T, features)        -> mean over T   (Linear, LayerNorm)
        (B, C, H, W)            -> mean over H,W (Conv2d -- C treated as features)
        (B, C, D, H, W)         -> mean over D,H,W
    """
    if x.ndim == 2:
        return x
    if x.ndim == 3:
        return x.mean(dim=1)   # (B, T, d) -> (B, d)
    if x.ndim == 4:
        return x.mean(dim=[2, 3])   # (B, C, H, W) -> (B, C)
    # General: mean over all spatial/sequence dims, keep batch and last feature
    return x.mean(dim=list(range(1, x.ndim - 1)))
