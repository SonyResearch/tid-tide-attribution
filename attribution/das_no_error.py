"""DAS ablation 1: remove error_train weighting from score computation.

Full DAS:  score = error_train(z) * e_q · K⁻¹ · e_z
This:      score =               e_q · K⁻¹ · e_z

Gradient files are loaded in priority order:
  1. Own cached grads in method_path  (from a previous run of this method)
  2. Sibling --post_das directory     (if DAS has already been run)
  3. Compute from scratch             (same projection as DAS, saved to method_path)
"""

import os
import re
import sys
import numpy as np
import torch
import torch.nn.functional as F
from functools import partial
from tqdm import tqdm as _tqdm
tqdm = partial(_tqdm, file=sys.stdout)
from torch.func import vmap, grad

sys.path.append(os.getcwd())
from attribution.attrib_utils import GenDataset, count_parameters
from trak.projectors import ProjectionType, CudaProjector


def _detect_resume_row(path, n_rows, proj_dim):
    if not os.path.exists(path):
        return 0
    arr = np.memmap(path, dtype=np.float32, mode="r", shape=(n_rows, proj_dim))
    nonzero = np.any(arr != 0, axis=1)
    if nonzero.all():
        return n_rows
    zero_rows = np.where(~nonzero)[0]
    return int(zero_rows[0])


class Attributor:

    def __init__(self, conf, fabric, model, method_path, device="cuda",
                 batch_size=8, num_workers=8, proj_dim=16384):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.proj_dim = proj_dim

        if conf.data.name in ("cifar2", "cifar10"):
            self.loss_time_samples = 100
            self.lamb = 100
        elif conf.data.name == "celeba":
            self.loss_time_samples = 100
            self.lamb = 5000
        else:
            self.loss_time_samples = 50
            self.lamb = 5000

        self.das_path = re.sub(r"--post_das.*$", "--post_das", method_path)

    def run(self, dl_train, samp_gen_attrib_x, samp_gen_attrib_y, extra, top_k_attrib):
        self.model.to(self.device)
        self.model.eval()
        self.fabric.print(f"DAS-no-error started on {self.device}")

        ds_train = dl_train.dataset
        dl_train = torch.utils.data.DataLoader(
            ds_train, batch_size=self.batch_size, shuffle=False,
            num_workers=self.num_workers, drop_last=False,
            persistent_workers=False, pin_memory=True,
        )
        dl_train = self.fabric.setup_dataloaders(dl_train)

        ds_gen = GenDataset(samp_gen_attrib_x, samp_gen_attrib_y)
        dl_gen = torch.utils.data.DataLoader(
            ds_gen, batch_size=self.batch_size, shuffle=False
        )

        n_train = len(ds_train)
        n_gen = len(ds_gen)
        timesteps = self._make_timesteps()

        train_keys, gen_keys, train_idx = self._get_grad_keys(
            dl_train, dl_gen, n_train, n_gen, timesteps
        )

        # Scoring: e_q · K⁻¹ · e_z  (no error_train)
        scores_path = os.path.join(self.method_path, "das_no_error_scores.pt")
        if os.path.exists(scores_path):
            self.fabric.print("Loading cached scores...")
            scores = torch.load(scores_path, weights_only=True)
        else:
            self.fabric.print("Computing scores (kernel inversion, no error_train)...")
            with torch.no_grad():
                kernel  = _get_A_B(train_keys.T, train_keys)
                kernel  = _to_cpu(kernel)
                kernel_ = _get_A_inv(kernel, self.lamb)
                kernel_ = _to_cpu(kernel_)
                features = _get_A_B(train_keys, kernel_)
                features = _to_cpu(features)
                scores   = _get_A_B(gen_keys, features.T)
                scores   = _to_cpu(scores).float()
            torch.save(scores, scores_path)
            self.fabric.print(f"Saved scores → {scores_path}")

        self.fabric.print(f"Scores: {scores.shape}")
        ids     = torch.argsort(scores, dim=-1, descending=True)[:, :top_k_attrib].cpu()
        ret_idx = torch.stack([train_idx[ids[i]] for i in range(n_gen)])
        return ret_idx, train_idx, scores

    # ------------------------------------------------------------------ #

    def _get_grad_keys(self, dl_train, dl_gen, n_train, n_gen, timesteps):
        """Load or compute (train_keys, gen_keys, train_idx)."""
        local_train = os.path.join(self.method_path, "das_train_grads.npy")
        local_gen   = os.path.join(self.method_path, "das_gen_grads.npy")
        das_train   = os.path.join(self.das_path,    "das_train_grads.npy")
        das_gen     = os.path.join(self.das_path,    "das_gen_grads.npy")

        if os.path.exists(local_train) and os.path.exists(local_gen):
            self.fabric.print(f"Loading own cached grads from {self.method_path}")
            src_train, src_gen = local_train, local_gen
        elif os.path.exists(das_train) and os.path.exists(das_gen):
            self.fabric.print(f"Loading DAS grads from {self.das_path}")
            src_train, src_gen = das_train, das_gen
        else:
            self.fabric.print("Computing gradients from scratch...")
            self._compute_and_save_grads(
                dl_train, dl_gen, n_train, n_gen, timesteps, local_train, local_gen
            )
            src_train, src_gen = local_train, local_gen

        # Detect proj_dim from file size
        raw = np.memmap(src_train, dtype=np.float32, mode="r")
        proj_dim = raw.size // n_train
        del raw

        train_keys = torch.from_numpy(
            np.array(np.memmap(src_train, dtype=np.float32, mode="r",
                               shape=(n_train, proj_dim)))
        ).to(self.device)
        gen_keys = torch.from_numpy(
            np.array(np.memmap(src_gen, dtype=np.float32, mode="r",
                               shape=(n_gen, proj_dim)))
        ).to(self.device)
        self.fabric.print(f"  train_keys: {tuple(train_keys.shape)}, gen_keys: {tuple(gen_keys.shape)}")

        train_idx = self._get_all_idx(dl_train)
        return train_keys, gen_keys, train_idx

    def _compute_and_save_grads(self, dl_train, dl_gen, n_train, n_gen,
                                 timesteps, train_path, gen_path):
        projector = CudaProjector(
            grad_dim=count_parameters(self.model),
            proj_dim=self.proj_dim,
            seed=42,
            proj_type=ProjectionType.normal,
            device=self.device,
            max_batch_size=self.batch_size,
        )

        # Training gradients (with resume support)
        start_row = _detect_resume_row(train_path, n_train, self.proj_dim)
        mode = "w+" if start_row == 0 else "r+"
        if start_row < n_train:
            self.fabric.print(f"  Computing train grads (resuming from row {start_row})...")
            train_keys = np.memmap(train_path, dtype=np.float32, mode=mode,
                                   shape=(n_train, self.proj_dim))
            self._get_grads(dl_train, timesteps, projector, train_keys,
                            start_batch=start_row // self.batch_size)
        else:
            self.fabric.print("  Train grads already complete.")

        # Gen gradients (always recompute)
        self.fabric.print("  Computing gen grads...")
        gen_keys = np.memmap(gen_path, dtype=np.float32, mode="w+",
                             shape=(n_gen, self.proj_dim))
        self._get_grads(dl_gen, timesteps, projector, gen_keys)

        del projector
        torch.cuda.empty_cache()

    def _get_grads(self, dataloader, timesteps, projector, dstore_keys,
                   start_batch=0):
        model = self.model
        params  = {k: v.detach() for k, v in model.named_parameters()}
        buffers = {k: v.detach() for k, v in model.named_buffers()}

        def compute_f(params, buffers, sigma, noisy_x, y):
            noisy_x    = noisy_x.unsqueeze(0)
            y          = y.unsqueeze(0)
            predictions = torch.func.functional_call(
                model, (params, buffers), args=(noisy_x, sigma.view(-1), y)
            )
            return predictions.float().reshape(1, -1).mean()

        ft_sample_grad = vmap(grad(compute_f), in_dims=(None, None, 0, 0, 0),
                              randomness="different")

        with torch.no_grad():
            for step, batch in tqdm(enumerate(dataloader), total=len(dataloader),
                                    desc="Projected grads"):
                torch.cuda.empty_cache()
                idx, x, y = batch[:3]
                bsz = x.shape[0]

                if step < start_batch:
                    continue

                emb = None
                for index_t, t in enumerate(timesteps):
                    tsteps = torch.tensor([t] * bsz, device=self.device)
                    generator = torch.Generator(device=self.device)
                    generator.manual_seed(index_t)
                    noise   = tsteps.view(-1, 1, 1, 1).float() * torch.randn(
                        x.shape, device=x.device, dtype=x.dtype, generator=generator
                    )
                    noisy_x = (x + noise).detach()

                    g = ft_sample_grad(params, buffers,
                                       tsteps.view(-1, 1, 1, 1), noisy_x, y)
                    g = _vectorize(list(g.values()))
                    g = g / (g.norm(dim=-1, keepdim=True) + 1e-8)
                    emb = g if emb is None else emb + g

                emb = emb / self.loss_time_samples
                emb = projector.project(emb, model_id=0)
                dstore_keys[step * self.batch_size : step * self.batch_size + bsz] = (
                    emb.detach().cpu().numpy()
                )
                dstore_keys.flush()
                del emb, g

    def _get_all_idx(self, dataloader):
        all_idx = []
        for batch in dataloader:
            all_idx.append(batch[0].cpu())
        return torch.cat(all_idx, dim=0)

    def _make_timesteps(self):
        sigma_max = self.conf.model.sampler.sigma_max
        sigma_min = self.conf.model.sampler.sigma_min
        rho       = self.conf.model.sampler.rho
        idx = torch.arange(self.loss_time_samples)
        return (
            sigma_max ** (1 / rho)
            + idx / (self.loss_time_samples - 1)
            * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
        ) ** rho


# ------------------------------------------------------------------ #
# Matrix helpers (avoid importing das.py due to its module-level trak test)
# ------------------------------------------------------------------ #

def _get_A_B(A, B, batch_size=2048):
    A_gpu = A.cuda()
    B_gpu = B.cuda()
    blocks = torch.split(A_gpu, batch_size, dim=0)
    result = torch.empty((A_gpu.shape[0], B_gpu.shape[1]),
                         dtype=A_gpu.dtype, device=A_gpu.device)
    for i, block in enumerate(blocks):
        start = i * batch_size
        end   = min(A_gpu.shape[0], (i + 1) * batch_size)
        result[start:end] = block @ B_gpu
    del A_gpu, B_gpu
    torch.cuda.empty_cache()
    return result


def _get_A_inv(A_cpu, lambda_reg):
    A = A_cpu.cuda()
    A += lambda_reg * torch.eye(A.size(0), dtype=A.dtype, device=A.device)
    A  = torch.linalg.inv(A)
    A /= A.abs().mean()
    return A


def _to_cpu(tensor):
    if tensor.is_cuda:
        cpu = tensor.cpu()
        del tensor
        torch.cuda.empty_cache()
        return cpu
    return tensor


def _vectorize(grads):
    bsz = grads[0].shape[0]
    return torch.cat([g.reshape(bsz, -1) for g in grads], dim=-1)
