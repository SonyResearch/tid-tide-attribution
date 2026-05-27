import sys, os
import numpy as np
from tqdm import tqdm
import torch
import copy
import torch.nn.functional as F

sys.path.append(os.getcwd())
from utils import pytorch_utils
from attribution.attrib_utils import (
    estimate_fisher,
    collect_loss,
    print_param_info,
    GenDataset,
)

FORCE_ALL_CALCS = True


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cuda",
        batch_size=10,
        num_workers=8,
        loss_time_samples=20,
        unlearn_lr=0.0005,
        unlearn_steps=1,
        unlearn_batch_size=80,
        unlearn_grad_accum_steps=625,
        eps=1e-5,
        validate_attrib_set=False,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.loss_time_samples = loss_time_samples
        self.unlearn_lr = unlearn_lr
        self.unlearn_steps = unlearn_steps
        self.unlearn_batch_size = unlearn_batch_size
        self.unlearn_grad_accum_steps = unlearn_grad_accum_steps
        self.eps = eps
        self.validate_attrib_set = validate_attrib_set

    def run(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        extra,
        top_k_attrib,
    ):

        self.model_copy = copy.deepcopy(
            self.model.module
        )  # need this bcoz the model p.grad becomes none while computing fisher
        self.model.to(self.device).eval()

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

        ###############################################################################
        # Computing Fisher Matrix (shared across all ranks)
        ###############################################################################

        # Computing or loading the fisher information matrix
        fisher_path = os.path.join(self.method_path, "unlearning_fisher-train.pt")
        if FORCE_ALL_CALCS or not os.path.exists(fisher_path):
            self.fabric.print(
                "Computing the fisher information matrix for all samples in training set before unlearning"
            )
            # collect fisher information
            self.fisher_matrix = estimate_fisher(
                self.model, dl_train, self.conf.model.loss, num_epochs=5
            )

            # save fisher information (only rank 0)
            if self.fabric.is_global_zero:
                torch.save(self.fisher_matrix, fisher_path)
            self.fabric.barrier()
        else:
            self.fabric.print(
                "Loading the fisher information matrix from ", fisher_path
            )
            self.fisher_matrix = torch.load(
                fisher_path, map_location=self.device, weights_only=True
            )

        ###############################################################################
        # Computing loss for all samples in training set before unlearning
        ###############################################################################

        # Computing loss for the training set before Unlearning
        initial_loss_path = os.path.join(
            self.method_path, "unlearning_initial-loss.npy"
        )
        if FORCE_ALL_CALCS or not os.path.exists(initial_loss_path):
            self.fabric.print(
                "Computing loss for all samples in training set before unlearning"
            )
            with torch.inference_mode():
                self.initial_training_loss = collect_loss(
                    self.model,
                    dl_train,
                    self.conf.model,
                    time_samples=self.loss_time_samples,
                    avg_timesteps=True,
                    init_random_seed=0,
                    device=self.device,
                )
            if self.fabric.is_global_zero:
                np.save(initial_loss_path, self.initial_training_loss)
            self.fabric.barrier()
        else:
            self.fabric.print(
                "Loading loss already computed for all samples in training set before unlearning"
            )
            self.initial_training_loss = np.load(initial_loss_path)

        ds_gen = GenDataset(
            samp_gen_attrib_x, samp_gen_attrib_y
        )  # Note now images are normalized as after the data loader
        dl_gen = torch.utils.data.DataLoader(ds_gen, batch_size=20, shuffle=False)

        if self.validate_attrib_set:
            initial_loss_gen_path = os.path.join(
                self.method_path, "unlearning_initial-loss-gen-samples.npy"
            )
            if FORCE_ALL_CALCS or not os.path.exists(initial_loss_gen_path):
                self.fabric.print(
                    "Computing loss for generated samples from attrib set before unlearning"
                )
                with torch.inference_mode():
                    self.initial_gen_loss = collect_loss(
                        self.model,
                        dl_gen,
                        self.conf.model,
                        time_samples=self.loss_time_samples,
                        avg_timesteps=True,
                        init_random_seed=0,
                        device=self.device,
                    )
                if self.fabric.is_global_zero:
                    np.save(initial_loss_gen_path, self.initial_gen_loss)
                self.fabric.barrier()
            else:
                self.fabric.print(
                    "Loading loss already computed for generated samples from attrib set before unlearning"
                )
                self.initial_gen_loss = np.load(initial_loss_gen_path)

        ###############################################################################
        # Distribute samples across ranks (PARALLEL)
        ###############################################################################

        num_samples = len(samp_gen_attrib_x)
        world_size = self.fabric.world_size
        rank = self.fabric.global_rank

        # Distribute samples evenly across ranks
        samples_per_rank = (num_samples + world_size - 1) // world_size  # ceil division
        start_idx = rank * samples_per_rank
        end_idx = min((rank + 1) * samples_per_rank, num_samples)

        self.fabric.print(
            f"Rank {rank}: Processing samples {start_idx} to {end_idx} (total {end_idx - start_idx})"
        )

        ###############################################################################
        # Performing Unlearning step - each rank handles its samples
        ###############################################################################

        self.model = self.model_copy.to(self.device)  # restoring the initial model
        attrib_idx_local = []

        for idx in range(start_idx, end_idx):
            sample_x = samp_gen_attrib_x[idx]
            sample_y = samp_gen_attrib_y[idx]

            fn_unlearn_indices = os.path.join(
                self.method_path, "sample_wise_unlearning_indices"
            )
            fn_unlearn_idx = os.path.join(
                fn_unlearn_indices, f"unlearning_indices-{idx}.pt"
            )
            if (
                not FORCE_ALL_CALCS
                and os.path.exists(fn_unlearn_indices)
                and os.path.exists(fn_unlearn_idx)
            ):
                self.fabric.print(
                    f"[Rank {rank}] Loading attribution indexes for sample {idx}"
                )
                att = torch.load(
                    fn_unlearn_idx, map_location=self.device, weights_only=True
                )[:top_k_attrib]
            else:
                self.fabric.print(f"[Rank {rank}] Unlearning the model for sample {idx}")
                att = self.run_attrib_per_sample(
                    idx, sample_x, sample_y, dl_gen, dl_train, top_k_attrib
                )
            attrib_idx_local.append(att)

        self.fabric.print(f"[Rank {rank}] Local attributions computed: {len(attrib_idx_local)} samples")

        ###############################################################################
        # Gather results on rank 0
        ###############################################################################

        # Gather all attributions on rank 0
        if len(attrib_idx_local) > 0:
            # Pad local results to same shape for gather
            local_shape = [len(attrib_idx_local), top_k_attrib]
            attrib_idx_local = torch.stack(attrib_idx_local) if attrib_idx_local else torch.zeros(
                0, top_k_attrib, dtype=torch.long, device=self.device
            )
        else:
            attrib_idx_local = torch.zeros(
                0, top_k_attrib, dtype=torch.long, device=self.device
            )

        # Gather all results to rank 0
        gathered_attribs = self.fabric.all_gather(attrib_idx_local)

        if self.fabric.is_global_zero:
            # Concatenate results from all ranks
            attrib_idx = torch.cat([g for g in gathered_attribs if g.shape[0] > 0], dim=0)
            self.fabric.print(f"Total attributions gathered: {attrib_idx.shape}")
        else:
            attrib_idx = None

        self.fabric.barrier()

        # Broadcast result to all ranks (or just return on rank 0)
        if attrib_idx is None:
            attrib_idx = torch.zeros(num_samples, top_k_attrib, dtype=torch.long, device=self.device)

        dummy_idx = torch.zeros(0, dtype=torch.long)
        dummy_scores = torch.zeros(0, dtype=torch.float)

        return attrib_idx, dummy_idx, dummy_scores

    def run_attrib_per_sample(
        self, idx, sample_x, sample_y, dl_gen, dl_train, top_k_attrib, save_ckpt=False
    ):

        ds_train = dl_train.dataset
        len_dataset = len(ds_train)

        model = copy.deepcopy(self.model)

        fn_unlearn = os.path.join(
            self.method_path, f"unlearning_checkpoint-unlearn-{idx}.ckpt"
        )
        if FORCE_ALL_CALCS or not os.path.exists(fn_unlearn):
            for p in model.parameters():
                p.requires_grad_(True)
            model.train()
            optimizer = torch.optim.SGD(model.parameters(), lr=0, weight_decay=0)
            optimizer = self.fabric.setup_optimizers(optimizer)

            print_param_info(model)

            sigma_P_mean, sigma_P_std = self.conf.model.loss.sigma_P
            sigma_data = self.conf.model.loss.sigma_data
            sample_x = sample_x.repeat(self.unlearn_batch_size, 1, 1, 1)
            sample_y = sample_y.repeat(self.unlearn_batch_size, 1)

            # run unlearning
            self.fabric.print("Running unlearning...")
            for optim_step in range(self.unlearn_steps):
                optimizer.zero_grad()
                pbar = tqdm(
                    range(self.unlearn_grad_accum_steps),
                    desc=f"Unlearning step {optim_step + 1}/{self.unlearn_steps}",
                    disable=not self.fabric.is_global_zero,
                )
                for step in pbar:
                    generator = torch.Generator(device="cuda")
                    generator.manual_seed(step)

                    # Sample a random sigma for each image
                    s = torch.randn(
                        [len(sample_x), 1, 1, 1],
                        device=sample_x.device,
                        generator=generator,
                    )
                    sigma = (sigma_P_std * s + sigma_P_mean).exp()
                    # noise = sigma * torch.randn_like(x)
                    noise = sigma * torch.randn(
                        sample_x.shape,
                        device=sample_x.device,
                        dtype=sample_x.dtype,
                        generator=generator,
                    )
                    noisy_x = sample_x + noise

                    xhat = model(noisy_x, sigma.view(-1), sample_y)
                    weight = (sigma**2 + sigma_data**2) / (sigma * sigma_data) ** 2
                    loss = (weight * (xhat - sample_x).pow(2)).mean()

                    self.fabric.backward(loss)
                    # Added cliping of gradients (not used in original code from authors)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        n = "_forward_module.module." + n
                        update_p = (
                            self.unlearn_lr
                            * p.grad.double()
                            / (self.fisher_matrix[n] * len_dataset + self.eps)
                            / self.unlearn_grad_accum_steps
                        )
                        if not torch.isnan(update_p).any():
                            p.add_(update_p)
            optimizer.zero_grad()
            self.fabric.print("Unlearning done.")

            # save checkpoint
            os.makedirs(
                os.path.join(self.method_path, "sample_wise_unlearning_indices"),
                exist_ok=True,
            )

        # Computing the loss of this unlearned model on the training set - used for the fisher information
        with torch.inference_mode():
            model.eval()
            loss_unlearned = collect_loss(
                model,
                dl_train,
                self.conf.model,
                time_samples=self.loss_time_samples,
                avg_timesteps=True,
                init_random_seed=0,
                device=self.device,
            )

        # Compute the attributions using unlearning method
        attrib_idx = self._compute_attrib_indices(
            idx,
            loss_unlearned,
            top_k_attrib,
            self.initial_training_loss,
        )

        return attrib_idx

    def _compute_attrib_indices(
        self, idx, loss_unlearned, top_k_attrib, initial_training_loss
    ):
        # Compute influence as change in loss (expected to be negative for important samples)
        influence = initial_training_loss - loss_unlearned
        # Top-k highest influence (most important)
        top_k_values, top_k_indices = torch.topk(
            torch.tensor(influence, dtype=torch.float32), k=top_k_attrib
        )

        # Save for reference
        fn_unlearn_indices = os.path.join(
            self.method_path, "sample_wise_unlearning_indices"
        )
        os.makedirs(fn_unlearn_indices, exist_ok=True)
        fn_unlearn_idx = os.path.join(
            fn_unlearn_indices, f"unlearning_indices-{idx}.pt"
        )
        torch.save(top_k_indices, fn_unlearn_idx)

        return top_k_indices
