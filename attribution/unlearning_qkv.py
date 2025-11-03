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
    get_optimizer,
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
        loss_time_samples=50,
        unlearn_lr=0.0005,
        unlearn_steps=1,
        unlearn_batch_size=80,
        unlearn_grad_accum_steps=625,
        eps=1e-6,
        validate_attrib_set=True,
        clip_grad=False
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
        self.clip_grad = clip_grad

    def run(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        extra,
        top_k_attrib,
    ):

        # for name, p in self.model.named_parameters():
        #     if "qkv" in name:
        #         p.requires_grad_(True)
        #     else:
        #         p.requires_grad_(False)
        
        # print_param_info(self.model)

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
        # Computing Fisher Matrix
        ###############################################################################

        # Computing or loading the fisher information matrix
        fisher_path = os.path.join(self.method_path, "unlearning_fisher-train.pt")
        # if FORCE_ALL_CALCS or not os.path.exists(fisher_path):
        if not os.path.exists(fisher_path):
            self.fabric.print(
                "Computing the fisher information matrix for all samples in training set before unlearning"
            )
            # collect fisher information
            self.fisher_matrix = estimate_fisher(
                self.model, dl_train, self.conf.model.loss, num_epochs=5
            )

            # save fisher information
            torch.save(self.fisher_matrix, fisher_path)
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
            np.save(initial_loss_path, self.initial_training_loss)
        else:
            self.fabric.print(
                "Loading loss already computed for all samples in training set before unlearning"
            )
            self.initial_training_loss = np.load(initial_loss_path)

        ds_gen = GenDataset(
            samp_gen_attrib_x, samp_gen_attrib_y
        )  # Note now images are normalized as after the data loader
        dl_gen = torch.utils.data.DataLoader(ds_gen, batch_size=self.batch_size, shuffle=False)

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
                np.save(initial_loss_gen_path, self.initial_gen_loss)
            else:
                self.fabric.print(
                    "Loading loss already computed for generated samples from attrib set before unlearning"
                )
                self.initial_gen_loss = np.load(initial_loss_gen_path)

        ###############################################################################
        # Performing Unlearning step - updating the full model
        ###############################################################################

        self.model = self.model_copy.to(self.device)  # restoring the initial model
        attrib_idx = []
        for idx, (sample_x, sample_y) in enumerate(
            zip(samp_gen_attrib_x, samp_gen_attrib_y)
        ):

            fn_unlearn_indices = os.path.join(
                self.method_path, "sample_wise_unlearning_indices"
            )
            fn_unlearn_idx = os.path.join(
                fn_unlearn_indices, f"unlearning_indices-{idx}.pt"
            )
            if not FORCE_ALL_CALCS and os.path.exists(fn_unlearn_indices) and os.path.exists(fn_unlearn_idx):
                print(
                    "Loading attribution indexes already computing with unlearned model"
                )
                att = torch.load(
                    fn_unlearn_idx, map_location=self.device, weights_only=True
                )[:top_k_attrib]
            else:
                print(f"Unlearning the model for sample {idx}")
                att = self.run_attrib_per_sample(
                    idx, sample_x, sample_y, dl_gen, dl_train, top_k_attrib
                )
            attrib_idx.append(att)
            # break

        attrib_idx = torch.stack(attrib_idx)
        print(attrib_idx.shape)
        return attrib_idx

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
            # for p in model.parameters():
            #     p.requires_grad_(True)
            # for name, p in model.named_parameters():
            #     if "qkv" in name:
            #         p.requires_grad_(True)
            #     else:
            #         p.requires_grad_(False)
            model.train()
            # optimizer = torch.optim.SGD(model.parameters(), lr=0, weight_decay=0)
            optimizer, param_names_to_optimize = get_optimizer(lr=0, model=model, optimizer_name='SGD', unlearn_params="qkv")
            optimizer = self.fabric.setup_optimizers(optimizer)

            print_param_info(model)

            sigma_P_mean, sigma_P_std = self.conf.model.loss.sigma_P
            sigma_data = self.conf.model.loss.sigma_data
            sample_x = sample_x.repeat(self.unlearn_batch_size, 1, 1, 1)
            sample_y = sample_y.repeat(self.unlearn_batch_size, 1)

            # run unlearning
            print("Running unlearning...")
            for optim_step in range(self.unlearn_steps):
                optimizer.zero_grad()
                pbar = tqdm(
                    range(self.unlearn_grad_accum_steps),
                    desc=f"Unlearning step {optim_step + 1}/{self.unlearn_steps}",
                )
                # Here, we do not use the same generator (different from what is done in unlearning.py)
                for step in pbar:
                    # generator = torch.Generator(device="cuda")
                    # generator.manual_seed(step)

                    # Sample a random sigma for each image
                    s = torch.randn(
                        [len(sample_x), 1, 1, 1],
                        device=sample_x.device
                    )
                    sigma = (sigma_P_std * s + sigma_P_mean).exp()
                    # noise = sigma * torch.randn_like(x)
                    noise = sigma * torch.randn(
                        sample_x.shape,
                        device=sample_x.device,
                        dtype=sample_x.dtype
                    )
                    noisy_x = sample_x + noise

                    xhat = model(noisy_x, sigma.view(-1), sample_y)
                    weight = (sigma**2 + sigma_data**2) / (sigma * sigma_data) ** 2
                    loss = (weight * (xhat - sample_x).pow(2)).mean()

                    self.fabric.backward(loss)

                # Added cliping of gradients (not used in original code from authors)
                if self.clip_grad:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in param_names_to_optimize:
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
            print("Unlearning done.")

            if save_ckpt:
                state = pytorch_utils.create_state(model=model)
                self.fabric.save(fn_unlearn, state)
        else:
            self.fabric.print("Loading unlearned model checkpoint...")
            state = pytorch_utils.create_state(model=model)
            self.fabric.load(fn_unlearn, state)
            model, _, _, _, _, _, _ = pytorch_utils.retrieve_state(state)
            self.fabric.print(f"  Loaded {fn_unlearn}")

        ###############################################################################
        # Computing loss for all samples in training set after unlearning
        ###############################################################################

        model.eval()

        # Computing loss for the training set after Unlearning
        final_loss_path = os.path.join(
            self.method_path, f"unlearning_final-loss-{idx}.npy"
        )
        if FORCE_ALL_CALCS or not os.path.exists(final_loss_path):
            self.fabric.print(
                "Computing loss for all samples in training set after unlearning"
            )
            with torch.inference_mode():
                final_training_loss = collect_loss(
                    model,
                    dl_train,
                    self.conf.model,
                    time_samples=self.loss_time_samples,
                    avg_timesteps=True,
                    init_random_seed=0,
                    device=self.device,
                )
            if save_ckpt:
                np.save(final_loss_path, final_training_loss)
        else:
            self.fabric.print(
                "Loading loss already computed for all samples in training set after unlearning"
            )
            final_training_loss = np.load(final_loss_path)

        if self.validate_attrib_set:
            final_loss_gen_path = os.path.join(
                self.method_path, f"unlearning_final-loss-gen-samples-{idx}.npy"
            )
            if FORCE_ALL_CALCS or not os.path.exists(final_loss_gen_path):
                self.fabric.print(
                    "Computing loss for generated samples from attrib set after unlearning"
                )
                with torch.inference_mode():
                    final_gen_loss = collect_loss(
                        model,
                        dl_gen,
                        self.conf.model,
                        time_samples=self.loss_time_samples,
                        avg_timesteps=True,
                        init_random_seed=0,
                        device=self.device,
                    )
                if save_ckpt:
                    np.save(final_loss_gen_path, final_gen_loss)
            else:
                self.fabric.print(
                    "Loading loss already computed for generated samples from attrib set after unlearning"
                )
                final_gen_loss = np.load(final_loss_gen_path)

        train_influence = final_training_loss - self.initial_training_loss

        influence_sorted = -np.sort(-train_influence)
        # print("Most influential loss values: ", influence_sorted[:top_k_attrib])

        rank_idx = torch.tensor(np.argsort(-train_influence))

        if self.validate_attrib_set:
            train_influence_gen = final_gen_loss - self.initial_gen_loss
            print(
                "Loss difference of samples from generated attrib set: ",
                train_influence_gen,
            )

        fn_unlearn_indices = os.path.join(
            self.method_path, "sample_wise_unlearning_indices"
        )
        os.makedirs(os.path.join(fn_unlearn_indices), exist_ok=True)

        torch.save(
            rank_idx.cpu().long(),
            os.path.join(fn_unlearn_indices, f"unlearning_indices-{idx}.pt"),
        )

        return rank_idx[:top_k_attrib]
