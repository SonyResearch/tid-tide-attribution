import sys, os, argparse
import numpy as np
from omegaconf import OmegaConf
from tqdm import tqdm
import torch, lightning, torchinfo, torchvision
import importlib
import copy
import torch.nn.functional as F
from torchvision.transforms import ToPILImage

sys.path.append(os.getcwd())
from lib import flexdataset, augment, trainer_module
from utils import pytorch_utils, print_utils
from attribution.attrib_utils import (
    estimate_fisher,
    collect_loss,
    print_param_info,
    GenDataset,
)


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cuda",
        batch_size=20,
        loss_batch_size=400,
        loss_time_samples=20,
        unlearn_lr=0.0005,
        unlearn_steps=20,
        unlearn_batch_size=100,
        unlearn_grad_accum_steps=10,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size
        self.loss_batch_size = loss_batch_size
        self.loss_time_samples = loss_time_samples
        self.unlearn_lr = unlearn_lr
        self.unlearn_steps = unlearn_steps
        self.unlearn_batch_size = unlearn_batch_size
        self.unlearn_grad_accum_steps = unlearn_grad_accum_steps

    def run(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        top_k_attrib,
    ):
        ds_train = dl_train.dataset

        # top_k_attrib = self.conf.attribution.top_k_attrib
        top_k_attrib = top_k_attrib * len(samp_gen_attrib_x)

        model_copy = copy.deepcopy(
            self.model
        )  # need this bcoz the model p.grad becomes none while computing fisher
        self.model.to(self.device).eval()

        ###############################################################################
        # Computing Fisher Matrix
        ###############################################################################

        # Computing or loading the fisher information matrix
        fisher_path = os.path.join(self.method_path, "unlearning_fisher-train.pt")
        if not os.path.exists(fisher_path):
            self.fabric.print(
                "Computing the fisher information matrix for all samples in training set before unlearning"
            )
            # collect fisher information
            fisher_matrix = estimate_fisher(
                self.model, dl_train, self.conf.model.loss, num_epochs=5
            )

            # save fisher information
            torch.save(fisher_matrix, fisher_path)
        else:
            self.fabric.print(
                "Loading the fisher information matrix from ", fisher_path
            )
            fisher_matrix = torch.load(
                fisher_path, map_location=self.device, weights_only=True
            )

        ###############################################################################
        # Computing loss for all samples in training set before unlearning
        ###############################################################################

        # Computing loss for the training set before Unlearning
        initial_loss_path = os.path.join(
            self.method_path, "unlearning_initial-loss-1.npy"
        )
        if not os.path.exists(initial_loss_path):
            self.fabric.print(
                "Computing loss for all samples in training set before unlearning"
            )
            with torch.no_grad():
                initial_training_loss = collect_loss(
                    self.model,
                    dl_train,
                    self.conf.model,
                    batch_size=self.loss_batch_size,
                    time_samples=self.loss_time_samples,
                    avg_timesteps=True,
                    init_random_seed=0,
                    device=self.device,
                )
            np.save(initial_loss_path, initial_training_loss)
        else:
            self.fabric.print(
                "Loading loss already computed for all samples in training set before unlearning"
            )
            initial_training_loss = np.load(initial_loss_path)

        ds_gen_n = GenDataset(
            samp_gen_attrib_x, samp_gen_attrib_y
        )  # Note now images are normalized as after the data loader
        # ds_gen_m = GenDataset(samp_gen_ref_x, samp_gen_ref_y)
        ds_gen = torch.utils.data.ConcatDataset(
            [ds_gen_n, ds_gen_m]
        )  # TODO: Dipam, why?
        dl_gen = torch.utils.data.DataLoader(ds_gen, batch_size=20, shuffle=False)

        initial_loss_gen_path = os.path.join(
            self.method_path, "unlearning_initial-loss-gen-samples-1.npy"
        )
        if not os.path.exists(initial_loss_gen_path):
            self.fabric.print(
                "Computing loss for generated samples from attrib set and ref set before unlearning"
            )
            with torch.no_grad():
                initial_gen_loss = collect_loss(
                    self.model,
                    dl_gen,
                    self.conf.model,
                    batch_size=400,
                    time_samples=self.loss_time_samples,
                    avg_timesteps=True,
                    init_random_seed=0,
                    device=self.device,
                )
            np.save(initial_loss_gen_path, initial_gen_loss)
        else:
            self.fabric.print(
                "Loading loss already computed for generated samples from attrib set and ref set before unlearning"
            )
            initial_gen_loss = np.load(initial_loss_gen_path)

        ###############################################################################
        # Performing Unlearning step - updating the full model
        ###############################################################################

        self.model = model_copy.to(self.device)  # restoring the initial model

        fn_unlearn = os.path.join(
            self.method_path, "unlearning_checkpoint-unlearn-1.ckpt"
        )
        if not os.path.exists(fn_unlearn):
            for p in self.model.parameters():
                p.requires_grad_(True)
            self.model.train()
            optimizer = torch.optim.SGD(self.model.parameters(), lr=0, weight_decay=0)
            optimizer = self.fabric.setup_optimizers(optimizer)

            print_param_info(self.model)
            len_dataset = len(ds_train)
            print("Length of dataset: ", len_dataset)

            sigma_P_mean, sigma_P_std = self.conf.model.loss.sigma_P
            sigma_data = self.conf.model.loss.sigma_data

            # run unlearning
            print("Running unlearning...")
            for optim_step in range(self.unlearn_steps):
                optimizer.zero_grad()
                pbar = tqdm(
                    range(self.unlearn_grad_accum_steps),
                    desc=f"Unlearning step {optim_step + 1}/{self.unlearn_steps}",
                )
                for step in pbar:
                    generator = torch.Generator(device="cuda")
                    generator.manual_seed(step)

                    # Sample a random sigma for each image
                    s = torch.randn(
                        [len(samp_gen_attrib_x), 1, 1, 1],
                        device=samp_gen_attrib_x.device,
                        generator=generator,
                    )
                    sigma = (sigma_P_std * s + sigma_P_mean).exp()
                    # noise = sigma * torch.randn_like(x)
                    noise = sigma * torch.randn(
                        samp_gen_attrib_x.shape,
                        device=samp_gen_attrib_x.device,
                        dtype=samp_gen_attrib_x.dtype,
                        generator=generator,
                    )
                    noisy_x = samp_gen_attrib_x + noise

                    xhat = self.model(noisy_x, sigma.view(-1), samp_gen_attrib_y)
                    weight = (sigma**2 + sigma_data**2) / (sigma * sigma_data) ** 2
                    loss = (weight * (xhat - samp_gen_attrib_x).pow(2)).mean()
                    # loss.backward()
                    self.fabric.backward(loss)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=1.0
                    )

                with torch.no_grad():
                    for n, p in self.model.named_parameters():
                        update_p = (
                            self.unlearn_lr
                            * p.grad.double()
                            / (fisher_matrix[n] * len_dataset)
                            / self.unlearn_grad_accum_steps
                        )
                        # torch.nn.utils.clip_grad_norm_(update_p, max_norm=1.0)
                        if not torch.isnan(update_p).any():
                            p.add_(update_p)
                        # else:
                        #     print(n, update_p, fisher_matrix[n])  # _forward_module.module.a_embedder.emb
                    # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.zero_grad()
            print("Unlearning done.")

            state = pytorch_utils.create_state(model=self.model)
            self.fabric.save(fn_unlearn, state)
        else:
            self.fabric.print("Loading unlearned model checkpoint...")
            state = pytorch_utils.create_state(model=self.model)
            self.fabric.load(fn_unlearn, state)
            self.model, _, _, _, _, _, _ = pytorch_utils.retrieve_state(state)
            self.fabric.print(f"  Loaded {fn_unlearn}")

        ###############################################################################
        # Computing loss for all samples in training set after unlearning
        ###############################################################################

        self.model.eval()

        # Computing loss for the training set before Unlearning
        final_loss_path = os.path.join(self.method_path, "unlearning_final-loss-1.npy")
        if not os.path.exists(final_loss_path):
            self.fabric.print(
                "Computing loss for all samples in training set after unlearning"
            )
            with torch.no_grad():
                final_training_loss = collect_loss(
                    self.model,
                    dl_train,
                    self.conf.model,
                    batch_size=self.loss_batch_size,
                    time_samples=self.loss_time_samples,
                    avg_timesteps=True,
                    init_random_seed=0,
                    device=self.device,
                )
            np.save(final_loss_path, final_training_loss)
        else:
            self.fabric.print(
                "Loading loss already computed for all samples in training set after unlearning"
            )
            final_training_loss = np.load(final_loss_path)

        final_loss_gen_path = os.path.join(
            self.method_path, "unlearning_final-loss-gen-samples-1.npy"
        )
        if not os.path.exists(final_loss_gen_path):
            self.fabric.print(
                "Computing loss for generated samples from set N and M after unlearning"
            )
            with torch.no_grad():
                final_gen_loss = collect_loss(
                    self.model,
                    dl_gen,
                    self.conf.model,
                    batch_size=400,
                    time_samples=self.loss_time_samples,
                    avg_timesteps=True,
                    init_random_seed=0,
                    device=self.device,
                )
            np.save(final_loss_gen_path, final_gen_loss)
        else:
            self.fabric.print(
                "Loading loss already computed for generated samples from set N and M after unlearning"
            )
            final_gen_loss = np.load(final_loss_gen_path)

        train_influence = final_training_loss - initial_training_loss
        train_len = len(train_influence)
        print(initial_training_loss)
        print(train_len)
        print(final_training_loss)

        influence_sorted = -np.sort(-train_influence)
        rank_idx = torch.tensor(np.argsort(-train_influence))
        print("Most influential loss values: ", influence_sorted[:50])

        rank_idx = rank_idx[:top_k_attrib]

        train_influence_gen = final_gen_loss - initial_gen_loss
        print(
            "Loss difference of samples from generated sets N and M: ",
            train_influence_gen,
        )

        return rank_idx
