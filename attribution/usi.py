import sys, os
import torch
from einops import rearrange, repeat
from copy import deepcopy

from utils import print_utils, pytorch_utils

DEBUG_MODE = False
DEBUG_PARAM_NAMES = False


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        seed=45,
        batch_size=64,  # 64 for small GPUs, 128 for large GPUs (ref: CIFAR10)
        num_fisher_epochs=5,
        num_noises=100,
        num_steps=1,
        num_acum_steps=625,
        alpha=0.1,
        eps=1e-6,
        grad_clip=0.1,
        frozen_params=[
            "encoder.",
            "decoder.",
            "unpatchify.",
            "last.",
            "embedder.",
            # ".adapter.",
            ".mlp.",
            # ".attention.proj",
            # ".attention.qkv",
            ".bias",
        ],
    ):
        self.conf = conf
        self.fabric = fabric
        self.fabric.seed_everything(seed, workers=True)
        self.model = model.cpu()
        self.method_path = method_path
        self.device = device

        self.batch_size = batch_size
        self.num_fisher_epochs = num_fisher_epochs
        self.num_noises = num_noises
        self.num_steps = num_steps
        self.num_acum_steps = num_acum_steps
        self.alpha = alpha
        self.eps = eps
        self.grad_clip = grad_clip
        self.frozen_params = frozen_params

        self.progbar = lambda it, desc=None: print_utils.myprogbar(
            it, desc=desc, leave=True, doit=self.fabric.is_global_zero
        )

        if DEBUG_PARAM_NAMES:
            for name, pars in self.model.module.named_parameters():
                print(name)
            sys.exit()

    def run(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        extra,
        top_k_attrib,
    ):
        if DEBUG_MODE:
            print("!!!!! DEBUG MODE !!!!!")
        # Dataloaders
        dl_inference = torch.utils.data.DataLoader(
            dl_train.dataset,
            batch_size=(16 * 2 * self.batch_size) // self.num_noises,
            shuffle=False,
            num_workers=8,
            drop_last=False,
        )
        dl_unlearn = torch.utils.data.DataLoader(
            dl_train.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=8,
            drop_last=True,
        )
        N = len(dl_train.dataset)
        dl_inference, dl_unlearn = self.fabric.setup_dataloaders(
            dl_inference, dl_unlearn
        )

        # Fisher
        print("Compute Fisher matrix")
        model = deepcopy(self.model.module).to(self.device)
        fisher = self.compute_fisher(model, dl_unlearn)

        # Inference (original model)
        print("Original losses")
        model = deepcopy(self.model.module).to(self.device)
        all_idx, loss_t, _ = self.compute_inference_losses(model, dl_inference)
        loss_t = loss_t.unsqueeze(0)  # 1,Nt

        # Loop samples
        loss_u = []
        for i in range(len(samp_gen_attrib_x)):
            print(f"Sample {i+1}/{len(samp_gen_attrib_x)}")
            # Prepare
            model = deepcopy(self.model.module).to(self.device)
            model.train()
            optim = torch.optim.SGD(model.parameters(), lr=0)
            optim = self.fabric.setup_optimizers(optim)
            for name, pars in model.named_parameters():
                pars.requires_grad = not self.is_frozen_param(name)
            ax = repeat(samp_gen_attrib_x[i], "c h w -> b c h w", b=self.batch_size)
            ay = repeat(samp_gen_attrib_y[i], "d -> b d", b=self.batch_size)
            # Unlearn
            for i in range(self.num_steps):
                optim.zero_grad(set_to_none=True)
                for _ in self.progbar(
                    range(self.num_acum_steps), desc=f"Unlearn {i+1}/{self.num_steps}"
                ):
                    n, s, w = self.get_noise_info(ax.size())
                    ahat = self.get_model_pred(model, ax, n, s, ay)
                    loss = self.get_model_loss(ax, ahat, w=w)
                    self.fabric.backward(loss)
                if DEBUG_MODE:
                    print(f"    L = {loss.item():.3f}")
                with torch.no_grad():
                    for name, pars in model.named_parameters():
                        if name in fisher:
                            update = (
                                self.alpha
                                * (pars.grad / (N * fisher[name] + self.eps))
                                / self.num_steps
                            )
                            if self.grad_clip is not None:
                                update.clamp_(min=-self.grad_clip, max=self.grad_clip)
                            pars.add_(update)
            optim.zero_grad(set_to_none=True)
            # Inference (unlearned model)
            _, losses, _ = self.compute_inference_losses(model, dl_inference)
            loss_u.append(losses)
        loss_u = torch.stack(loss_u, dim=0)  # Ng,Nt
        if DEBUG_MODE:
            print("Loss sizes =", loss_u.size(), loss_t.size())

        with torch.inference_mode():
            # Loss comparison
            score = loss_u - loss_t

            # Sort and get correct indices
            ids = torch.argsort(score, dim=-1, descending=True)
            ids = ids[:, :top_k_attrib]
            ret_idx = []
            for i in range(len(ids)):
                ret_idx.append(all_idx[ids[i]])
            ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx, all_idx, score

    ###########################################################################

    def compute_fisher(self, model, dl):
        model.train()
        optim = pytorch_utils.get_optimizer(self.conf.training.optim, model)
        optim = self.fabric.setup_optimizers(optim)
        for name, pars in model.named_parameters():
            pars.requires_grad = not self.is_frozen_param(name)
        fisher = {}
        count = 0
        for i in range(self.num_fisher_epochs):
            for batch in self.progbar(
                dl, desc=f"Fisher {i+1}/{self.num_fisher_epochs}"
            ):
                _, x, y = batch[:3]
                n, s, w = self.get_noise_info(x.size())
                xhat = self.get_model_pred(model, x, n, s, y)
                loss = self.get_model_loss(x, xhat, w=w)
                optim.zero_grad(set_to_none=True)
                self.fabric.backward(loss)
                for name, pars in model.named_parameters():
                    if not pars.requires_grad:
                        continue
                    if name not in fisher:
                        fisher[name] = torch.zeros_like(pars.grad)
                    fisher[name] += pars.grad.detach().pow(2)
                count += 1
                if DEBUG_MODE and count >= 50:
                    break
            if DEBUG_MODE and count >= 50:
                break
        with torch.inference_mode():
            for key in fisher.keys():
                fisher[key] /= count
        return fisher

    ###########################################################################

    @torch.inference_mode()
    def compute_inference_losses(self, model, dl, noiseinfo=None):
        if noiseinfo == None:
            for batch in dl:
                idx, x, y = batch[:3]
                break
            noiseinfo = self.get_noise_info([self.num_noises] + list(x.size()[1:]))
        noise, sigma, weight = noiseinfo
        model.eval()
        idxs = []
        losses = []
        num = 0
        for batch in self.progbar(dl, desc="Inference"):
            idx, x, y = batch[:3]
            bsz = len(x)
            x = repeat(x, "b c h w -> (n b) c h w", n=self.num_noises)
            y = repeat(y, "b d -> (n b) d", n=self.num_noises)
            n = repeat(noise, "n c h w -> (n b) c h w", b=bsz)
            s = repeat(sigma, "n -> (n b)", b=bsz)
            w = repeat(weight, "n 1 1 1 -> (n b) 1 1 1", b=bsz)
            xhat = self.get_model_pred(model, x, n, s, y)
            loss = self.get_model_loss(x, xhat, w=w, reduction="none")
            loss = rearrange(loss, "(n b) c h w -> b (n c h w)", b=bsz).mean(-1)
            idxs.append(idx)
            losses.append(loss)
            num += len(loss)
            if DEBUG_MODE and num >= 100:
                break
        idxs = torch.cat(idxs, dim=0)
        losses = torch.cat(losses, dim=0)
        return idxs, losses, noiseinfo

    def get_noise_info(self, size):
        s = torch.randn([size[0], 1, 1, 1], device=self.device)
        sigma = (self.model.sigma_P_std * s + self.model.sigma_P_mean).exp()
        noise = sigma * torch.randn(size, device=self.device)
        weight = (sigma**2 + self.model.sigma_data**2) / (
            sigma * self.model.sigma_data
        ) ** 2
        return noise, sigma.view(-1), weight

    def get_model_pred(self, model, x, n, s, y):
        return model(x + n, s, y=y)

    def get_model_loss(self, x, xhat, w=1, reduction="mean"):
        loss = w * (xhat - x).pow(2)
        if reduction is None or reduction == "none":
            pass
        elif reduction == "mean":
            loss = loss.mean()
        elif reduction == "pixels":
            loss = loss.mean((-1, -2, -3))
        else:
            raise NotImplementedError
        return loss

    def is_frozen_param(self, name):
        for txt in self.frozen_params:
            if txt in name:
                return True
        return False
