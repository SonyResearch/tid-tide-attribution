import sys, os
import torch
from einops import rearrange, repeat
from copy import deepcopy

from utils import print_utils, pytorch_utils

DEBUG_MODE = False


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        seed=45,
        batch_size=64,  # 64 for small GPUs, 128 for large GPUs (CIFAR10)
        max_steps=None,
        lamb=0.15,
        unlearn_thres=1,
        lr_factor=10,
        use_cfg=False,
        frozen_params=[],  # [".bias"]
    ):
        self.conf = conf
        self.fabric = fabric
        self.fabric.seed_everything(seed, workers=True)
        self.model = model.cpu()
        self.method_path = method_path
        self.device = device

        self.batch_size = batch_size
        self.max_steps = max_steps
        self.lamb = lamb
        self.unlearn_thres = unlearn_thres
        self.conf.training.optim.lr /= lr_factor
        self.use_cfg = use_cfg
        self.frozen_params = frozen_params

        self.cfg = self.model.sampler.cfg

        self.progbar = lambda it, desc=None: print_utils.myprogbar(
            it, desc=desc, leave=True, doit=self.fabric.is_global_zero
        )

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
            batch_size=self.batch_size,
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
        dl_inference, dl_unlearn = self.fabric.setup_dataloaders(
            dl_inference, dl_unlearn
        )

        # Get sampling noise
        xgen = rearrange(samp_gen_attrib_x, "bg c h w -> bg 1 c h w")  # bg,1,c,h,w
        samp_noises = extra["noised1"] - xgen  # bg,ng,c,h,w
        samp_sigma = extra["t_steps"][0][:-1]  # ng
        samp_weight = self.get_noise_weight(rearrange(samp_sigma, "ng -> ng 1 1 1"))

        # Loop samples
        all_idx = None
        loss_t = []
        loss_u = []
        for i in range(len(samp_gen_attrib_x)):
            print(f"Sample {i+1}/{len(samp_gen_attrib_x)}")
            # Inference (original model)
            noiseinfo = (samp_noises[i], samp_sigma, samp_weight)
            model = deepcopy(self.model.module).to(self.device)
            tmp, losses, _ = self.compute_inference_losses(
                model, dl_inference, noiseinfo=noiseinfo
            )
            if all_idx is None:
                all_idx = tmp.clone()
            loss_t.append(losses)
            # Prepare
            model.train()
            for name, pars in model.named_parameters():
                pars.requires_grad = not self.is_frozen_param(name)
            optim = pytorch_utils.get_optimizer(self.conf.training.optim, model)
            optim = self.fabric.setup_optimizers(optim)
            ax = repeat(samp_gen_attrib_x[i], "c h w -> b c h w", b=self.batch_size)
            ay = repeat(samp_gen_attrib_y[i], "d -> b d", b=self.batch_size)
            # Unlearn
            for step, batch in enumerate(self.progbar(dl_unlearn, desc="Unlearn")):
                _, x, y = batch[:3]
                n, s, w = self.get_noise_info(x.size())
                xhat = self.get_model_pred(model, x, n, s, y)
                ahat = self.get_model_pred(model, ax, n, s, ay)
                lx = self.get_model_loss(x, xhat, w=w)
                la = self.get_model_loss(ax, ahat, w=w)
                loss = lx - self.lamb * la
                optim.zero_grad(set_to_none=True)
                self.fabric.backward(loss)
                optim.step()
                if DEBUG_MODE:
                    print(f"    L = {lx.item():.3f} vs {la.item():.3f}")
                # Done?
                if (self.unlearn_thres is not None and la > self.unlearn_thres) or (
                    self.max_steps is not None and step + 1 >= self.max_steps
                ):
                    break
            # Inference (unlearned model)
            _, losses, _ = self.compute_inference_losses(
                model, dl_inference, noiseinfo=noiseinfo
            )
            loss_u.append(losses)
        loss_t = torch.stack(loss_t, dim=0)  # Ng,Nt,Nn
        loss_u = torch.stack(loss_u, dim=0)  # Ng,Nt,Nn

        with torch.inference_mode():
            if DEBUG_MODE:
                print("Loss sizes =", loss_u.size(), loss_t.size())

            # Loss comparison
            vals = (loss_u - loss_t).mean(-1)

            # Sort and get correct indices
            ids = torch.argsort(vals, dim=-1, descending=True)
            ids = ids[:, :top_k_attrib]
            ret_idx = []
            for i in range(len(ids)):
                ret_idx.append(all_idx[ids[i]])
            ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx

    @torch.inference_mode()
    def compute_inference_losses(self, model, dl, noiseinfo):
        noise, sigma, weight = noiseinfo
        model.eval()
        idxs = []
        losses = []
        num = 0
        for batch in self.progbar(dl, desc="Inference"):
            idx, x, y = batch[:3]
            bsz = len(x)
            x = repeat(x, "b c h w -> (n b) c h w", n=len(noise))
            y = repeat(y, "b d -> (n b) d", n=len(noise))
            n = repeat(noise, "n c h w -> (n b) c h w", b=bsz)
            s = repeat(sigma, "n -> (n b)", b=bsz)
            w = repeat(weight, "n 1 1 1 -> (n b) 1 1 1", b=bsz)
            xhat = self.get_model_pred(model, x, n, s, y, use_cfg=self.use_cfg)
            loss = self.get_model_loss(x, xhat, w=w, reduction="pixels")
            loss = rearrange(loss, "(n b)-> b n", b=bsz)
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
        weight = self.get_noise_weight(sigma)
        return noise, sigma.view(-1), weight

    def get_noise_weight(self, sigma):
        return (sigma**2 + self.model.sigma_data**2) / (
            sigma * self.model.sigma_data
        ) ** 2

    def get_model_pred(self, model, x, n, s, y, use_cfg=False):
        xhat = model(x + n, s, y=y)
        if use_cfg and self.cfg != 1:
            xhat = self.cfg * xhat + (1 - self.cfg) * model(x + n, s)
        return xhat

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
