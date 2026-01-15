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
        batch_size=64,
        num_loss_samples=50,
        num_updates=50,
        lamb=0.2,
        loss_thres=0.8,
        lr=1e-5,
        seed=45,
        eps=0.001,
    ):
        self.conf = conf
        self.fabric = fabric
        self.fabric.seed_everything(seed, workers=True)
        self.model = model
        self.method_path = method_path
        self.device = device

        self.batch_size = batch_size
        self.num_loss_samples = num_loss_samples
        self.num_updates = num_updates
        self.lamb = lamb
        self.loss_thres = loss_thres
        self.conf.training.optim.lr = lr
        self.eps = eps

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
        batch_size_inf = (16 * 2 * self.batch_size) // self.num_loss_samples
        dl_inference = torch.utils.data.DataLoader(
            dl_train.dataset,
            batch_size=batch_size_inf,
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

        # Compute traindata losses
        print("Original losses")
        all_idx, loss_t, noiseinfo = self.compute_losses_for_trainset(
            self.model, dl_inference, batch_size_inf
        )
        loss_t = loss_t.unsqueeze(0)

        # Loop samples
        loss_u = []
        for i in range(len(samp_gen_attrib_x)):
            print(f"Sample {i+1}/{len(samp_gen_attrib_x)}")
            model = deepcopy(self.model.module).to(self.device)
            model.train()
            for p in model.parameters():
                p.requires_grad = True
            optim = pytorch_utils.get_optimizer(self.conf.training.optim, model)
            optim = self.fabric.setup_optimizers(optim)
            ax = repeat(samp_gen_attrib_x[i], "c h w -> b c h w", b=self.batch_size)
            ay = repeat(samp_gen_attrib_y[i], "d -> b d", b=self.batch_size)
            # Unlearn
            num_updates = 0
            for batch in self.progbar(dl_unlearn, desc="Unlearn"):
                _, x, y = batch[:3]
                n, s, w = self.get_noise_info(x.size())
                xhat = self.get_model_pred(model, x, n, s, y)
                ahat = self.get_model_pred(model, ax, n, s, ay)
                lx = (w * (xhat - x).pow(2)).mean()
                la = (w * (ahat - ax).pow(2)).mean()
                loss = lx - self.lamb * la
                optim.zero_grad(set_to_none=True)
                self.fabric.backward(loss)
                optim.step()
                if DEBUG_MODE:
                    print(f"{lx.item():.3f} vs {la.item():.3f}")
                # Done?
                num_updates += 1
                if num_updates >= self.num_updates or la > self.loss_thres:
                    break
            # Losses
            _, loss, _ = self.compute_losses_for_trainset(
                model, dl_inference, batch_size_inf, noiseinfo=noiseinfo
            )
            loss_u.append(loss)
        loss_u = torch.stack(loss_u, dim=0)

        # Get final
        vals = (loss_u - loss_t) / (loss_t + self.eps)
        with torch.inference_mode():
            # Sort and get correct indices
            ids = torch.argsort(vals, dim=-1, descending=True)
            ids = ids[:, :top_k_attrib]
            ret_idx = []
            for i in range(len(ids)):
                ret_idx.append(all_idx[ids[i]])
            ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx

    @torch.inference_mode()
    def compute_losses_for_trainset(self, model, dl, bsz, noiseinfo=None):
        if noiseinfo == None:
            for batch in dl:
                idx, x, y = batch[:3]
                break
            noiseinfo = self.get_noise_info(
                [self.num_loss_samples] + list(x.size()[1:])
            )
        noise, sigma, weight = noiseinfo
        model.eval()
        idxs = []
        losses = []
        num = 0
        for batch in self.progbar(dl, desc="Losses"):
            idx, x, y = batch[:3]
            x = repeat(x, "b c h w -> (n b) c h w", n=self.num_loss_samples)
            y = repeat(y, "b d -> (n b) d", n=self.num_loss_samples)
            n = repeat(noise, "n c h w -> (n b) c h w", b=bsz)
            s = repeat(sigma, "n -> (n b)", b=bsz)
            w = repeat(weight, "n 1 1 1 -> (n b) 1 1 1", b=bsz)
            xhat = self.get_model_pred(model, x, n, s, y)
            loss = w * (xhat - x).pow(2)
            loss = rearrange(loss, "(n b) c h w -> n b c h w", b=bsz)
            loss = loss.mean((0, 2, 3, 4))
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
        return self.cfg * model(x + n, s, y=y) + (1 - self.cfg) * model(x + n, s)
