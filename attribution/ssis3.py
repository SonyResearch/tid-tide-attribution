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
        num_noises=100,
        lamb=0.05,
        max_steps=None,
        unlearn_thres=1,
        lr_factor=10,
        frozen_params=[
            "encoder.",
            "decoder.",
            "unpatchify.",
            "last.",
            "embedder.",
            ".adapter.",
            # ".attention.qkv",
            # ".attention.proj",
            # ".mlp.",
            # ".bias",
        ],
        use_cfg=False,
        mixup=0.2,
        t_sched=0.7,
        t_weight=None,
        eps=1e-3,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device

        self.batch_size = batch_size
        self.num_noises = num_noises
        self.lamb = lamb
        self.max_steps = max_steps
        self.unlearn_thres = unlearn_thres
        self.conf.training.optim.lr /= lr_factor
        self.frozen_params = frozen_params
        self.use_cfg = use_cfg
        self.mixup = mixup
        self.t_sched = t_sched
        self.t_weight = t_weight
        self.eps = eps

        assert not (self.unlearn_thres is None and self.max_steps is None)

        if self.use_cfg:
            self.cfg = self.model.sampler.cfg
        self.model = self.model.cpu()
        self.fabric.seed_everything(seed, workers=True)

        self.progbar = lambda it, desc=None: print_utils.myprogbar(
            it, desc=desc, leave=True, doit=self.fabric.is_global_zero
        )

        if DEBUG_PARAM_NAMES:
            for name, pars in self.model.module.named_parameters():
                print(name)
            sys.exit()

    ###########################################################################

    def run(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        extra,
        top_k_attrib,
    ):
        if DEBUG_MODE:
            print("\n!!!!! DEBUG MODE !!!!!\n")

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
        dl_inference, dl_unlearn = self.fabric.setup_dataloaders(
            dl_inference, dl_unlearn
        )

        # Estimate min dist
        x_pre = None
        dists = []
        for batch in self.progbar(dl_unlearn, desc="Estimate dists"):
            x = batch[1]
            if x_pre is not None:
                d = (
                    (
                        rearrange(x, "b c h w -> 1 b (c h w)")
                        - rearrange(x_pre, "b c h w -> b 1 (c h w)")
                    )
                    .pow(2)
                    .sum(-1)
                    .sqrt()
                )
                dists.append(d.flatten())
            x_pre = x.clone()
        dists = torch.cat(dists, dim=0)
        dim = rearrange(x_pre, "b c h w -> b (c h w)").size(-1)
        print(f"[min={dists.min():.3f}, avg={dists.mean():.3f}, max={dists.max():.3f}]")
        self.mixup *= dists.min() / (dim**0.5)

        # Inference (original model)
        print("Original losses")
        model = deepcopy(self.model.module).to(self.device)
        all_idx, loss_t, noiseinfo = self.compute_inference_losses(model, dl_inference)
        loss_t = loss_t.unsqueeze(0)  # 1,Nt,Nn

        # Loop samples
        loss_u = []
        for i in range(len(samp_gen_attrib_x)):
            print(f"Sample {i+1}/{len(samp_gen_attrib_x)}")
            # Prepare
            xgen = repeat(samp_gen_attrib_x[i], "c h w -> b c h w", b=self.batch_size)
            ygen = repeat(samp_gen_attrib_y[i], "d -> b d", b=self.batch_size)
            # Unlearn
            model = deepcopy(self.model.module).to(self.device)
            model = self.compute_unlearning(model, dl_unlearn, xgen, ygen)
            # Inference (unlearned model)
            _, losses, _ = self.compute_inference_losses(
                model, dl_inference, noiseinfo=noiseinfo
            )
            loss_u.append(losses)
            if DEBUG_MODE and i + 1 >= 3:
                break
        loss_u = torch.stack(loss_u, dim=0)  # Ng,Nt,Nn

        # Finalize
        if DEBUG_MODE:
            print("Loss sizes =", loss_u.size(), loss_t.size())
        with torch.inference_mode():

            # Loss comparison
            score = (loss_u - loss_t) / (loss_t + self.eps)

            # Score weight & aggregate
            _, sigma, _ = noiseinfo
            score *= self.get_score_weight(sigma)
            score = score.mean(-1)  # Ng,Nt

            # Sort and get correct indices
            ids = torch.argsort(score, dim=-1, descending=True)
            ids = ids[:, :top_k_attrib]
            ret_idx = []
            for i in range(len(ids)):
                ret_idx.append(all_idx[ids[i]])
            ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx

    ###########################################################################

    @torch.inference_mode()
    def compute_inference_losses(self, model, dl, noiseinfo=None):
        # Need noiseinfo?
        if noiseinfo == None:
            for batch in dl:
                idx, x, y = batch[:3]
                break
            noiseinfo = self.get_noise_info([self.num_noises] + list(x.size()[1:]))
        # Prepare
        model.eval()
        noise, sigma, weight = noiseinfo
        # Loop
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
            xhat = self.get_model_pred(model, x, n, s, y, use_cfg=self.use_cfg)
            loss = self.get_model_loss(x, xhat, w=w, reduction="pixels")
            loss = rearrange(loss, "(n b)-> b n", b=bsz)
            idxs.append(idx)
            losses.append(loss)
            num += len(loss)
            if DEBUG_MODE and num >= 128:
                break
        idxs = torch.cat(idxs, dim=0)
        losses = torch.cat(losses, dim=0)
        return idxs, losses, noiseinfo

    def compute_unlearning(self, model, dl, xgen, ygen):
        # Prepare
        model.train()
        optim = pytorch_utils.get_optimizer(self.conf.training.optim, model)
        optim = self.fabric.setup_optimizers(optim)
        for name, pars in model.named_parameters():
            pars.requires_grad = not self.is_frozen_param(name)
        # Loop
        epoch = 0
        step = 0
        while True:
            for batch in self.progbar(dl, desc=f"Unlearn {epoch+1:d}"):
                # Prepare
                xr, yr, ar = batch[1], batch[2], None
                xf, yf, af = xgen.clone(), ygen.clone(), None
                if self.mixup > 0:
                    with torch.inference_mode():
                        u = torch.nn.functional.normalize(xr - xf)
                        n = torch.randn(len(xf), 1, 1, 1, device=xf.device)
                        xf += self.mixup * n.abs() * u
                    xf = xf.clone()
                # Predict
                n, s, w = self.get_noise_info(xr.size(), training=True)
                xrhat = self.get_model_pred(model, xr, n, s, yr, a=ar)
                xfhat = self.get_model_pred(model, xf, n, s, yf, a=af)
                lr = self.get_model_loss(xr, xrhat, w=w)
                lf = self.get_model_loss(xf, xfhat, w=w)
                # Step
                loss = lr - self.lamb * lf
                optim.zero_grad(set_to_none=True)
                self.fabric.backward(loss)
                optim.step()
                step += 1
                if DEBUG_MODE:
                    print(f"    L = {lr.item():.3f} vs {lf.item():.3f}")
                # Done?
                if (self.unlearn_thres is not None and lf > self.unlearn_thres) or (
                    self.max_steps is not None and step >= self.max_steps
                ):
                    return model
            epoch += 1

    ###########################################################################

    def get_noise_info(self, size, training=False):
        if training or self.t_sched is None:
            s = torch.randn([size[0], 1, 1, 1], device=self.device)
            sigma = (self.model.sigma_P_std * s + self.model.sigma_P_mean).exp()
        else:
            num = int(size[0] / self.t_sched)
            s = torch.arange(num, device=self.fabric.device)
            s = rearrange(s, "n -> n 1 1 1")
            sigma_min = self.conf.model.sampler.sigma_min
            sigma_max = self.conf.model.sampler.sigma_max
            rho = self.conf.model.sampler.rho
            sigma = (
                sigma_max ** (1 / rho)
                + s / (num - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
            ) ** rho
            sigma = sigma[: size[0]]
        noise = sigma * torch.randn(size, device=self.device)
        weight = (sigma**2 + self.model.sigma_data**2) / (
            sigma * self.model.sigma_data
        ) ** 2
        return noise, sigma.view(-1), weight

    def get_model_pred(self, model, x, n, s, y, a=None, use_cfg=False):
        xhat = model(x + n, s, y=y, a=a)
        if use_cfg and self.cfg != 1:
            xhat = self.cfg * xhat + (1 - self.cfg) * model(x + n, s, a=a)
        return xhat

    def get_model_loss(self, x, xhat, w=None, reduction="mean"):
        if w == None:
            w = 1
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

    def get_score_weight(self, sigma):
        if self.t_weight is None:
            weight = torch.ones_like(sigma)
        elif self.t_weight == "sqrt":
            weight = sigma.sqrt()
        elif self.t_weight == "linear":
            weight = sigma
        else:
            raise NotImplementedError
        return rearrange(weight, "n -> 1 1 n")

    def is_frozen_param(self, name):
        for txt in self.frozen_params:
            if txt in name:
                return True
        return False

    ###########################################################################
