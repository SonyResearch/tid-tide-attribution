import sys, os
import torch
from einops import rearrange, repeat
from copy import deepcopy

from lib import augment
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
        use_aug=False,
        force_same_noise_train=False,
        force_same_noise_infer=True,
        t_sched=0.7,
        use_loss_ratio=True,
        eps=1e-3,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device

        self.batch_size = batch_size
        self.lamb = lamb
        self.max_steps = max_steps
        self.unlearn_thres = unlearn_thres
        self.conf.training.optim.lr /= lr_factor
        self.frozen_params = frozen_params
        self.use_cfg = use_cfg
        self.use_aug = use_aug
        self.force_same_noise_train = force_same_noise_train
        self.force_same_noise_infer = force_same_noise_infer
        self.t_sched = t_sched
        self.use_loss_ratio = use_loss_ratio
        self.eps = eps

        assert not (self.unlearn_thres is None and self.max_steps is None)

        if self.use_cfg:
            self.cfg = self.model.sampler.cfg
        if self.use_aug:
            self.augment = augment.Augmentations(self.conf.augmentation)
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
        mx = int(self.t_sched * len(samp_sigma))
        samp_noises = samp_noises[:, :mx]
        samp_sigma = samp_sigma[:mx]
        samp_weight = samp_weight[:mx]

        # Loop samples
        all_idx = None
        loss_t = []
        loss_u = []
        for i in range(len(samp_gen_attrib_x)):
            print(f"Sample {i+1}/{len(samp_gen_attrib_x)}")
            # Inference (original model)
            model = deepcopy(self.model.module).to(self.device)
            noiseinfo = samp_noises[i], samp_sigma, samp_weight
            idx, losses, _ = self.compute_inference_losses(
                model, dl_inference, noiseinfo=noiseinfo
            )
            if all_idx is None:
                all_idx = idx.clone()
            loss_t.append(losses)
            # Unlearn
            model = deepcopy(self.model.module).to(self.device)
            xgen = repeat(samp_gen_attrib_x[i], "c h w -> b c h w", b=self.batch_size)
            ygen = repeat(samp_gen_attrib_y[i], "d -> b d", b=self.batch_size)
            model = self.compute_unlearning(model, dl_unlearn, xgen, ygen)
            # Inference (unlearned model)
            _, losses, _ = self.compute_inference_losses(
                model, dl_inference, noiseinfo=noiseinfo
            )
            loss_u.append(losses)
            if DEBUG_MODE and i + 1 >= 3:
                break
        loss_t = torch.stack(loss_t, dim=0)  # Ng,Nt,Nn
        loss_u = torch.stack(loss_u, dim=0)  # Ng,Nt,Nn
        if DEBUG_MODE:
            print("Loss sizes =", loss_u.size(), loss_t.size())
            print(loss_t[0])
            print(loss_u[0])

        # Finalize
        with torch.inference_mode():

            # Loss comparison
            if self.use_loss_ratio:
                mu = loss_t.mean(1, keepdim=True).clamp(min=1e-6)
                scores = (loss_u - loss_t) / (loss_t + self.eps * mu)
            else:
                scores = loss_u - loss_t
            if self.force_same_noise_infer:
                scores = scores.mean(-1)  # Ng,Nt

            # Save (for further inspection)
            fn = os.path.join(self.method_path, "attrib-allidx_scores.pt")
            torch.save([all_idx.cpu(), scores.cpu()], fn)

            # Sort and get correct indices
            ids = torch.argsort(scores, dim=-1, descending=True)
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
            x = repeat(x, "b c h w -> (n b) c h w", n=len(noise))
            y = repeat(y, "b d -> (n b) d", n=len(noise))
            if self.force_same_noise_infer:
                n = repeat(noise, "n c h w -> (n b) c h w", b=bsz)
                s = repeat(sigma, "n -> (n b)", b=bsz)
                w = repeat(weight, "n 1 1 1 -> (n b) 1 1 1", b=bsz)
            else:
                n, s, w = self.get_noise_info(x.size())
            xhat = self.get_model_pred(model, x, n, s, y, use_cfg=self.use_cfg)
            loss = self.get_model_loss(x, xhat, w=w, reduction="pixels")
            loss = rearrange(loss, "(n b) -> b n", b=bsz)
            if not self.force_same_noise_infer:
                loss = loss.mean(-1)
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
                if self.use_aug:
                    """
                    with torch.inference_mode():
                        xr, ar = self.augment(xr)
                        xf, af = self.augment(xf)
                    xr, ar = xr.clone(), ar.clone()
                    xf, af = xf.clone(), af.clone()
                    """
                    with torch.inference_mode():
                        xf, _ = self.augment(xf)
                    xf = xf.clone()
                    # """
                # Predict
                nr, sr, wr = self.get_noise_info(xr.size(), training=True)
                if self.force_same_noise_train:
                    nf, sf, wf = nr, sr, wr
                else:
                    nf, sf, wf = self.get_noise_info(xf.size(), training=True)
                xrhat = self.get_model_pred(model, xr, nr, sr, yr, a=ar)
                xfhat = self.get_model_pred(model, xf, nf, sf, yf, a=af)
                lr = self.get_model_loss(xr, xrhat, w=wr)
                lf = self.get_model_loss(xf, xfhat, w=wf)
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
        weight = self.get_noise_weight(sigma)
        return noise, sigma.view(-1), weight

    def get_noise_weight(self, sigma):
        return (sigma**2 + self.model.sigma_data**2) / (
            sigma * self.model.sigma_data
        ) ** 2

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

    def is_frozen_param(self, name):
        for txt in self.frozen_params:
            if txt in name:
                return True
        return False

    ###########################################################################
