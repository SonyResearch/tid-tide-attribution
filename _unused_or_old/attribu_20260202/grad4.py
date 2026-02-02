import sys, os
import torch
from einops import rearrange, repeat

from utils import print_utils
from lib import tensor_ops as tops
from lib import runningstats

torch.set_printoptions(precision=3, edgeitems=4, linewidth=140)


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        tinterval=[0, 1],
        tdown=2,
        alphas=[1, 1],
        seed=45,
        eps=1e-7,
    ):
        assert tinterval[1] >= tinterval[0] and tinterval[0] >= 0 and tinterval[1] <= 1

        self.conf = conf
        self.cfg = self.conf.model.sampler.cfg
        self.fabric = fabric
        self.fabric.seed_everything(seed, workers=True)
        self.model = model
        self.model.train()
        for p in self.model.parameters():
            p.requires_grad = True
        self.method_path = method_path
        self.device = device
        self.tinterval = torch.FloatTensor(tinterval)
        self.tdown = tdown
        self.alpha_x, self.alpha_y = alphas
        self.eps = eps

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
        dl_train = torch.utils.data.DataLoader(
            dl_train.dataset,
            batch_size=1,
            shuffle=False,
            num_workers=8,
            prefetch_factor=4,
            drop_last=False,
        )
        dl_train = self.fabric.setup_dataloaders(dl_train)

        # Get items we need
        xgen = rearrange(samp_gen_attrib_x, "bg c h w -> bg c h w")  # bg,c,h,w
        ygen = samp_gen_attrib_y  # bg,d
        nxgen = extra["noised1"]  # bg,ng,c,h,w
        tsteps = extra["t_steps"][0][:-1]  # ng
        bg = len(xgen)
        ng = len(tsteps)

        # Select t interval
        if self.tdown is not None:
            tsteps = tsteps[:: self.tdown]
        tmin, tmax = (self.tinterval * (len(tsteps) - 1)).long().tolist()
        tmax += 1 if tmax == tmin else 0
        nxgen = nxgen[:, tmin:tmax]
        tsteps1 = tsteps[tmin:tmax]
        tsteps2 = tsteps[tmin + 1 : tmax + 1]
        ng = len(tsteps1)

        # Get gradient stats
        gradsigma = 0
        count = 0
        for batch in self.progbar(dl_train, desc="Stats"):
            idx, xtra, ytra = batch[:3]
            t = repeat(tsteps1, "ng -> ng 1 1 1", ng=ng)
            noised = xtra + t * torch.randn_like(xtra)
            cond = repeat(ytra, "1 d -> ng d", ng=ng)
            xhat = repeat(xtra, "1 c h w -> ng c h w", ng=ng)
            gradt = self.collect_gradients(noised, tsteps1, tsteps2, cond, xhat)
            with torch.inference_mode():
                gradsigma += gradt.pow(2)
                count += 1
                # if count >= 500:
                #     break
        with torch.inference_mode():
            gradsigma = (gradsigma / (count - 1)).sqrt()
            mask = gradsigma > self.eps
            gradsigma = gradsigma[mask] + self.eps
            print(
                f"Discarding {100*(1-mask.float()).sum()/len(mask):.1f}% of the dimensions"
            )

        # Compare gradients
        ret_idx = []
        for i in range(bg):
            ii = [i]  # trick to keep the dim
            desc = f"Sample {i+1:2d}/{bg:2d}"
            noised = nxgen[i]
            cond = repeat(ygen[i], "d -> ng d", ng=ng)
            xhat = repeat(xgen[i], "c h w -> ng c h w", ng=ng)
            gradg = self.collect_gradients(noised, tsteps1, tsteps2, cond, xhat)
            with torch.inference_mode():
                gradg = gradg[mask] / gradsigma
            # Loop training data
            all_idx = []
            all_sim = []
            for batch in self.progbar(dl_train, desc=desc):
                idx, xtra, ytra = batch[:3]
                noised = nxgen[i] + self.alpha_x * (xtra - xgen[ii])
                cond = ygen[i] + self.alpha_y * (ytra[0] - ygen[i])
                cond = repeat(cond, "d -> ng d", ng=ng)
                xhat = repeat(xgen[i], "c h w -> ng c h w", ng=ng)
                gradt = self.collect_gradients(noised, tsteps1, tsteps2, cond, xhat)
                with torch.inference_mode():
                    gradt = gradt[mask] / gradsigma
                    sim = tops.cosine_similarity(gradg, gradt, dim=0, keepdim=True)
                    all_idx.append(idx)
                    all_sim.append(sim)
                    # if len(all_sim) >= 100:
                    #     break
            all_idx = torch.cat(all_idx, dim=0)
            all_sim = torch.cat(all_sim, dim=0)
            # Collect indices
            isort = all_sim.argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort].cpu())
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx

    def collect_gradients(self, nx, t1, t2, y, x):
        xhat = self.heun_pred(nx, t1, t2, y)
        loss = (x - xhat).pow(2).mean()
        self.model.zero_grad()
        self.fabric.backward(loss)
        grads = []
        for p in self.model.parameters():
            grads.append(p.grad.flatten())
        grads = torch.cat(grads, dim=0)
        return grads

    def heun_pred(self, noised1, tstep1, tstep2, cond):
        # Prepare
        tstep1_ = rearrange(tstep1, "k -> k 1 1 1")
        tstep2_ = rearrange(tstep2, "k -> k 1 1 1")
        tdelta_ = tstep2_ - tstep1_
        A = 1 / tstep1_ + tdelta_ / (tstep1_ * tstep2_)
        B = 1 / tstep2_
        # Predictions
        pred1 = self.cfg * self.model(noised1, tstep1, y=cond) + (
            1 - self.cfg
        ) * self.model(noised1, tstep1)
        noised2 = noised1 + tdelta_ * (noised1 - pred1) / tstep1_
        pred2 = self.cfg * self.model(noised2, tstep2, y=cond) + (
            1 - self.cfg
        ) * self.model(noised2, tstep2)
        # Weighting
        return (A * pred1 + B * pred2) / (A + B)
