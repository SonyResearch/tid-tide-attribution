import sys, os
import torch
from einops import rearrange, repeat

from utils import print_utils

# from lib import tensor_ops as tops

torch.set_printoptions(precision=3, edgeitems=4, linewidth=120)


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        gamma=4,
        tinterval=[0, 0.5],
        tdown=None,
        w=1,
        pc_var=0.15,
        seed=45,
        eps=1e-9,
    ):
        assert tinterval[1] >= tinterval[0] and tinterval[0] >= 0 and tinterval[1] <= 1

        self.conf = conf
        self.cfg = self.conf.model.sampler.cfg
        self.fabric = fabric
        self.fabric.seed_everything(seed)
        self.model = model
        self.model.eval()
        self.method_path = method_path
        self.device = device
        self.gamma = gamma
        self.tinterval = torch.FloatTensor(tinterval)
        self.tdown = 1 if tdown is None else max(1, int(tdown))
        self.w = w
        self.pc_var = pc_var
        self.eps = eps

        self.progbar = lambda it, desc=None: print_utils.myprogbar(
            it, desc=desc, leave=True, doit=self.fabric.is_global_zero
        )

    @torch.inference_mode()
    def run(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        extra,
        top_k_attrib,
    ):
        # Get items we need
        xgen = rearrange(samp_gen_attrib_x, "bg c h w -> bg 1 1 c h w")
        ygen = samp_gen_attrib_y
        ngen1 = rearrange(extra["noised1"], "bg ng c h w -> bg ng 1 c h w")
        tsteps = extra["t_steps"][0, :-1]  # bg,ng+1 -> ng
        bg, ng = ngen1.size()[:2]

        # Select t interval
        tmin, tmax = (self.tinterval * (ng - 1)).long().tolist()
        tmax += 1 if tmax == tmin else 0
        t = torch.arange(tmin, tmax, self.tdown)
        ngen1 = ngen1[:, t]
        tsteps1 = tsteps[t]
        tsteps2 = tsteps[t + 1]
        ng = len(t)

        # Heun step
        def heun_pred(noised1, tstep1, tstep2, cond):
            # Prepare
            tstep1_ = rearrange(tstep1, "k -> k 1 1 1")
            tstep2_ = rearrange(tstep2, "k -> k 1 1 1")
            tdelta_ = tstep2_ - tstep1_
            A = 1 / tstep1_ + tdelta_ / (tstep1_ * tstep2_)
            B = 1 / tstep2_
            # Predictions
            pred1 = self.cfg * self.model(noised1, tstep1, y=cond)
            if self.cfg != 1:
                pred1 += (1 - self.cfg) * self.model(noised1, tstep1)
            noised2 = noised1 + tdelta_ * (noised1 - pred1) / tstep1_
            pred2 = self.cfg * self.model(noised2, tstep2, y=cond)
            if self.cfg != 1:
                pred2 += (1 - self.cfg) * self.model(noised2, tstep2)
            # Weighting
            # return tdelta_ * (-A * pred1 - B * pred2)
            return -A * pred1 - B * pred2

        # pgen
        ngen = rearrange(ngen1, "bg ng 1 c h w -> (bg ng) c h w")
        ygen = repeat(ygen, "bg d -> (bg ng) d", ng=ng)
        tstep1 = repeat(tsteps1, "ng -> (bg ng)", bg=bg)
        tstep2 = repeat(tsteps2, "ng -> (bg ng)", bg=bg)
        pgen = heun_pred(ngen, tstep1, tstep2, ygen)
        pgen = rearrange(pgen, "(bg ng) c h w -> bg ng 1 c h w", bg=bg)

        # # Bootstrap typical variance
        # resvar = 0
        # count = 0
        # for batch in self.progbar(dl_train, desc="Variance"):
        #     # prepare
        #     _, xtrain, ytrain = batch[:3]
        #     bt = max(1, int(self.pc_var * len(xtrain)))
        #     ri1 = torch.randperm(len(xtrain))[:bt]
        #     ri2 = torch.randperm(len(xtrain))[:bt]
        #     noise = torch.randn_like(xtrain[:bt])
        #     noise = repeat(noise, "bt c h w -> (ng bt) c h w", ng=ng)
        #     noise *= repeat(tsteps1, "ng -> (ng bt) 1 1 1", bt=bt)
        #     tstep1 = repeat(tsteps1, "ng -> (ng bt)", bt=bt)
        #     tstep2 = repeat(tsteps2, "ng -> (ng bt)", bt=bt)
        #     # denoise
        #     diff = 0
        #     for ri, sig in [(ri1, 1), (ri2, -1)]:
        #         xtra = repeat(xtrain[ri], "bt c h w -> (ng bt) c h w", ng=ng)
        #         ytra = repeat(ytrain[ri], "bt d -> (ng bt) d", ng=ng)
        #         diff += sig * heun_pred(xtra + noise, tstep1, tstep2, ytra)
        #     diff = rearrange(diff, "(ng bt) c h w -> ng bt c h w", bt=bt)
        #     # residual & count
        #     resvar += diff.pow(2).sum(1, keepdim=True)
        #     count += diff.size(1)
        #     if count > 500:
        #         break
        # resvar /= count - 1

        # Loop generated samples
        print("Loop...")
        ret_idx = []
        for i in range(bg):
            desc = f"Sample {i+1:2d}/{bg:2d}"
            # Loop training data
            all_idx = []
            all_dist = []
            for batch in self.progbar(dl_train, desc=desc):
                idx, xtrain, ytrain = batch[:3]
                bt = len(idx)
                xtra = rearrange(xtrain, "bt c h w -> 1 bt c h w")
                ytra = repeat(ytrain, "bt d -> (ng bt) d", ng=ng)
                tstep1 = repeat(tsteps1, "ng -> (ng bt)", bt=bt)
                tstep2 = repeat(tsteps2, "ng -> (ng bt)", bt=bt)
                # Get predictions
                ntra = ngen1[i] + self.w * (xtra - xgen[i])
                ntra = rearrange(ntra, "ng bt c h w -> (ng bt) c h w")
                ptra = heun_pred(ntra, tstep1, tstep2, ytra)
                ptra = rearrange(ptra, "(ng bt) c h w -> ng bt c h w", bt=bt)
                # Difference
                # dist = (pgen[i] - ptra).pow(2) / (resvar + self.eps)
                # dist = dist.mean((-1, -2, -3))
                # dist = dist.mean(0)
                dist = (pgen[i] - ptra).pow(2).sum((-1, -2, -3))
                # print()
                # print(dist[:, 10:20])
                # input()
                # Append bt
                all_idx.append(idx)
                all_dist.append(dist)
                # break
            all_idx = torch.cat(all_idx, dim=0)  # bt
            all_dist = torch.cat(all_dist, dim=-1)  # ng,bt
            # Kernel and average
            all_dist /= all_dist.median(-1, keepdim=True).values + self.eps
            all_sim = (-self.gamma * all_dist).exp()
            all_sim = all_sim.mean(0)
            # Collect indices
            isort = all_sim.argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort].cpu())
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
