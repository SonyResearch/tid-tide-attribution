import sys, os
import torch
from einops import rearrange, repeat

from utils import print_utils
from lib import tensor_ops as tops

torch.set_printoptions(precision=3, edgeitems=4, linewidth=140)


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        tinterval=[0.1, 0.2],
        tdown=None,
        w=1,
        eps=1e-9,
    ):
        assert tinterval[1] >= tinterval[0] and tinterval[0] >= 0 and tinterval[1] <= 1

        self.conf = conf
        self.cfg = self.conf.model.sampler.cfg
        self.fabric = fabric
        self.model = model
        self.model.eval()
        self.method_path = method_path
        self.device = device
        self.tinterval = torch.FloatTensor(tinterval)
        self.tdown = 1 if tdown is None else max(1, int(tdown))
        self.w = w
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
            return A * pred1 + B * pred2

        # pgen
        ngen = rearrange(ngen1, "bg ng 1 c h w -> (bg ng) c h w")
        ygen = repeat(ygen, "bg d -> (bg ng) d", ng=ng)
        tstep1 = repeat(tsteps1, "ng -> (bg ng)", bg=bg)
        tstep2 = repeat(tsteps2, "ng -> (bg ng)", bg=bg)
        pgen = heun_pred(ngen, tstep1, tstep2, ygen)
        pgen = rearrange(pgen, "(bg ng) c h w -> bg ng 1 c h w", bg=bg)

        # Loop generated samples
        print("Loop...")
        for i in range(bg):
            # Loop training data
            dmax = -1
            xmax = None
            for batch in self.progbar(dl_train, desc="Loop 1"):
                idx, xtrain, ytrain = batch[:3]
                xtra = rearrange(xtrain, "bt c h w -> 1 bt c h w")
                dist = (pgen[i] - xtra).pow(2).sum((-1, -2, -3))  # ng,bt
                dist = dist.mean(0)  # bt
                d, k = dist.max(0)
                if d > dmax:
                    dmax = d
                    xmax = xtrain[k]
            xmax = rearrange(xmax, "c h w -> 1 c h w")
            # Loop again
            all_idx = []
            all_dist = []
            for batch in self.progbar(dl_train, desc="Loop 2"):
                idx, xtrain, ytrain = batch[:3]
                dist = (xmax - xtrain).pow(2).sum((-1, -2, -3))
                # Append bt
                all_idx.append(idx)
                all_dist.append(dist)
            all_idx = torch.cat(all_idx, dim=0)  # bt
            all_dist = torch.cat(all_dist, dim=0)  # bt
            # Collect indices
            isort = all_dist.argsort(descending=False)
            ret_idx = all_idx[isort].cpu()
            break
        ret_idx = ret_idx[: top_k_attrib * len(xgen)].view(len(xgen), top_k_attrib)
        return ret_idx
