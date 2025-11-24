import sys, os
import torch
from einops import rearrange, repeat

from utils import print_utils

# from lib import tensor_ops as tops

torch.set_printoptions(precision=3, edgeitems=4, linewidth=140)


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        tinterval=[0, 0.5],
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
        # ygen = rearrange(samp_gen_attrib_y, "bg d -> bg 1 1 d")
        ngen1 = rearrange(extra["noised1"], "bg ng c h w -> bg 1 ng c h w")
        ngen2 = rearrange(extra["noised2"], "bg ng c h w -> bg 1 ng c h w")
        tsteps = extra["t_steps"][0, :-1]  # bg,ng+1 -> ng
        bg = len(xgen)
        ng = len(tsteps)

        # Select t interval
        tmin, tmax = (self.tinterval * (ng - 1)).long().tolist()
        tmax += 1 if tmax == tmin else 0
        t = torch.arange(tmin, tmax, self.tdown)
        ngen1 = ngen1[:, :, t]
        ngen2 = ngen2[:, :, t]
        tsteps1 = tsteps[t]
        tsteps2 = tsteps[t + 1]
        ng = len(t)

        # Helper function
        def cosine_similarity(x, y, dim=-1):
            x = torch.nn.functional.normalize(x, dim=dim)
            y = torch.nn.functional.normalize(y, dim=dim)
            return (x * y).sum(dim=dim)

        # Heun step
        def heun_pred(noise1, noise2, bias, tstep1, tstep2, cond):
            # Prepare
            tstep1_ = rearrange(tstep1, "bg ng -> bg ng 1 1 1")
            tstep2_ = rearrange(tstep2, "bg ng -> bg ng 1 1 1")
            tdelta_ = tstep2_ - tstep1_
            A = 1 / tstep1_ + tdelta_ / (tstep1_ * tstep2_)
            A = (tstep1_[:, -1:] / tstep2_) * (tdelta_ / 2) * A
            B = 1 / tstep2_
            B = (tstep1_[:, -1:] / tstep2_) * (tdelta_ / 2) * B
            # Predictions
            n1 = rearrange(noise1, "bg ng c h w -> (bg ng) c h w")
            n2 = rearrange(noise2, "bg ng c h w -> (bg ng) c h w")
            b = rearrange(bias, "bg ng c h w -> (bg ng) c h w")
            t1 = rearrange(tstep1, "bg ng -> (bg ng)")
            t2 = rearrange(tstep2, "bg ng -> (bg ng)")
            c = rearrange(cond, "bg ng d -> (bg ng) d")
            p1 = self.cfg * self.model(n1 + b, t1, y=c)
            if self.cfg != 1:
                p1 += (1 - self.cfg) * self.model(n1 + b, t1)
            p2 = self.cfg * self.model(n2 + b, t2, y=c)
            if self.cfg != 1:
                p2 += (1 - self.cfg) * self.model(n2 + b, t2)
            p1 = rearrange(p1, "(bg ng) c h w -> bg ng c h w", ng=ng)
            p2 = rearrange(p2, "(bg ng) c h w -> bg ng c h w", ng=ng)
            # Formula
            x = -(A * p1).sum(1) - (B * p2).sum(1)
            return x

        # pgen
        n1 = rearrange(ngen1, "bg 1 ng c h w -> bg ng c h w")
        n2 = rearrange(ngen2, "bg 1 ng c h w -> bg ng c h w")
        ygen = repeat(ygen, "bg d -> bg ng d", ng=ng)
        tstep1 = repeat(tsteps1, "ng -> bg ng", bg=bg)
        tstep2 = repeat(tsteps2, "ng -> bg ng", bg=bg)
        pgen = heun_pred(n1, n2, torch.zeros_like(n1), tstep1, tstep2, ygen)
        # print(cosine_similarity(pgen, xgen[:, 0, 0], dim=(-1, -2, -3)))
        pgen = rearrange(pgen, "bg c h w -> bg 1 c h w")

        # n = 80 * torch.randn_like(samp_gen_attrib_x)
        # y1 = torch.zeros_like(samp_gen_attrib_y)
        # y2 = torch.zeros_like(samp_gen_attrib_y)
        # y1[:, 1] = 1
        # y2[:, 7] = 1
        # t = torch.ones(len(n)) * 80
        # print(self.model(n, t, y=y1)[0] - self.model(n, t, y=None))
        # sys.exit()

        # Loop generated samples
        print("Loop...")
        ret_idx = []
        for i in range(bg):
            desc = f"Sample {i+1:2d}/{bg:2d}"
            # Loop training data
            all_idx = []
            all_sim = []
            for batch in self.progbar(dl_train, desc=desc):
                idx, xtrain, ytrain = batch[:3]
                bt = len(idx)
                xtra = repeat(xtrain, "bt c h w -> bt ng c h w", ng=ng)
                ytra = repeat(ytrain, "bt d -> bt ng d", ng=ng)  # * 0 + ygen[i]
                # ytra = torch.zeros_like(ytra)
                # ytra[:, :, 4] = 1
                tstep1 = repeat(tsteps1, "ng -> bt ng", bt=bt)
                tstep2 = repeat(tsteps2, "ng -> bt ng", bt=bt)
                # Get predictions
                ntra1 = repeat(ngen1[i], "1 ng c h w -> bt ng c h w", bt=bt)
                ntra2 = repeat(ngen2[i], "1 ng c h w -> bt ng c h w", bt=bt)
                ptra = heun_pred(
                    ntra1, ntra2, self.w * (xtra - xgen[i]), tstep1, tstep2, ytra
                )
                # Similarity
                sim = cosine_similarity(pgen[i], ptra, dim=(-1, -2, -3))
                # sim2 = cosine_similarity(pgen[i], xtrain, dim=(-1, -2, -3))
                # print()
                # print(sim)
                # print(sim2)
                # input()
                # Append bt
                all_idx.append(idx)
                all_sim.append(sim)
                # break
            all_idx = torch.cat(all_idx, dim=0)  # bt
            all_sim = torch.cat(all_sim, dim=0)  # bt
            # Collect indices
            isort = all_sim.argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort].cpu())
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
