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
        ngen1 = rearrange(extra["noised1"], "bg ng c h w -> bg ng 1 c h w")
        ngen2 = rearrange(extra["noised2"], "bg ng c h w -> bg ng 1 c h w")
        tsteps = extra["t_steps"][0, :-1]  # bg,ng+1 -> ng
        bg, ng = ngen1.size()[:2]

        # Select t interval
        tmin, tmax = (self.tinterval * (ng - 1)).long().tolist()
        tmax += 1 if tmax == tmin else 0
        t = torch.arange(tmin, tmax, self.tdown)
        ngen1 = ngen1[:, t]
        ngen2 = ngen2[:, t]
        tsteps1 = tsteps[t]
        tsteps2 = tsteps[t + 1]
        ng = len(t)

        # Helper function
        def cosine_similarity(x, y, dim=-1):
            x = torch.nn.functional.normalize(x, dim=dim)
            y = torch.nn.functional.normalize(y, dim=dim)
            return (x * y).sum(dim=dim)

        # Heun step
        def heun_pred(noised1, tstep1, noised2, tstep2, cond):
            # Weights
            A = 1 / tstep1 + (tstep2 - tstep1) / (tstep1 * tstep2)
            B = 1 / tstep2
            # Predictions
            pred1c = self.model(noised1, tstep1, y=cond)
            pred1u = self.model(noised1, tstep1)
            pred2c = self.model(noised2, tstep2, y=cond)
            pred2u = self.model(noised2, tstep2)
            # Weighting
            return pred1c, pred1u, pred2c, pred2u, A, B

        # pgen
        ngen1_ = rearrange(ngen1, "bg ng 1 c h w -> (bg ng) c h w")
        ngen2_ = rearrange(ngen2, "bg ng 1 c h w -> (bg ng) c h w")
        ygen = repeat(ygen, "bg d -> (bg ng) d", ng=ng)
        tstep1 = repeat(tsteps1, "ng -> (bg ng)", bg=bg)
        tstep2 = repeat(tsteps2, "ng -> (bg ng)", bg=bg)
        pgen1c, pgen1u, pgen2c, pgen2u, _, _ = heun_pred(
            ngen1_, tstep1, ngen2_, tstep2, ygen
        )
        pgen1c = rearrange(pgen1c, "(bg ng) c h w -> bg ng 1 c h w", bg=bg)
        pgen1u = rearrange(pgen1u, "(bg ng) c h w -> bg ng 1 c h w", bg=bg)
        pgen2c = rearrange(pgen2c, "(bg ng) c h w -> bg ng 1 c h w", bg=bg)
        pgen2u = rearrange(pgen2u, "(bg ng) c h w -> bg ng 1 c h w", bg=bg)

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
                xtra = rearrange(xtrain, "bt c h w -> 1 bt c h w")
                ytra = repeat(ytrain, "bt d -> (ng bt) d", ng=ng)
                tstep1 = repeat(tsteps1, "ng -> (ng bt)", bt=bt)
                tstep2 = repeat(tsteps2, "ng -> (ng bt)", bt=bt)
                # Get predictions
                ntra1 = ngen1[i] + self.w * (xtra - xgen[i])
                ntra2 = ngen2[i] + self.w * (xtra - xgen[i])
                ntra1 = rearrange(ntra1, "ng bt c h w -> (ng bt) c h w")
                ntra2 = rearrange(ntra2, "ng bt c h w -> (ng bt) c h w")
                ptra1c, ptra1u, ptra2c, ptra2u, hw1, hw2 = heun_pred(
                    ntra1, tstep1, ntra2, tstep2, ytra
                )
                ptra1c = rearrange(ptra1c, "(ng bt) c h w -> ng bt c h w", bt=bt)
                ptra1u = rearrange(ptra1u, "(ng bt) c h w -> ng bt c h w", bt=bt)
                ptra2c = rearrange(ptra2c, "(ng bt) c h w -> ng bt c h w", bt=bt)
                ptra2u = rearrange(ptra2u, "(ng bt) c h w -> ng bt c h w", bt=bt)
                hw1 = rearrange(hw1, "(ng bt) -> ng bt", bt=bt)
                hw2 = rearrange(hw2, "(ng bt) -> ng bt", bt=bt)
                # Similarity
                sim1c = cosine_similarity(pgen1c[i], ptra1c, dim=(-1, -2, -3))
                sim1u = cosine_similarity(pgen1u[i], ptra1u, dim=(-1, -2, -3))
                sim2c = cosine_similarity(pgen2c[i], ptra2c, dim=(-1, -2, -3))
                sim2u = cosine_similarity(pgen2u[i], ptra2u, dim=(-1, -2, -3))
                sim1 = self.cfg * sim1c + (1 - self.cfg) * sim1u
                sim2 = self.cfg * sim2c + (1 - self.cfg) * sim2u
                sim = (hw1 * sim1 + hw2 * sim2) / (hw1 + hw2)
                # print()
                # print(sim[:, 10:20])
                # input()
                sim = sim.mean(0)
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
