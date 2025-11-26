import sys, os
import torch
from einops import rearrange, repeat

from utils import print_utils, image_utils
from lib import tensor_ops as tops
from lib import image_metrics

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

        self.metric = image_metrics.ImageMetrics(
            which="dino", device=self.fabric.device
        )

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
        def model_prediction(noised1, tstep1, tstep2, cond, heun_weight=True):
            # Predictions - 1
            pred1 = self.cfg * self.model(noised1, tstep1, y=cond)
            if self.cfg != 1:
                pred1 += (1 - self.cfg) * self.model(noised1, tstep1)
            if not heun_weight:
                return pred1
            # Predictions -2
            tstep1_ = rearrange(tstep1, "k -> k 1 1 1")
            tstep2_ = rearrange(tstep2, "k -> k 1 1 1")
            tdelta_ = tstep2_ - tstep1_
            noised2 = noised1 + tdelta_ * (noised1 - pred1) / tstep1_
            pred2 = self.cfg * self.model(noised2, tstep2, y=cond)
            if self.cfg != 1:
                pred2 += (1 - self.cfg) * self.model(noised2, tstep2)
            # Weighting
            A = 1 / tstep1_ + tdelta_ / (tstep1_ * tstep2_)
            B = 1 / tstep2_
            # return tdelta_ * (-A * pred1 - B * pred2)
            # return A * pred1 + B * pred2
            return (A * pred1 + B * pred2) / (A + B)

        # pgen
        ngen = rearrange(ngen1, "bg ng 1 c h w -> (bg ng) c h w")
        ygen = repeat(ygen, "bg d -> (bg ng) d", ng=ng)
        tstep1 = repeat(tsteps1, "ng -> (bg ng)", bg=bg)
        tstep2 = repeat(tsteps2, "ng -> (bg ng)", bg=bg)
        pgen = model_prediction(ngen, tstep1, tstep2, ygen)
        pgen = rearrange(pgen, "(bg ng) c h w -> bg ng 1 c h w", bg=bg)

        # ---------------------------------------------------------------

        # t = tsteps1 * ((3 * 32 * 32) ** 0.5)
        # n1 = rearrange(ngen1, "bg ng 1 c h w -> bg ng c h w")
        # n = rearrange(ngen1 - xgen, "bg ng 1 c h w -> bg ng c h w")
        # x = rearrange(xgen, "bg 1 1 c h w -> bg 1 c h w")
        # nn1 = tops.l2norm(n1, dim=(-1, -2, -3))
        # nn = tops.l2norm(n, dim=(-1, -2, -3))
        # nx = tops.l2norm(x, dim=(-1, -2, -3))
        # print(t)
        # # print(nn[0])
        # # print(nx[0])
        # print((nn1 >= 2 * nx).sum(1))
        # print((nn >= nx).sum(1))
        # # print((t.unsqueeze(0) >= 2 * nx).sum(1))

        # x = rearrange(pgen, "bg ng 1 c h w -> (bg ng) c h w")
        # x = (x + 1) / 2
        # image_utils.save_image_grid(x, "erase.png", ncols=ng)

        # sys.exit()

        # ---------------------------------------------------------------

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
                ntra = ngen1[i] + self.w * (xtra - xgen[i])
                ntra = rearrange(ntra, "ng bt c h w -> (ng bt) c h w")
                ptra = model_prediction(ntra, tstep1, tstep2, ytra)
                ptra = rearrange(ptra, "(ng bt) c h w -> ng bt c h w", bt=bt)
                # Similarity
                # sim = tops.cosine_similarity(pgen[i], ptra, dim=(-1, -2, -3))
                # dist = tops.euclidean_distance(pgen[i], ptra, dim=(-1, -2, -3))
                x = repeat(pgen[i], "ng 1 c h w -> (ng bt) c h w", bt=bt)
                y = rearrange(ptra, "ng bt c h w -> (ng bt) c h w")
                x = ((x + 1) / 2).clamp(0, 1)
                y = ((y + 1) / 2).clamp(0, 1)
                sim = self.metric.calc("dino", x, y)
                sim = rearrange(sim, "(ng bt) -> ng bt", bt=bt)
                # print()
                # print(sim[:, 10:20])
                # input()

                isort = sim[-1].argsort(descending=True)
                x = (torch.cat([pgen[i], ptra[:, isort[:10]]], dim=1) + 1) / 2
                x = rearrange(x, "ng k c h w -> (k ng) c h w")
                image_utils.save_image_grid(x, "erase.png", ncols=ng)
                input("\nExported")
                continue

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
