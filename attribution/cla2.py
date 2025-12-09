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
        tinterval=[0, 0.5],
        tdown=None,
        alpha=1,
        seed=45,
        eps=1e-9,
    ):
        assert tinterval[1] >= tinterval[0] and tinterval[0] >= 0 and tinterval[1] <= 1

        self.conf = conf
        self.cfg = self.conf.model.sampler.cfg
        self.fabric = fabric
        self.fabric.seed_everything(seed, workers=True)
        self.model = model
        self.model.eval()
        self.method_path = method_path
        self.device = device
        self.tinterval = torch.FloatTensor(tinterval)
        self.tdown = 1 if tdown is None else max(1, int(tdown))
        self.alpha = alpha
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
        ygen = rearrange(samp_gen_attrib_y, "bg d -> bg 1 d")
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
            A_ = rearrange(A, "k 1 1 1 -> k 1")
            B_ = rearrange(B, "k 1 1 1 -> k 1")
            # Predictions
            pred1, logits1 = self.model(noised1, tstep1, y=cond)
            if self.cfg != 1:
                paux, laux = self.model(noised1, tstep1)
                pred1 = self.cfg * pred1 + (1 - self.cfg) * paux
                logits1 = self.cfg * logits1 + (1 - self.cfg) * laux
            noised2 = noised1 + tdelta_ * (noised1 - pred1) / tstep1_
            pred2, logits2 = self.model(noised2, tstep2, y=cond)
            if self.cfg != 1:
                paux, laux = self.model(noised2, tstep2)
                pred2 = self.cfg * pred2 + (1 - self.cfg) * paux
                logits2 = self.cfg * logits2 + (1 - self.cfg) * laux
            # Weighting
            pred = (A * pred1 + B * pred2) / (A + B)
            logits = (A_ * logits1 + B_ * logits2) / (A_ + B_)
            return pred, logits

        # Estimate typical variability
        sigmap = 0
        sigmal = 0
        num = 0
        for batch in self.progbar(dl_train, desc="Typical variability"):
            idx, xtrain, ytrain = batch[:3]
            bt = len(idx)
            xtra = repeat(xtrain, "bt c h w -> (ng bt) c h w", ng=ng)
            ytra = repeat(ytrain, "bt d -> (ng bt) d", ng=ng)
            tstep1 = repeat(tsteps1, "ng -> (ng bt)", bt=bt)
            tstep2 = repeat(tsteps2, "ng -> (ng bt)", bt=bt)
            tstep1_ = rearrange(tstep1, "b -> b 1 1 1")
            ntra = xtra + tstep1_ * torch.randn_like(xtra)
            ptra, logits = heun_pred(ntra, tstep1, tstep2, ytra)
            ptra = rearrange(ptra, "(ng bt) c h w -> ng bt c h w", bt=bt)
            logits = rearrange(logits, "(ng bt) d -> ng bt d", bt=bt)
            sigmap += ptra.pow(2).sum(1, keepdim=True)
            sigmal += logits.pow(2).sum(1, keepdim=True)
            num += ptra.size(1)
            # if num > 500:
            #     break
        sigmap = (sigmap / (num - 1)).sqrt() + self.eps
        sigmal = (sigmal / (num - 1)).sqrt() + self.eps

        # pgen
        ngen = rearrange(ngen1, "bg ng 1 c h w -> (bg ng) c h w")
        cgen = repeat(ygen, "bg 1 d -> (bg ng) d", ng=ng)
        tstep1 = repeat(tsteps1, "ng -> (bg ng)", bg=bg)
        tstep2 = repeat(tsteps2, "ng -> (bg ng)", bg=bg)
        pgen, lgen = heun_pred(ngen, tstep1, tstep2, cgen)
        pgen = rearrange(pgen, "(bg ng) c h w -> bg ng 1 c h w", bg=bg)
        lgen = rearrange(lgen, "(bg ng) d -> bg ng 1 d", bg=bg)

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
                ntra = ngen1[i] + self.alpha * (xtra - xgen[i])
                ctra = (1 - self.alpha) * ygen[i] + self.alpha * ytra
                ntra = rearrange(ntra, "ng bt c h w -> (ng bt) c h w")
                ptra, ltra = heun_pred(ntra, tstep1, tstep2, ctra)
                ptra = rearrange(ptra, "(ng bt) c h w -> ng bt c h w", bt=bt)
                ltra = rearrange(ltra, "(ng bt) d -> ng bt d", bt=bt)
                # Similarity
                # sim = tops.cosine_similarity(
                #     pgen[i] / sigmap, ptra / sigmap, dim=(-1, -2, -3)
                # )
                sim = tops.cosine_similarity(lgen[i] / sigmal, ltra / sigmal, dim=-1)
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
