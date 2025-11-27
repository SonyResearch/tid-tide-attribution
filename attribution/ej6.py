import sys, os
import torch
from einops import rearrange, repeat

from utils import print_utils, image_utils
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
        numnoises=5,
        eps=1e-9,
        seed=45,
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
        self.numnoises = numnoises
        self.eps = eps

        self.progbar = lambda it, desc=None, leave=True: print_utils.myprogbar(
            it, desc=desc, leave=leave, doit=self.fabric.is_global_zero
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
        ds_train = dl_train.dataset
        dl_train = torch.utils.data.DataLoader(
            ds_train,
            batch_size=12,
            shuffle=False,
            num_workers=8,
            drop_last=False,
            persistent_workers=False,
            pin_memory=True,
        )
        dl_train = self.fabric.setup_dataloaders(dl_train)

        # Get items we need
        xgen = rearrange(samp_gen_attrib_x, "bg c h w -> 1 bg c h w")
        ygen = samp_gen_attrib_y
        ngen1 = rearrange(extra["noised1"], "bg ng c h w -> ng bg c h w")
        tsteps = extra["t_steps"][0, :-1]  # bg,ng+1 -> ng
        ng, bg, c, h, w = ngen1.size()

        # Select t interval
        tmin, tmax = (self.tinterval * (ng - 1)).long().tolist()
        tmax += 1 if tmax == tmin else 0
        t = torch.arange(tmin, tmax, self.tdown)
        ngen1 = ngen1[t]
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
            # return A * pred1 + B * pred2
            return (A * pred1 + B * pred2) / (A + B)

        # Pre-compute noise
        tstep1 = rearrange(tsteps1, "ng -> ng 1 1 1 1")
        noises = []
        for _ in range(self.numnoises):
            tmp = tstep1 * torch.randn(ng, 1, c, h, w, device=ngen1.device)
            noises.append(tmp)

        # Pre-compute pgen
        ngen = rearrange(ngen1, "ng bg c h w -> (ng bg) c h w")
        tstep1 = repeat(tsteps1, "ng -> (ng bg)", bg=bg)
        tstep2 = repeat(tsteps2, "ng -> (ng bg)", bg=bg)
        ygen = repeat(ygen, "bg d -> (ng bg) d", ng=ng)
        pgen = heun_pred(ngen, tstep1, tstep2, ygen)
        pgen = rearrange(pgen, "(ng bg) c h w -> ng bg 1 c h w", ng=ng)
        pgen_mu = 0
        for noise in noises:
            ngen = noise + xgen
            ngen = rearrange(ngen, "ng bg c h w -> (ng bg) c h w")
            tmp = heun_pred(ngen, tstep1, tstep2, ygen)
            pgen_mu += rearrange(tmp, "(ng bg) c h w -> ng bg 1 c h w", bg=bg)
        pgen_mu /= len(noises)

        # x = rearrange(pgen, "ng bg 1 c h w -> (bg ng) c h w")
        # x = (x + 1) / 2
        # image_utils.save_image_grid(x, "erase.png", ncols=ng)
        # sys.exit()

        # Loop generated samples
        print("Loop...")
        all_idx = []
        all_sim = []
        for batch in self.progbar(dl_train, desc="Batches"):
            idx, xtrain, ytrain = batch[:3]
            bt = len(idx)
            # Prepare
            xtra = rearrange(xtrain, "bt c h w -> 1 1 bt c h w")
            ytra = repeat(ytrain, "bt d -> (ng bg bt) d", ng=ng, bg=bg)
            tstep1 = repeat(tsteps1, "ng -> (ng bg bt)", bg=bg, bt=bt)
            tstep2 = repeat(tsteps2, "ng -> (ng bg bt)", bg=bg, bt=bt)
            # Predic ptra
            ntra = (
                rearrange(ngen1, "ng bg c h w -> ng bg 1 c h w")
                - rearrange(xgen, "1 bg c h w -> 1 bg 1 c h w")
                + xtra
            )
            ntra = rearrange(ntra, "ng bg bt c h w -> (ng bg bt) c h w")
            ptra = heun_pred(ntra, tstep1, tstep2, ytra)
            ptra = rearrange(ptra, "(ng bg bt) c h w -> ng bg bt c h w", ng=ng, bt=bt)
            # Prepare
            xtra = rearrange(xtrain, "bt c h w -> 1 bt c h w")
            ytra = repeat(ytrain, "bt d -> (ng bt) d", ng=ng)
            tstep1 = repeat(tsteps1, "ng -> (ng bt)", bt=bt)
            tstep2 = repeat(tsteps2, "ng -> (ng bt)", bt=bt)
            # Predict for different noises
            ptra_mu = 0
            for noise in noises:
                ntra = noise + xtra
                ntra = rearrange(ntra, "ng bt c h w -> (ng bt) c h w")
                tmp = heun_pred(ntra, tstep1, tstep2, ytra)
                ptra_mu += rearrange(tmp, "(ng bt) c h w -> ng 1 bt c h w", bt=bt)
            ptra_mu /= len(noises)
            # Calc distance and append
            sim = tops.cosine_similarity(
                pgen - pgen_mu, ptra - ptra_mu, dim=(-1, -2, -3)
            )  # ng,bg,bt
            # print()
            # print(dist[:, 0, 10:20])
            # input()
            sim = sim.mean(0)
            all_idx.append(idx.cpu())
            all_sim.append(sim.cpu())
            # break
        all_idx = torch.cat(all_idx, dim=0)  # bt
        all_sim = torch.cat(all_sim, dim=-1)  # bg,bt
        # Collect indices
        print("Collect indices...")
        ret_idx = []
        for i in range(len(all_sim)):
            isort = all_sim[i].argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort])
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
