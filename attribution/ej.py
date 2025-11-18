import sys, os
import torch
from einops import rearrange, repeat

from utils import print_utils
from lib import tensor_ops as tops


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        gamma=6,
        tinterval=[0, 0.5],
        tdown=None,
        w=1,
        seed=45,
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
        xgen0 = rearrange(samp_gen_attrib_x, "bg c h w -> bg 1 1 c h w")
        ygen = samp_gen_attrib_y
        ngen1 = rearrange(extra["noised1"], "bg ng c h w -> bg ng 1 c h w")
        ngen2 = rearrange(extra["noised2"], "bg ng c h w -> bg ng 1 c h w")
        egen1 = rearrange(extra["expect1"], "bg ng c h w -> bg ng 1 c h w")
        egen2 = rearrange(extra["expect2"], "bg ng c h w -> bg ng 1 c h w")
        tsteps = extra["t_steps"][0, :-1]  # bg,ng+1 -> ng
        bg, ng = egen2.size()[:2]  # always discard last step (using egen2)

        # Select t interval
        tmin, tmax = (self.tinterval * ng).long().tolist()
        tmax += 1 if tmax == tmin else 0
        t = torch.arange(tmin, tmax, self.tdown)
        ngen1 = ngen1[:, t]
        ngen2 = ngen2[:, t]
        egen1 = egen1[:, t]
        egen2 = egen2[:, t]
        tsteps1 = tsteps[t]
        tsteps2 = tsteps[t + 1]
        ng = egen2.size(1)

        # Get expects
        print("Compute cond/uncond predictions...")
        aux_y = repeat(ygen, "bg d -> (bg ng) d", ng=ng)
        aux_n = rearrange(ngen1, "bg ng 1 c h w -> (bg ng) c h w")
        aux_t = repeat(tsteps1, "ng -> (bg ng)", bg=bg)
        egen1c = self.model(aux_n, aux_t, y=aux_y)
        egen1c = rearrange(egen1c, "(bg ng) c h w -> bg ng 1 c h w", bg=bg)
        egen1u = self.model(aux_n, aux_t)
        egen1u = rearrange(egen1u, "(bg ng) c h w -> bg ng 1 c h w", bg=bg)
        aux_n = rearrange(ngen2, "bg ng 1 c h w -> (bg ng) c h w")
        aux_t = repeat(tsteps2, "ng -> (bg ng)", bg=bg)
        egen2c = self.model(aux_n, aux_t, y=aux_y)
        egen2c = rearrange(egen2c, "(bg ng) c h w -> bg ng 1 c h w", bg=bg)
        egen2u = self.model(aux_n, aux_t)
        egen2u = rearrange(egen2u, "(bg ng) c h w -> bg ng 1 c h w", bg=bg)
        del aux_y, aux_n, aux_t

        # Cov
        print("Compute variance...")
        tsteps = torch.cat([tsteps1, tsteps2[-1:]], dim=0)
        tsteps = rearrange(tsteps, "ng1 -> ng1 1 1 1 1")
        resvarc = 0
        resvaru = 0
        count = 0
        for batch in self.progbar(dl_train):
            # prepare
            _, xtrain, ytrain = batch[:3]
            bt = len(xtrain)
            xtrain = repeat(xtrain, "bt c h w -> ng1 bt c h w", ng1=ng + 1)
            ytrain = repeat(ytrain, "bt d -> (ng1 bt) d", ng1=ng + 1)
            tsteps_ = repeat(tsteps, "ng1 1 1 1 1 -> (ng1 bt)", bt=bt)
            # cond
            noised = xtrain + tsteps * torch.randn_like(xtrain)
            noised = rearrange(noised, "ng1 bt c h w -> (ng1 bt) c h w")
            expc = self.model(noised, tsteps_, y=ytrain)
            expc = rearrange(expc, "(ng1 bt) c h w -> ng1 bt c h w", bt=bt)
            resvarc += (expc - xtrain).pow(2).sum(1, keepdim=True)
            # uncond
            noised = xtrain + tsteps * torch.randn_like(xtrain)
            noised = rearrange(noised, "ng1 bt c h w -> (ng1 bt) c h w")
            expu = self.model(noised, tsteps_)
            expu = rearrange(expu, "(ng1 bt) c h w -> ng1 bt c h w", bt=bt)
            resvaru += (expu - xtrain).pow(2).sum(1, keepdim=True)
            # count
            count += xtrain.size(1)
        resvarc /= count - 1
        resvaru /= count - 1
        rvar1c, rvar1u = resvarc[:-1], resvaru[:-1]
        rvar2c, rvar2u = resvarc[1:], resvaru[1:]
        del resvarc, resvaru
        print(resvarc)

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
                xtrain = rearrange(xtrain, "bt c h w -> 1 bt c h w")
                ytrain = repeat(ytrain, "bt d -> (ng bt) d", ng=ng)
                # Get predictions
                dist = []
                for ngen, egenc, egenu, xgen, tsteps, varc, varu in [
                    (ngen1[i], egen1c[i], egen1u[i], xgen0[i], tsteps1, rvar1c, rvar1u),
                    (ngen2[i], egen2c[i], egen2u[i], xgen0[i], tsteps2, rvar2c, rvar2u),
                ]:
                    ntrain = ngen + self.w * (xtrain - xgen)  # ng,bt,c,h,w
                    ntrain = rearrange(ntrain, "ng bt c h w -> (ng bt) c h w")
                    tstep = repeat(tsteps, "ng -> (ng bt)", bt=bt)
                    etrainc = self.model(ntrain, tstep, y=ytrain)
                    etrainc = rearrange(etrainc, "(ng bt) c h w -> ng bt c h w", bt=bt)
                    d = self.cfg * ((egenc - etrainc).pow(2) / (varc + 1e-4)).mean(
                        (-1, -2, -3)
                    )
                    if self.cfg != 1:
                        etrainu = self.model(ntrain, tstep)
                        etrainu = rearrange(
                            etrainu, "(ng bt) c h w -> ng bt c h w", bt=bt
                        )
                        d += (1 - self.cfg) * (
                            (egenu - etrainu).pow(2) / (varu + 1e-4)
                        ).mean((-1, -2, -3))
                    # Append ng
                    dist.append(d)
                dist = rearrange(torch.stack(dist, dim=0), "k ng bt -> (ng k) bt")
                # Append bt
                all_idx.append(idx)
                all_dist.append(dist)
            all_idx = torch.cat(all_idx, dim=0)  # bt
            all_dist = torch.cat(all_dist, dim=-1)  # ng,bt
            # Kernel and average
            all_sim = (-self.gamma * all_dist).exp()
            all_sim = all_sim.mean(0)
            # Collect indices
            isort = all_sim.argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort].cpu())
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
