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
        batchsize=32,
        gamma=3,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batchsize = batchsize
        self.gamma = gamma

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
        # Dataloader with our batch size
        ds_train = dl_train.dataset
        # ds_train.set_num_datapoints(1000)
        dl_train = torch.utils.data.DataLoader(
            ds_train,
            batch_size=self.batchsize,
            shuffle=False,
            num_workers=8,
            drop_last=False,
            persistent_workers=False,
            pin_memory=True,
        )
        dl_aux = torch.utils.data.DataLoader(
            ds_train,
            batch_size=1024,
            shuffle=True,
            num_workers=8,
            drop_last=True,
            persistent_workers=False,
            pin_memory=True,
        )
        dl_train, dl_aux = self.fabric.setup_dataloaders(dl_train, dl_aux)

        # Get items we need
        xgen = rearrange(samp_gen_attrib_x, "bg c h w -> bg 1 1 c h w")
        # ygen = samp_gen_attrib_y
        ngen1 = rearrange(extra["noised1"], "bg ng c h w -> bg ng 1 c h w")
        ngen2 = rearrange(extra["noised2"], "bg ng c h w -> bg ng 1 c h w")
        egen1 = rearrange(extra["expect1"], "bg ng c h w -> bg ng 1 c h w")
        egen2 = rearrange(extra["expect2"], "bg ng c h w -> bg ng 1 c h w")
        tsteps = extra["t_steps"][0, :-1]  # bg,ng+1 -> ng
        bg = len(xgen)

        # Study distances
        dist_min = torch.inf
        dist_max = 0
        xpre = None
        for batch in self.progbar(dl_aux, desc="Distances"):
            x = rearrange(batch[1], "b c h w -> b (c h w)")
            if xpre is not None:
                dist = tops.pairwise_distance_matrix(x, xpre, mode="euc")
                dist_min = min(dist_min, dist.min())
                dist_max = max(dist_max, dist.max())
            xpre = x.clone()
        print(f"Dmin = {dist_min.item():.2f}, Dmax = {dist_max.item():.2f}")
        dim = samp_gen_attrib_x[0].numel()
        radius = tsteps * (dim**0.5)
        ti = (radius <= dist_max) & (2 * radius >= dist_min)

        # Select t interval
        t = torch.arange(len(tsteps), device=ti.device)[ti]
        ngen1 = ngen1[:, t]
        ngen2 = ngen2[:, t]
        egen1 = egen1[:, t]
        egen2 = egen2[:, t]
        tsteps1 = tsteps[t]
        tsteps2 = tsteps[t + 1]
        ng = len(tsteps1)
        print(f"Nsteps = {ng}")

        # Prepare for looping
        ngen1 -= xgen
        ngen2 -= xgen
        cfg = self.conf.model.sampler.cfg
        self.model.eval()

        # Loop generated samples
        ret_idx = []
        for i in range(bg):
            desc = f"Sample {i+1:2d}/{bg:2d}"
            # Loop training data
            all_idx = []
            all_dist = []
            for batch in self.progbar(dl_train, desc=desc):
                # Prepare
                if len(batch) >= 3:
                    idx, xtrain, ytrain = batch[:3]
                else:
                    raise NotImplementedError
                bt = len(idx)
                xtrain = rearrange(xtrain, "bt c h w -> 1 bt c h w")
                ytrain = repeat(ytrain, "bt d -> (ng bt) d", ng=ng)
                # Get predictions
                dist = []
                for ngen, egen, tsteps in [
                    (ngen1[i], egen1[i], tsteps1),
                    (ngen2[i], egen2[i], tsteps2),
                ]:
                    ntrain = ngen + xtrain  # ng,bt,c,h,w
                    ntrain = rearrange(ntrain, "ng bt c h w -> (ng bt) c h w")
                    tstep = repeat(tsteps, "ng -> (ng bt)", bt=bt)
                    etrain = cfg * self.model(ntrain, tstep, y=ytrain)
                    if cfg != 1:
                        etrain += (1 - cfg) * self.model(ntrain, tstep)
                    etrain = rearrange(etrain, "(ng bt) c h w -> ng bt c h w", bt=bt)
                    d = (egen - etrain).pow(2).sum((-1, -2, -3))
                    # Append ng
                    dist.append(d)
                dist = rearrange(torch.stack(dist, dim=0), "k ng bt -> (ng k) bt")
                # Append bt
                all_idx.append(idx)
                all_dist.append(dist)
            all_idx = torch.cat(all_idx, dim=0)  # bt
            all_dist = torch.cat(all_dist, dim=-1)  # ng,bt
            # Kernel and average
            gamma = self.gamma / (all_dist.median(-1, keepdim=True).values + 1e-4)
            all_sim = (-gamma * all_dist).exp()
            all_sim = all_sim.mean(0)
            # Collect indices
            isort = all_sim.argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort].cpu())
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
