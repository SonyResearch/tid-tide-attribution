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
        batch_size=128,
        hpars=[1, 1, 2],
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size
        self.alpha, self.beta, self.gamma = hpars

    @torch.inference_mode()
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
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=8,
            drop_last=False,
            persistent_workers=False,
            pin_memory=True,
        )
        dl_train = self.fabric.setup_dataloaders(dl_train)
        progbar = lambda it, desc=None: print_utils.myprogbar(
            it, desc=desc, leave=True, doit=self.fabric.is_global_zero
        )

        xgen = rearrange(samp_gen_attrib_x, "bg c h w -> bg (c h w)")
        ygen = samp_gen_attrib_y
        noised1 = rearrange(extra["noised1"], "bg n c h w -> bg n (c h w)")
        noised2 = rearrange(extra["noised2"], "bg n c h w -> bg n (c h w)")
        noised2 = torch.cat([noised2, noised1[:, -1:]], dim=1)
        expect1 = rearrange(extra["expect1"], "bg n c h w -> bg n (c h w)")
        expect2 = rearrange(extra["expect2"], "bg n c h w -> bg n (c h w)")
        expect2 = torch.cat([expect2, expect1[:, -1:]], dim=1)
        tsteps = extra["t_steps"]  # bg,n+1
        nt = tsteps.size(-1) - 1
        dim = xgen.size(-1)
        # sigma = tsteps * (2**0.5) / 2 ; var = tsteps.pow(2) / 2

        all_idx = []
        all_sim = []

        for batch in progbar(dl_train):
            # Prepare
            if len(batch) >= 3:
                idx, xtrain, ytrain = batch[:3]
            else:
                raise NotImplementedError
            xtrain = rearrange(xtrain, "bt c h w -> bt (c h w)")
            # Prompt similarity
            sim_y = tops.pairwise_distance_matrix(ygen, ytrain, mode="cossim")
            sim_y = rearrange(sim_y, "bg bt -> 1 bg bt")
            if self.alpha is None:
                sim_y = 1
            else:
                sim_y = sim_y.clamp(min=0) + self.alpha
            sim_x1 = 0
            sim_x2 = 0
            for noised, expect, tstep in [
                (noised1, expect1, tsteps[:, :-1]),
                (noised2, expect2, tsteps[:, 1:]),
            ]:
                radius = tstep * (dim**0.5)
                # Image similarity 1
                n = rearrange(noised, "bg n d -> (bg n) d")
                r = rearrange(radius, "bg n -> (bg n) 1")
                dist = tops.pairwise_distance_matrix(n, xtrain, mode="euc")
                dist = (dist - r).abs() / (dim**0.5)
                dist = rearrange(dist, "(bg n) bt -> n bg bt", n=nt)
                if self.beta is None:
                    sim_x1 += 0.5
                else:
                    sim_x1 += 0.5 * torch.exp(-self.beta * dist)
                # Image similarity 2
                n = rearrange(noised, "bg n d -> n bg d")
                e = rearrange(expect, "bg n d -> n bg d")
                v1 = e - n
                v1 = rearrange(v1, "n bg d -> n bg 1 d")  # n,bg,1,d
                x = rearrange(xtrain, "bt d -> 1 1 bt d")
                n = rearrange(n, "n bg d -> n bg 1 d")
                v2 = x - n  # n,bg,bt,d
                v1 = torch.nn.functional.normalize(v1, dim=-1)
                v2 = torch.nn.functional.normalize(v2, dim=-1)
                sim_x2 = (v1 * v2).sum(-1)  # n,bg,bt
                if self.gamma is None:
                    sim_x2 += 0.5
                else:
                    sim_x2 += 0.5 * sim_x2.sign() * (sim_x2.abs() ** self.gamma)
            # Full similarity
            sim = sim_y * sim_x1 * sim_x2
            # Append
            all_idx.append(idx.cpu())
            all_sim.append(sim.cpu())
        all_idx = torch.cat(all_idx, dim=0)
        all_sim = torch.cat(all_sim, dim=-1)

        # Softmax and average
        all_sim = all_sim.softmax(-1).mean(0)

        # Sort and get correct indices
        ids = torch.argsort(all_sim, dim=-1, descending=True)
        ids = ids[:, :top_k_attrib]
        ret_idx = []
        for i in range(len(ids)):
            ret_idx.append(all_idx[ids[i]])
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
