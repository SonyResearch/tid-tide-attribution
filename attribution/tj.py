import sys, os
import torch, math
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
        hpars=[0.25, 1, 0.25],
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size
        self.alpha, self.beta, self.gamma = hpars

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

        with torch.inference_mode():
            xgen = rearrange(samp_gen_attrib_x, "b c h w -> b (c h w)")
            ygen = samp_gen_attrib_y
            noised1 = rearrange(extra["noised1"], "b n c h w -> b n (c h w)")
            expect1 = rearrange(extra["expect1"], "b n c h w -> b n (c h w)")
            tsteps = extra["t_steps"][:, :-1]  # b,n
            nt = tsteps.size(-1)
            dim = xgen.size(-1)
            radius = tsteps * math.sqrt(dim)

            all_idx = []
            all_sim = []

            for batch in progbar(dl_train):
                # Prepare
                if len(batch) >= 3:
                    idx, xtrain, ytrain = batch[:3]
                else:
                    raise NotImplementedError
                xtrain = rearrange(xtrain, "b c h w -> b (c h w)")
                # Prompt similarity
                sim_y = tops.pairwise_distance_matrix(ygen, ytrain, mode="cossim")
                sim_y = sim_y.clamp(min=0) ** self.alpha
                # Image similarity 1
                n = rearrange(noised1, "b n d -> (b n) d")
                r = rearrange(radius, "b n -> (b n) 1")
                dist = (tops.pairwise_distance_matrix(n, xtrain, mode="euc") - r).pow(2)
                dist = rearrange(dist, "(b1 n) b2 -> n b1 b2", n=nt)
                sim_x1 = torch.exp(-self.beta * dist / dim)
                # Image similarity 2
                n = rearrange(noised1, "b n d -> n b d")
                e = rearrange(expect1, "b n d -> n b d")
                v1 = e - n
                v1 = rearrange(v1, "n b d -> n b 1 d")  # n,b1,1,d
                x = rearrange(xtrain, "b d -> 1 1 b d")
                n = rearrange(n, "n b d -> n b 1 d")
                v2 = x - n  # n,b1,b2,d
                v1 = torch.nn.functional.normalize(v1, dim=-1)
                v2 = torch.nn.functional.normalize(v2, dim=-1)
                sim_x2 = (v1 * v2).sum(-1)  # n,b1,b2
                sim_x2 = sim_x2.sign() * (sim_x2.abs() ** self.gamma)
                # Image similarity composite
                sim_x = (sim_x1 * sim_x2).mean(0)
                # Full similarity
                sim = sim_y * sim_x
                # Append
                all_idx.append(idx)
                all_sim.append(sim)
            all_idx = torch.cat(all_idx, dim=0)
            all_sim = torch.cat(all_sim, dim=-1)

            # Sort and get correct indices
            ids = torch.argsort(all_sim, dim=-1, descending=True)
            ids = ids[:, :top_k_attrib]
            ret_idx = []
            for i in range(len(ids)):
                ret_idx.append(all_idx[ids[i]])
            ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
