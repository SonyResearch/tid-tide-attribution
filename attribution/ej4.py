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
        hpars=[0.5, 2],
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size
        self.alpha, self.beta = hpars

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
            xgen = rearrange(samp_gen_attrib_x, "bg c h w -> bg (c h w)")
            ygen = samp_gen_attrib_y
            expect1 = rearrange(extra["expect1"], "bg n c h w -> n bg (c h w)")
            expect2 = rearrange(extra["expect2"], "bg n c h w -> n bg (c h w)")
            expect2 = torch.cat([expect2, expect1[-1:]], dim=0)

            all_idx = []
            all_dist = []

            for batch in progbar(dl_train):
                # Prepare
                if len(batch) >= 3:
                    idx, xtrain, ytrain = batch[:3]
                else:
                    raise NotImplementedError
                xtrain = rearrange(xtrain, "bt c h w -> bt (c h w)")
                # Prompt similarity
                sim_y = tops.pairwise_distance_matrix(ygen, ytrain, mode="cossim")
                sim_y = sim_y.clamp(min=0)
                # Image similarity
                dist_x = 0
                for expect in [expect1, expect2]:
                    e = rearrange(expect, "n bg dim -> (n bg) dim")
                    d = tops.pairwise_distance_matrix(e, xtrain, mode="nsqeuc")
                    d = rearrange(d, "(n bg) bt -> n bg bt", n=expect.size(0))
                    dist_x += 0.5 * d
                dist_x = dist_x[:22].mean(0)
                # Full distance
                dist = (sim_y**self.alpha) * torch.exp(-self.beta * dist_x)
                # Append
                all_idx.append(idx)
                all_dist.append(dist)
            all_idx = torch.cat(all_idx, dim=0)
            all_dist = torch.cat(all_dist, dim=-1)

            # Sort and get correct indices
            ids = torch.argsort(all_dist, dim=-1, descending=False)
            ids = ids[:, :top_k_attrib]
            ret_idx = []
            for i in range(len(ids)):
                ret_idx.append(all_idx[ids[i]])
            ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
