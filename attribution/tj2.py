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
        hpars=[0.5, 1, 2],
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
            xgen = rearrange(samp_gen_attrib_x, "bg c h w -> bg (c h w)")
            ygen = samp_gen_attrib_y
            noised1 = rearrange(extra["noised1"], "bg n c h w -> n bg (c h w)")
            expect1 = rearrange(extra["expect1"], "bg n c h w -> n bg (c h w)")
            noised2 = rearrange(extra["noised2"], "bg n c h w -> n bg (c h w)")
            expect2 = rearrange(extra["expect2"], "bg n c h w -> n bg (c h w)")
            tsteps = rearrange(extra["t_steps"], "bg n -> n bg 1")[:-1]
            dim = xgen.size(-1)
            radius = tsteps * (dim**0.5)
            # sigma = tsteps * (2**0.5) / 2 ; var = tsteps.pow(2) / 2

            all_idx = []
            all_dist = []

            for batch in progbar(dl_train):
                # Prepare
                if len(batch) >= 3:
                    idx, xtrain, ytrain = batch[:3]
                else:
                    raise NotImplementedError
                xtrain = rearrange(xtrain, "bt c h w -> bt (c h w)")
                # Prompt
                dist_y = tops.pairwise_distance_matrix(ygen, ytrain, mode="nsqeuc")
                dist_y = (1 + dist_y) ** self.alpha
                # Image
                dist_x = 0
                for n, e, r in [
                    (noised1[:-1], expect1[:-1], radius[:-1]),
                    (noised2, expect2, radius[1:]),
                ]:
                    numt = len(r)
                    # Noised
                    n = rearrange(n, "n bg d -> (n bg) d")
                    m = tops.pairwise_distance_matrix(n, xtrain, mode="euc")
                    m = rearrange(m, "(n bg) bt -> n bg bt", n=numt)
                    dn = (m - r).pow(2) / (dim**0.5)  # nsqeuc
                    # Expect
                    e = rearrange(e, "n bg d -> (n bg) d")
                    d = tops.pairwise_distance_matrix(e, xtrain, mode="nsqeuc")
                    de = rearrange(d, "(n bg) bt -> n bg bt", n=numt)
                    # Combine
                    dist_x += 0.5 * ((1 + dn) ** self.beta) * ((1 + de) ** self.gamma)
                dist_x = dist_x[:21].mean(0)
                # Full dist
                dist = dist_y * dist_x - 1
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
