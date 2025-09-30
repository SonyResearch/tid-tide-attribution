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
        tau=10,
        alpha=1,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size
        self.tau = tau
        self.alpha = alpha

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
            noised2 = torch.cat([noised2, noised1[-1:]], dim=0)
            expect2 = torch.cat([expect2, expect1[-1:]], dim=0)
            tsteps = extra["t_steps"][0]  # bg,n+1 -> n+1
            eps2 = tsteps[-2].pow(2) * self.alpha
            n = len(tsteps) - 1

            all_idx = []
            all_scores = []

            for batch in progbar(dl_train):
                # Prepare
                if len(batch) >= 3:
                    idx, xtrain, ytrain = batch[:3]
                else:
                    raise NotImplementedError
                xtrain = rearrange(xtrain, "bt c h w -> bt (c h w)")
                # For the two noised...
                scores = []
                for noised, tstep in [(noised1, tsteps[:-1]), (noised2, tsteps[1:])]:
                    noised = rearrange(noised, "n bg d -> (n bg) d")
                    dif = tops.pairwise_distance_matrix(noised, xtrain, mode="nsqeuc")
                    dif = rearrange(dif, "(n bg) bt -> n bg bt", n=n)
                    sigma2 = rearrange(tstep, "n -> n 1 1")
                    score = -self.tau * dif / (2 * (sigma2 + eps2))
                    scores.append(score)
                scores = torch.stack(scores, dim=1)
                # Append
                all_idx.append(idx.cpu())
                all_scores.append(scores.cpu())
            all_idx = torch.cat(all_idx, dim=0)
            all_scores = torch.cat(all_scores, dim=-1)  # n,2,bg,bt

            # Softmax & average
            all_scores = all_scores.softmax(dim=-1)
            all_scores = all_scores.sum((0, 1))
            all_scores /= all_scores.sum(-1, keepdim=True)

            # Sort and get correct indices
            ids = torch.argsort(all_scores, dim=-1, descending=True)
            ids = ids[:, :top_k_attrib]
            ret_idx = []
            for i in range(len(ids)):
                ret_idx.append(all_idx[ids[i]])
            ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
