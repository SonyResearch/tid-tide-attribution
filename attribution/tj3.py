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
        batch_size=8,
        tau=10,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size
        self.tau = tau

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
            # xgen = rearrange(samp_gen_attrib_x, "bg c h w -> bg (c h w)")
            ygen = samp_gen_attrib_y
            noised1 = rearrange(extra["noised1"], "bg n c h w -> n bg c h w")
            expect1 = rearrange(extra["expect1"], "bg n c h w -> n bg c h w")
            noised2 = rearrange(extra["noised2"], "bg n c h w -> n bg c h w")
            expect2 = rearrange(extra["expect2"], "bg n c h w -> n bg c h w")
            noised2 = torch.cat([noised2, noised1[-1:]], dim=0)
            expect2 = torch.cat([expect2, expect1[-1:]], dim=0)
            tsteps = extra["t_steps"][0]  # bg,n+1 -> n+1
            noised1 = noised1[11:23]
            expect1 = expect1[11:23]
            noised2 = noised2[11:23]
            expect2 = expect2[11:23]
            tsteps = tsteps[11:24]
            ng = len(tsteps) - 1
            bg = len(ygen)
            dim = noised1.size(-1) * noised1.size(-2) * noised1.size(-3)
            cfg = self.conf.model.sampler.cfg

            all_idx = []
            all_scores = []

            for batch in progbar(dl_train):
                # Prepare
                if len(batch) >= 3:
                    idx, xtrain, ytrain = batch[:3]
                else:
                    raise NotImplementedError
                bt = len(xtrain)
                xtrain = rearrange(xtrain, "bt c h w -> 1 1 bt c h w")
                ytrain = repeat(ytrain, "bt d -> n bg bt d", n=ng, bg=bg)
                ytrain = rearrange(ytrain, "n bg bt d -> (n bg bt) d")
                # For the two noised...
                scores = []
                for noised, expect, tstep in [
                    (noised1, expect1, tsteps[:-1]),
                    (noised2, expect2, tsteps[1:]),
                ]:
                    noised = rearrange(noised, "n bg c h w -> n bg 1 c h w")
                    u = torch.nn.functional.normalize(noised - xtrain, dim=(-1, -2, -3))
                    r = rearrange(tstep, "n -> n 1 1 1 1 1") * (dim**0.5)
                    n = rearrange(xtrain + u * r, "n bg bt c h w -> (n bg bt) c h w")
                    t = repeat(tstep, "n -> n bg bt", bg=bg, bt=bt)
                    t = rearrange(t, "n bg bt -> (n bg bt)")
                    e = cfg * self.model(n, t, y=ytrain) + (1 - cfg) * self.model(n, t)
                    e = rearrange(e, "(n bg bt) c h w -> n bg bt c h w", n=ng, bg=bg)
                    expect = rearrange(expect, "n bg c h w -> n bg 1 c h w")
                    dif = (e - expect).pow(2).mean((-1, -2, -3))
                    scores.append(-self.tau * dif)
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
