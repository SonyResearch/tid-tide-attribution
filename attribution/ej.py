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
        num_noisings=5,
        minmaxtpc=[0.05, 0.66],
        tau=10,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.model.eval()
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size
        self.num_noisings = num_noisings
        self.minmaxtpc = minmaxtpc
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
            # ygen = samp_gen_attrib_y
            bg = len(samp_gen_attrib_x)
            expect1 = rearrange(extra["expect1"], "bg n c h w -> n bg (c h w)")
            expect2 = rearrange(extra["expect2"], "bg n c h w -> n bg (c h w)")
            expect2 = torch.cat([expect2, expect1[-1:]], dim=0)
            tsteps = extra["t_steps"][0]  # bg,n+1 -> n+1
            n = len(tsteps) - 1
            mint = int(self.minmaxtpc[0] * n)
            maxt = int(self.minmaxtpc[1] * 0.999 * n) + 1
            assert 0 <= mint < n and 0 <= maxt <= n and maxt > mint
            expect1 = expect1[mint:maxt]
            expect2 = expect2[mint:maxt]
            tsteps = tsteps[mint : maxt + 1]
            n = len(tsteps) - 1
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
                xtrain = repeat(xtrain, "bt c h w -> n bt c h w", n=n)
                ytrain = repeat(ytrain, "bt d -> n bt d", n=n)
                ytrain = rearrange(ytrain, "n bt d -> (n bt) d")
                # For both expectations
                scores2 = []
                for expect, tstep in [(expect1, tsteps[:-1]), (expect2, tsteps[1:])]:
                    # Noise to Pred
                    tst = repeat(tstep, "n -> n bt 1 1 1", bt=bt)
                    t = rearrange(tst, "n bt 1 1 1 -> (n bt)")
                    pred = torch.zeros_like(xtrain)
                    for _ in range(self.num_noisings):
                        noised = xtrain + tst * torch.randn_like(xtrain)
                        noised = rearrange(noised, "n bt c h w -> (n bt) c h w")
                        aux = cfg * self.model(noised, t, y=ytrain)
                        aux += (1 - cfg) * self.model(noised, t)
                        pred += rearrange(aux, "(n bt) c h w -> n bt c h w", n=n)
                    pred /= self.num_noisings
                    # Distance
                    pred = rearrange(pred, "n bt c h w -> n bt (c h w)")
                    scores = []
                    for i in range(n):
                        dif = tops.pairwise_distance_matrix(
                            expect[i], pred[i], mode="nsqeuc"
                        )  # bg,bt
                        scores.append(-self.tau * dif)
                    scores = torch.stack(scores, dim=0)
                    scores2.append(scores)
                scores2 = torch.stack(scores2, dim=1)
                # Append
                all_idx.append(idx.cpu())
                all_scores.append(scores2.cpu())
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
