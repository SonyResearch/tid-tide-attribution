import sys, os
import torch
from einops import rearrange, repeat

from utils import print_utils
from lib import tensor_ops as tops
from utils import image_utils


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        batchsize=4,
        tau=1,
        tinterval=[0.05, 0.66],
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batchsize = batchsize
        self.tau = tau
        self.tinterval = tinterval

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
        dl_train = torch.utils.data.DataLoader(
            dl_train.dataset,
            batch_size=self.batchsize,
            shuffle=False,
            num_workers=8,
            drop_last=False,
            persistent_workers=False,
            pin_memory=True,
        )
        dl_train = self.fabric.setup_dataloaders(dl_train)

        xgen = rearrange(samp_gen_attrib_x, "bg c h w -> 1 bg 1 c h w")
        # ygen = samp_gen_attrib_y
        noised1 = rearrange(extra["noised1"], "bg ng c h w -> ng bg 1 c h w")
        noised2 = rearrange(extra["noised2"], "bg ng c h w -> ng bg 1 c h w")
        expect1 = rearrange(extra["expect1"], "bg ng c h w -> ng bg 1 c h w")
        expect2 = rearrange(extra["expect2"], "bg ng c h w -> ng bg 1 c h w")
        tsteps = extra["t_steps"][0, :-1]  # bg,ng+1 -> ng
        tsteps_ = rearrange(tsteps, "ng -> ng 1 1 1 1 1")
        ng, bg = noised1.size()[:2]

        score1 = (noised1 - expect1) / tsteps_
        score2 = 0.5 * score1[:-1] + 0.5 * (noised2 - expect2) / tsteps_[1:]

        ng = len(tsteps) - 1  # Always discard last step
        tmin = int(self.tinterval[0] * ng)
        tmax = int(self.tinterval[1] * ng)
        noised1 = noised1[tmin:tmax]
        noised2 = noised2[tmin:tmax]
        score = score2[tmin:tmax]
        tsteps = tsteps[tmin : tmax + 1]
        ng = len(noised1)

        score = rearrange(score, "ng bg 1 c h w -> ng bg 1 (c h w)")
        score = torch.nn.functional.normalize(score, dim=-1)
        cfg = self.conf.model.sampler.cfg
        self.model.eval()

        # Get train expectations
        all_idx = []
        all_sim = []
        for batch in self.progbar(dl_train):
            # Prepare
            if len(batch) >= 3:
                idx, xtrain, ytrain = batch[:3]
            else:
                raise NotImplementedError
            bt = len(idx)
            xtrain = rearrange(xtrain, "bt c h w -> 1 1 bt c h w")
            ytrain = repeat(ytrain, "bt d -> ng bg bt d", ng=ng, bg=bg)
            ytrain = rearrange(ytrain, "ng bg bt d -> (ng bg bt) d")
            # Prepare tsteps
            tstep1 = repeat(tsteps[:-1], "ng -> ng bg bt", bg=bg, bt=bt)
            tstep1 = rearrange(tstep1, "ng bg bt -> (ng bg bt)")
            tstep2 = repeat(tsteps[1:], "ng -> ng bg bt", bg=bg, bt=bt)
            tstep2 = rearrange(tstep2, "ng bg bt -> (ng bg bt)")
            # Get expect preds
            ntrain1 = noised1 - xgen + xtrain
            ntrain1 = rearrange(ntrain1, "ng bg bt c h w -> (ng bg bt) c h w")
            etrain1 = cfg * self.model(ntrain1, tstep1, y=ytrain)
            etrain1 += (1 - cfg) * self.model(ntrain1, tstep1)
            strain1 = (ntrain1 - etrain1) / rearrange(tstep1, "d -> d 1 1 1")
            ntrain2 = ntrain1 + rearrange(tstep2 - tstep1, "d -> d 1 1 1") * strain1
            etrain2 = cfg * self.model(ntrain2, tstep2, y=ytrain)
            etrain2 += (1 - cfg) * self.model(ntrain2, tstep2)
            strain2 = (ntrain2 - etrain2) / rearrange(tstep2, "d -> d 1 1 1")
            # Calc score
            strain = 0.5 * strain1 + 0.5 * strain2
            strain = rearrange(
                strain, "(ng bg bt) c h w -> ng bg bt (c h w)", ng=ng, bg=bg
            )
            strain = torch.nn.functional.normalize(strain, dim=-1)
            # Sim and append
            sim = (score * strain).sum(-1)
            all_idx.append(idx.cpu())
            all_sim.append(sim.cpu())
        all_idx = torch.cat(all_idx, dim=0)
        all_sim = torch.cat(all_sim, dim=-1)  # ng,bg,bt

        # Softmax & average
        all_sim = (all_sim / self.tau).softmax(dim=-1).mean(0)

        # Sort and get correct indices
        ids = torch.argsort(all_sim, dim=-1, descending=True)
        ids = ids[:, :top_k_attrib]
        ret_idx = []
        for i in range(len(ids)):
            ret_idx.append(all_idx[ids[i]])
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
