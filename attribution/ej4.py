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
        tau=3,
        tinterval=[0, 0.66],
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
        expect1 = rearrange(extra["expect1"], "bg ng c h w -> ng bg 1 (c h w)")
        expect2 = rearrange(extra["expect2"], "bg ng c h w -> ng bg 1 (c h w)")
        tsteps = extra["t_steps"][0, :-1]  # bg,ng+1 -> ng
        ng, bg, _, dim = expect2.size()  # always discard last ng step (used expect2)

        tmin = int(self.tinterval[0] * ng)
        tmax = int(self.tinterval[1] * ng)
        noised1 = noised1[tmin:tmax]
        noised2 = noised2[tmin:tmax]
        expect1 = expect1[tmin:tmax]
        expect2 = expect2[tmin:tmax]
        tsteps = tsteps[tmin : tmax + 1]
        ng = len(noised1)
        sqrt_dim = dim**0.5

        expect1 = torch.nn.functional.normalize(expect1, dim=-1)
        expect2 = torch.nn.functional.normalize(expect2, dim=-1)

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
            # Get expect pred
            sim = -torch.ones(ng, bg, bt, device=xtrain.device)
            for noised, expect, tstep in [
                (noised1, expect1, tsteps[:-1]),
                (noised2, expect2, tsteps[1:]),
            ]:
                tstep = repeat(tstep, "ng -> ng bg bt", bg=bg, bt=bt)
                radius = rearrange(tstep, "ng bg bt -> ng bg bt 1 1 1") * sqrt_dim
                tstep = rearrange(tstep, "ng bg bt -> (ng bg bt)")
                ntrain = noised - xgen
                ntrain = torch.nn.functional.normalize(ntrain, dim=(-1, -2, -3))
                ntrain = ntrain * radius + xtrain
                ntrain = rearrange(ntrain, "ng bg bt c h w -> (ng bg bt) c h w")
                etrain = cfg * self.model(ntrain, tstep, y=ytrain)
                etrain += (1 - cfg) * self.model(ntrain, tstep)
                etrain = rearrange(
                    etrain, "(ng bg bt) c h w -> ng bg bt (c h w)", ng=ng, bg=bg
                )
                etrain = torch.nn.functional.normalize(etrain, dim=-1)
                sim = torch.maximum(sim, (etrain * expect).sum(-1))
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
