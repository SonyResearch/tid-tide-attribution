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
        batchsize=32,
        tau=1,
        tinterval=[0, 0.6],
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
        # Dataloader with our batch size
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

        # Get items we need
        xgen = rearrange(samp_gen_attrib_x, "bg c h w -> bg 1 1 c h w")
        # ygen = samp_gen_attrib_y
        ngen1 = rearrange(extra["noised1"], "bg ng c h w -> bg ng 1 c h w")
        ngen2 = rearrange(extra["noised2"], "bg ng c h w -> bg ng 1 c h w")
        egen1 = rearrange(extra["expect1"], "bg ng c h w -> bg ng 1 (c h w)")
        egen2 = rearrange(extra["expect2"], "bg ng c h w -> bg ng 1 (c h w)")
        tsteps = extra["t_steps"][0, :-1]  # bg,ng+1 -> ng
        tsteps = rearrange(tsteps, "ng -> ng 1 1 1 1")
        bg, ng = egen2.size()[:2]  # always discard last step (using egen2)

        # Select t interval
        tmin = int(self.tinterval[0] * ng)
        tmax = int(self.tinterval[1] * ng)
        ngen1 = ngen1[:, tmin:tmax]
        ngen2 = ngen2[:, tmin:tmax]
        egen1 = egen1[:, tmin:tmax]
        egen2 = egen2[:, tmin:tmax]
        tsteps = tsteps[tmin : tmax + 1]
        ng = egen2.size(1)

        # Prepare for looping
        egen1 = torch.nn.functional.normalize(egen1, dim=-1)
        egen2 = torch.nn.functional.normalize(egen2, dim=-1)
        cfg = self.conf.model.sampler.cfg
        self.model.eval()

        # Loop generated samples
        ret_idx = []
        for i in range(bg):
            desc = f"Sample {i+1:2d}/{bg:2d}"
            # Loop training data
            all_idx = []
            all_sim = []
            for batch in self.progbar(dl_train, desc=desc):
                # Prepare
                if len(batch) >= 3:
                    idx, xtrain, ytrain = batch[:3]
                else:
                    raise NotImplementedError
                bt = len(idx)
                xtrain = rearrange(xtrain, "bt c h w -> 1 bt c h w")
                ytrain = repeat(ytrain, "bt d -> ng bt d", ng=ng)
                ytrain = rearrange(ytrain, "ng bt d -> (ng bt) d")
                # Get expect pred 1
                ntrain = xtrain + (ngen1[i] - xgen[i])  # ng,bg,bt,c,h,w
                ntrain = rearrange(ntrain, "ng bt c h w -> (ng bt) c h w")
                tstep = repeat(tsteps[:-1], "ng 1 1 1 1 -> ng bt", bt=bt)
                tstep = rearrange(tstep, "ng bt -> (ng bt)")
                etrain = cfg * self.model(ntrain, tstep, y=ytrain)
                etrain += (1 - cfg) * self.model(ntrain, tstep)
                aux = rearrange(etrain, "(ng bt) c h w -> ng bt (c h w)", ng=ng)
                aux = torch.nn.functional.normalize(aux, dim=-1)
                sim1 = (aux * egen1[i]).sum(-1)
                # Get expect pred 2
                etrain = rearrange(etrain, "(ng bt) c h w -> ng bt c h w", ng=ng)
                ntrain = rearrange(ntrain, "(ng bt) c h w -> ng bt c h w", ng=ng)
                ntrain = (
                    ntrain
                    + (tsteps[1:] - tsteps[:-1]) * (ntrain - etrain) / tsteps[:-1]
                )
                ntrain = rearrange(ntrain, "ng bt c h w -> (ng bt) c h w")
                tstep = repeat(tsteps[1:], "ng 1 1 1 1 -> ng bt", bt=bt)
                tstep = rearrange(tstep, "ng bt -> (ng bt)")
                etrain = cfg * self.model(ntrain, tstep, y=ytrain)
                etrain += (1 - cfg) * self.model(ntrain, tstep)
                aux = rearrange(etrain, "(ng bt) c h w -> ng bt (c h w)", ng=ng)
                aux = torch.nn.functional.normalize(aux, dim=-1)
                sim2 = (aux * egen2[i]).sum(-1)
                # Append
                all_idx.append(idx)
                all_sim.append(torch.cat([sim1, sim2], dim=0))
            all_idx = torch.cat(all_idx, dim=0)  # bt
            all_sim = torch.cat(all_sim, dim=-1)  # ng,bt
            # Softmax and average
            all_sim = (all_sim / self.tau).softmax(-1).mean(0)  # bt
            # Collect indices
            isort = all_sim.argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort].cpu())
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
