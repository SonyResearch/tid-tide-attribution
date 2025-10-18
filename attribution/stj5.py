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

        xgen = rearrange(samp_gen_attrib_x, "bg c h w -> bg 1 1 c h w")
        # ygen = samp_gen_attrib_y
        ngen1 = rearrange(extra["noised1"], "bg ng c h w -> bg ng 1 c h w")
        ngen2 = rearrange(extra["noised2"], "bg ng c h w -> bg ng 1 c h w")
        egen1 = rearrange(extra["expect1"], "bg ng c h w -> bg ng 1 c h w")
        egen2 = rearrange(extra["expect2"], "bg ng c h w -> bg ng 1 c h w")
        tsteps = extra["t_steps"][0, :-1]  # bg,ng+1 -> ng
        bg, ng = ngen2.size()[:2]  # always discard last step (used noised2)

        tmin = int(self.tinterval[0] * ng)
        tmax = int(self.tinterval[1] * ng)
        ngen1 = ngen1[:, tmin:tmax]
        ngen2 = ngen2[:, tmin:tmax]
        egen1 = egen1[:, tmin:tmax]
        egen2 = egen2[:, tmin:tmax]
        tsteps = tsteps[tmin : tmax + 1]
        ng = ngen2.size(1)

        sgen1 = egen1 - ngen1
        sgen2 = egen2 - ngen2
        sgen1 = rearrange(sgen1, "bg ng 1 c h w -> bg ng 1 (c h w)")
        sgen2 = rearrange(sgen2, "bg ng 1 c h w -> bg ng 1 (c h w)")
        sgen1 = torch.nn.functional.normalize(sgen1, dim=-1)
        sgen2 = torch.nn.functional.normalize(sgen2, dim=-1)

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
                # Get predictions
                sim = -torch.ones(ng, bt, device=xtrain.device)
                for ngen, sgen, tstep in [
                    (ngen1[i], sgen1[i], tsteps[:-1]),
                    (ngen2[i], sgen2[i], tsteps[1:]),
                ]:
                    ntrain = ngen - xgen[i] + xtrain  # ng,bt,c,h,w
                    ntrain = rearrange(ntrain, "ng bt c h w -> (ng bt) c h w")
                    tstep = rearrange(
                        repeat(tstep, "ng -> ng bt", bt=bt), "ng bt -> (ng bt)"
                    )
                    etrain = cfg * self.model(ntrain, tstep, y=ytrain)
                    etrain += (1 - cfg) * self.model(ntrain, tstep)
                    strain = etrain - ntrain
                    strain = rearrange(strain, "(ng bt) c h w -> ng bt (c h w)", bt=bt)
                    strain = torch.nn.functional.normalize(strain, dim=-1)
                    sim = torch.maximum(sim, (sgen * strain).sum(-1))
                # Append
                all_idx.append(idx)
                all_sim.append(sim)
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
