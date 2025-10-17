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
        batchsize=1024,
        tau=3,
        tinterval=[0, 1],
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
        ng, bg, _, dim = expect2.size()  # always discard last step (used noised2)

        tmin = int(self.tinterval[0] * ng)
        tmax = int(self.tinterval[1] * ng)
        noised1 = noised1[tmin:tmax]
        noised2 = noised2[tmin:tmax]
        expect1 = expect1[tmin:tmax]
        expect2 = expect2[tmin:tmax]
        tsteps = tsteps[tmin : tmax + 1]
        ng = len(noised1)

        expect1 = torch.nn.functional.normalize(expect1, dim=-1)
        expect2 = torch.nn.functional.normalize(expect2, dim=-1)

        cfg = self.conf.model.sampler.cfg
        self.model.eval()

        # Estimate distances
        radius = tsteps * (dim**0.5)
        dmax = 0
        dmin = torch.inf
        xpre = None
        for batch in self.progbar(dl_train):
            # Prepare
            if len(batch) >= 3:
                idx, xtrain, ytrain = batch[:3]
            else:
                raise NotImplementedError
            # Do
            xtrain = rearrange(xtrain, "b c h w -> b (c h w)")
            if xpre is not None:
                d = tops.pairwise_distance_matrix(xpre, xtrain, mode="euc")
                dmin = min(dmin, d.min().item())
                dmax = max(dmax, d.max().item())
            xpre = xtrain.clone()

        print(tsteps.tolist())
        print(dmin, dmax)
        cond1 = (2 * radius < dmin).float()
        print(cond1.tolist(), cond1.mean().item())
        cond2 = (radius > dmax).float()
        print(cond2.tolist(), cond2.mean().item())
        sys.exit()

        # Sort and get correct indices
        ids = torch.argsort(all_sim, dim=-1, descending=True)
        ids = ids[:, :top_k_attrib]
        ret_idx = []
        for i in range(len(ids)):
            ret_idx.append(all_idx[ids[i]])
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
