import sys, os
import torch
from einops import rearrange, repeat

from utils import print_utils
from lib import tensor_ops as tops

torch.set_printoptions(precision=3, edgeitems=4, linewidth=140)


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        tau=0.1,
        tinterval=[0, 0.6],
        tdown=None,
        w=1,
        eps=1e-4,
    ):
        assert tinterval[1] >= tinterval[0] and tinterval[0] >= 0 and tinterval[1] <= 1

        self.conf = conf
        self.cfg = self.conf.model.sampler.cfg
        self.fabric = fabric
        self.model = model
        self.model.eval()
        self.method_path = method_path
        self.device = device
        self.tau = tau
        self.tinterval = torch.FloatTensor(tinterval)
        self.tdown = 1 if tdown is None else max(1, int(tdown))
        self.w = w
        self.eps = eps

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
        # Get items we need
        ngen1 = rearrange(extra["noised1"], "bg ng c h w -> bg ng 1 c h w")
        bg, ng = ngen1.size()[:2]

        # Select t interval
        tmin, tmax = (self.tinterval * (ng - 1)).long().tolist()
        tmax += 1 if tmax == tmin else 0
        t = torch.arange(tmin, tmax, self.tdown)
        ngen1 = ngen1[:, t]
        ng = len(t)

        # Loop generated samples
        print("Loop...")
        ret_idx = []
        for i in range(bg):
            desc = f"Sample {i+1:2d}/{bg:2d}"
            # Loop training data
            all_idx = []
            all_sim = []
            for batch in self.progbar(dl_train, desc=desc):
                idx, xtrain, ytrain = batch[:3]
                bt = len(idx)
                xtra = rearrange(xtrain, "bt c h w -> 1 bt c h w")
                # Similarity
                sim = tops.cosine_similarity(
                    ngen1[i, 1:] - ngen1[i, :-1], xtra - ngen1[i, :-1], dim=(-1, -2, -3)
                )
                # print()
                # print(sim[:, 10:20])
                # input()
                # sim = sim.mean(0)
                # Append bt
                all_idx.append(idx)
                all_sim.append(sim)
            all_idx = torch.cat(all_idx, dim=0)  # bt
            all_sim = torch.cat(all_sim, dim=-1)  # ng,bt
            # Softmax and tau
            all_sim = (all_sim / self.tau).softmax(-1).mean(0)
            # Collect indices
            isort = all_sim.argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort].cpu())
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
