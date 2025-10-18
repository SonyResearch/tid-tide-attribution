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

        egen1 = rearrange(extra["expect1"], "bg ng c h w -> bg ng 1 (c h w)")
        egen2 = rearrange(extra["expect2"], "bg ng c h w -> bg ng 1 (c h w)")
        bg, ng = egen2.size()[:2]  # always discard last step

        tmin = int(self.tinterval[0] * ng)
        tmax = int(self.tinterval[1] * ng)
        egen1 = egen1[:, tmin:tmax]
        egen2 = egen2[:, tmin:tmax]
        ng = egen2.size(1)

        ygen = repeat(samp_gen_attrib_y, "bg d -> bg ng 1 d", ng=ng)
        ygen = torch.nn.functional.normalize(ygen, dim=-1)
        egen1 = torch.nn.functional.normalize(egen1, dim=-1)
        egen2 = torch.nn.functional.normalize(egen2, dim=-1)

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
                xtrain = rearrange(xtrain, "bt c h w -> 1 bt (c h w)")
                xtrain = torch.nn.functional.normalize(xtrain, dim=-1)
                ytrain = rearrange(ytrain, "bt d -> 1 bt d")
                ytrain = torch.nn.functional.normalize(ytrain, dim=-1)
                # Get predictions
                sim = torch.maximum(
                    (egen2[i] * xtrain).sum(-1), (egen1[i] * xtrain).sum(-1)
                )
                sim *= 0.4 * (ygen[i] * ytrain).sum(-1) + 0.6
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
