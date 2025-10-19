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
        batchsize=128,
        alpha=0.4,
        tau=1,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batchsize = batchsize
        self.alpha = alpha
        self.tau = tau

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
        ygen = rearrange(samp_gen_attrib_y, "bg d -> bg 1 d")
        ngen1 = rearrange(extra["noised1"], "bg ng c h w -> bg ng 1 (c h w)")
        ngen1 = ngen1[:, 0]
        bg = len(ngen1)

        # Prepare for looping
        ygen = torch.nn.functional.normalize(ygen, dim=-1)
        ngen1 = torch.nn.functional.normalize(ngen1, dim=-1)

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
                xtrain = rearrange(xtrain, "bt c h w -> bt (c h w)")
                xtrain = torch.nn.functional.normalize(xtrain, dim=-1)
                ytrain = torch.nn.functional.normalize(ytrain, dim=-1)
                # Sim prompt
                sim_y = (ygen[i] * ytrain).sum(-1).clamp(min=0)
                sim_y = 1 - self.alpha + self.alpha * sim_y
                # Sim image
                sim_x = (ngen1[i] * xtrain).sum(-1)
                # Append
                all_idx.append(idx)
                all_sim.append(sim_x * sim_y)
            all_idx = torch.cat(all_idx, dim=0)  # bt
            all_sim = torch.cat(all_sim, dim=0)  # bt
            # Softmax and average
            all_sim = (all_sim / self.tau).softmax(0)  # bt
            # Collect indices
            isort = all_sim.argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort].cpu())
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
