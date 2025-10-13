import sys, os
import torch
from einops import rearrange, repeat

from utils import print_utils
from lib import tensor_ops as tops

# from utils import image_utils


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        batchsize=128,
        alpha=0.5,
        tinterval=[0.05, 0.66],
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batchsize = batchsize
        self.alpha = alpha
        self.tinterval = tinterval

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
        progbar = lambda it, desc=None: print_utils.myprogbar(
            it, desc=desc, leave=True, doit=self.fabric.is_global_zero
        )

        xgen = rearrange(samp_gen_attrib_x, "bg c h w -> bg (c h w)")
        ygen = samp_gen_attrib_y
        noised1 = rearrange(extra["noised1"], "bg ng c h w -> ng bg (c h w)")
        noised2 = rearrange(extra["noised2"], "bg ng c h w -> ng bg (c h w)")
        expect1 = rearrange(extra["expect1"], "bg ng c h w -> ng bg (c h w)")
        expect2 = rearrange(extra["expect2"], "bg ng c h w -> ng bg (c h w)")
        tsteps = rearrange(extra["t_steps"], "bg ng -> ng bg 1")[:-1]

        score1 = (noised1 - expect1) / tsteps
        score2 = 0.5 * score1[:-1] + 0.5 * (noised2 - expect2) / tsteps[1:]

        ng = len(tsteps) - 1  # Always discard last step
        tmin = int(self.tinterval[0] * ng)
        tmax = int(self.tinterval[1] * ng)
        noised = noised1[tmin:tmax]
        score = -score2[tmin:tmax]  # Neg is important
        ng = len(score)

        noised = rearrange(noised, "ng bg d -> ng bg 1 d")
        score = rearrange(score, "ng bg d -> ng bg 1 d")
        score = torch.nn.functional.normalize(score, dim=-1)
        self.model.eval()

        # Get train expectations
        all_idx = []
        all_sims = []
        for batch in progbar(dl_train):
            # Prepare
            if len(batch) >= 3:
                idx, xtrain, ytrain = batch[:3]
            else:
                raise NotImplementedError
            xtrain = rearrange(xtrain, "bt c h w -> 1 1 bt (c h w)")
            # Sim prompt
            sim_y = tops.pairwise_distance_matrix(ygen, ytrain, mode="cossim")  # bg,bt
            sim_y = rearrange(sim_y, "bg bt -> 1 bg bt")
            sim_y = self.alpha * sim_y.clamp(min=0) + 1 - self.alpha
            # Sim trajectory
            aux = xtrain - noised  # ng,bg,bt,d
            aux = torch.nn.functional.normalize(aux, dim=-1)
            sim_x = (score * aux).sum(-1)  # ng,bg,bt
            # Sim
            sim = sim_y * sim_x
            # Append
            all_idx.append(idx.cpu())
            all_sims.append(sim.cpu())
        all_idx = torch.cat(all_idx, dim=0)
        all_sims = torch.cat(all_sims, dim=-1)  # ng,bg,bt

        # Get best across ng
        self.fabric.print("Run selection...")
        all_sims = all_sims.size(-1) - all_sims.argsort(-1, descending=True).float().min(0)[0]
        all_sims -= torch.rand_like(all_sims)

        # Sort and get correct indices
        ids = torch.argsort(all_sims, dim=-1, descending=True)
        ids = ids[:, :top_k_attrib]
        ret_idx = []
        for i in range(len(ids)):
            ret_idx.append(all_idx[ids[i]])
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
