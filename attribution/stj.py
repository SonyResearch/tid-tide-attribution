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
        hpars=[0.5, 1],
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size
        self.alpha, self.beta = hpars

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
        # Data loader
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

        # Get info we need
        # xgen = rearrange(samp_gen_attrib_x, "bg c h w -> 1 bg (c h w)")
        ygen = rearrange(samp_gen_attrib_y, "bg d -> bg d")
        noised1 = rearrange(extra["noised1"], "bg n c h w -> n bg (c h w)")
        noised2 = rearrange(extra["noised2"], "bg n c h w -> n bg (c h w)")
        tsteps = extra["t_steps"][0][:-1]  # n
        tsteps1 = tsteps
        tsteps2 = tsteps[1:]
        noised = torch.cat([noised1, noised2], dim=0)
        tsteps = torch.cat([tsteps1, tsteps2], dim=0)
        n, bg, d = noised.size()
        radius = tsteps * (d**0.5)
        # sigma = tsteps * ((2**0.5) / 2) ; var = tsteps.pow(2) / 2

        # Prepare for loop
        noised = rearrange(noised, "n bg d -> (n bg) d")
        radius = rearrange(radius, "n -> n 1 1")

        # Loop generated intances
        all_idx = []
        all_xdist = []
        all_ysim = []
        for batch in self.progbar(dl_train):
            idx, xtrain, ytrain = batch[:3]
            xt = rearrange(xtrain, "bt c h w -> bt (c h w)")
            yt = ytrain
            # sim x
            xdist = tops.pairwise_distance_matrix(noised, xt, mode="euc")
            xdist = rearrange(xdist, "(n bg) bt -> n bg bt", n=n)
            xdist = (xdist - radius).abs()
            # sim y
            ysim = tops.pairwise_distance_matrix(ygen, yt, mode="cossim")
            ysim = (self.alpha + ysim.clamp(min=0)) / (self.alpha + 1)
            # Append
            all_idx.append(idx.cpu())
            all_xdist.append(xdist.cpu())
            all_ysim.append(ysim.cpu())
        all_idx = torch.cat(all_idx, dim=0)  # n
        all_xdist = torch.cat(all_xdist, dim=-1)  # n,bg,bT
        all_ysim = torch.cat(all_ysim, dim=-1)  # bg,bT

        # Finalize
        self.fabric.print("Finalize...")
        all_xsim = (1 + all_xdist.argsort(-1, descending=True)) / all_xdist.size(-1)
        all_xsim = all_xsim.mean(0) ** self.beta
        all_sim = all_xsim * all_ysim

        # Sort and get correct indices
        ids = torch.argsort(all_sim, dim=-1, descending=True)
        ids = ids[:, :top_k_attrib]
        ret_idx = []
        for i in range(len(ids)):
            ret_idx.append(all_idx[ids[i]])
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
