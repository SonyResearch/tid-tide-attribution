import sys, os
import torch

from utils import print_utils
from lib import tensor_ops as tops
from lib import lib_dinov2


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        alpha=0.5,
        beta=0.5,
    ):
        self.conf = conf
        self.fabric = fabric
        self.method_path = method_path
        self.device = device
        self.alpha = alpha
        self.beta = beta

        self.model = lib_dinov2.get_model(device=self.device)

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
        ds_train = dl_train.dataset

        ygen = samp_gen_attrib_y

        xgen = ds_train.denormalize(samp_gen_attrib_x)
        xgen = lib_dinov2.get_features(self.model, xgen)

        all_idx = []
        all_sim = []

        for batch in self.progbar(dl_train):
            if len(batch) >= 3:
                idx, xtrain, ytrain = batch[:3]
            else:
                raise NotImplementedError
            sim_y = tops.pairwise_distance_matrix(ygen, ytrain, mode="cossim")
            sim_y = self.alpha * sim_y.clamp(min=0) + 1 - self.alpha
            xtrain = ds_train.denormalize(xtrain)
            xtrain = lib_dinov2.get_features(self.model, xtrain)
            sim_x = tops.pairwise_distance_matrix(xgen, xtrain, mode="cossim")
            sim_x = self.beta * sim_x.clamp(min=0) + 1 - self.beta
            sim = sim_y * sim_x
            all_idx.append(idx.cpu())
            all_sim.append(sim.cpu())
        all_idx = torch.cat(all_idx, dim=0)
        all_sim = torch.cat(all_sim, dim=-1)

        # Sort and get correct indices
        ids = torch.argsort(all_sim, dim=-1, descending=True)
        ids = ids[:, :top_k_attrib]
        ret_idx = []
        for i in range(len(ids)):
            ret_idx.append(all_idx[ids[i]])
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
