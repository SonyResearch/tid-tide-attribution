import sys, os
import torch

from utils import print_utils
from lib import tensor_ops as tops
from lib import lib_clip


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        cache_dir="pointer_to/cache/",
    ):
        self.conf = conf
        self.fabric = fabric
        self.method_path = method_path
        self.device = device

        self.model, self.preproc = lib_clip.get_model(
            model_device=self.device, cache_dir=cache_dir
        )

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

        xgen = ds_train.denormalize(samp_gen_attrib_x)
        xgen = lib_clip.get_features(self.model, self.preproc, xgen)

        all_idx = []
        all_sim = []

        for batch in self.progbar(dl_train):
            if len(batch) >= 3:
                idx, xtrain, ytrain = batch[:3]
            else:
                raise NotImplementedError
            xtrain = ds_train.denormalize(xtrain)
            xtrain = lib_clip.get_features(self.model, self.preproc, xtrain)
            sim = tops.pairwise_distance_matrix(xgen, xtrain, mode="cossim")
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
        return ret_idx, all_idx, all_sim
