import sys, os
import torch
from einops import rearrange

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
        eps=1e-5,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.eps = eps

    def run(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        extra,
        top_k_attrib,
    ):
        progbar = lambda it, desc=None: print_utils.myprogbar(
            it, desc=desc, leave=True, doit=self.fabric.is_global_zero
        )

        with torch.inference_mode():
            ygen = samp_gen_attrib_y
            all_idx = []
            all_scores = []

            for batch in progbar(dl_train):
                if len(batch) >= 3:
                    idx, x, y = batch[:3]
                else:
                    raise NotImplementedError
                s = tops.pairwise_distance_matrix(ygen, y, mode="cossim")
                s = s.clamp(min=0)
                s += self.eps * torch.randn_like(s)
                all_idx.append(idx.cpu())
                all_scores.append(s.cpu())
            all_idx = torch.cat(all_idx, dim=0)
            all_scores = torch.cat(all_scores, dim=-1)

            # Sort and get correct indices
            ids = torch.argsort(all_scores, dim=-1, descending=True)
            ids = ids[:, :top_k_attrib]
            ret_idx = []
            for i in range(len(ids)):
                ret_idx.append(all_idx[ids[i]])
            ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
