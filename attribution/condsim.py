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
        eps=1e-8,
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
            dist = None

            for batch in progbar(dl_train):
                if len(batch) >= 3:
                    idx, x, y = batch[:3]
                else:
                    raise NotImplementedError
                d = tops.pairwise_distance_matrix(ygen, y, mode="sqeuc")
                d += self.eps * torch.rand_like(d)
                if dist is None:
                    dist = d.cpu()
                else:
                    dist = torch.cat([dist, d.cpu()], dim=1)

            ids = torch.argsort(dist, dim=-1, descending=False)
        return ids[:, :top_k_attrib]
