import sys, os
import torch

from utils import print_utils


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device

    @torch.inference_mode()
    def run(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        extra,
        top_k_attrib,
    ):
        # Directly get it
        vals = extra["softmax"]

        # Sort and get correct indices
        ids = torch.argsort(vals, dim=-1, descending=True)
        ids = ids[:, :top_k_attrib]
        return ids
