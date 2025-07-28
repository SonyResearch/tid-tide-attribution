import sys, os
import torch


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

    def run(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        extra,
        top_k_attrib,
    ):
        ds_train = dl_train.dataset
        with torch.inference_mode():
            vals = torch.rand(len(samp_gen_attrib_x), len(ds_train))
            ids = torch.argsort(vals, dim=-1, descending=True)
        return ids[:, :top_k_attrib]
