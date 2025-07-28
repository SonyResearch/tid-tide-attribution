import sys, os
import torch
from einops import rearrange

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
            xgen = rearrange(samp_gen_attrib_x, "b c h w -> b (c h w)")
            xgen = torch.nn.functional.normalize(xgen, dim=-1)
            sim = None

            for batch in progbar(dl_train):
                if len(batch) == 2:
                    idx, x = batch
                    y = None
                elif len(batch) >= 3:
                    idx, x, y = batch[:3]
                else:
                    raise NotImplementedError
                x = rearrange(x, "b c h w -> b (c h w)")
                x = torch.nn.functional.normalize(x, dim=-1)
                s = torch.matmul(xgen, x.T)
                if sim is None:
                    sim = s.cpu()
                else:
                    sim = torch.cat([sim, s.cpu()], dim=1)

            ids = torch.argsort(sim, dim=-1, descending=True)
        return ids[:, :top_k_attrib]
