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
        device="cuda",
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
        self.model.mark_forward_method("attribute")
        self.model.eval()
        idx = torch.tensor(len(samp_gen_attrib_x)).to(
            self.device
        )  # WARNING: These may not be the real image ids!

        with torch.inference_mode():
            scores = self.model.attribute(samp_gen_attrib_x, samp_gen_attrib_y, idx)
            print(scores.shape)
            # print(torch.sort(scores[0], dim=-1, descending=True)[:100])

            # Sort and get correct indices
            ids = torch.argsort(scores, dim=-1, descending=True)
            ids = ids[:, :top_k_attrib]
            ret_idx = []
            for i in range(len(ids)):
                ret_idx.append(idx[ids[i]])
            ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
