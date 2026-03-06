import sys, os
import torch
from einops import rearrange
import lpips, warnings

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
        alpha=0.5,
        beta=20,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.alpha = alpha
        self.beta = beta
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.lpips_loss = lpips.LPIPS().to(fabric.device)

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
            xgen = samp_gen_attrib_x
            ygen = samp_gen_attrib_y
            all_idx = []
            all_sim = []

            for batch in progbar(dl_train):
                if len(batch) >= 3:
                    idx, x, y = batch[:3]
                else:
                    raise NotImplementedError
                sy = tops.pairwise_distance_matrix(ygen, y, mode="cossim").clamp(min=0)
                sy = (self.alpha + sy) / (self.alpha + 1)
                sx = torch.zeros(len(xgen), len(x), device=x.device)
                for i in range(sx.size(0)):
                    for j in range(sx.size(1)):
                        sx[i, j] = self.lpips_loss(xgen[i : i + 1], x[j : j + 1])
                sx = torch.exp(-self.beta * sx)
                all_idx.append(idx.cpu())
                all_sim.append((sy * sx).cpu())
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
