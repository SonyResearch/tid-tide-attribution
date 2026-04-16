import sys, os
import torch
from einops import rearrange, repeat
from copy import deepcopy

from utils import print_utils


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        approaches={
            # "ssis": 10,
            # "das": 7,
            # "dtrak": 6,
            "dino": 5,
            "clip": 5,
            "cond": 3,
            # "finf": 2,
        },
        normtype="ranks",  # "ranks", "hi-lo"
        eps=1e-9,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        fn_base, _ = os.path.splitext(os.path.basename(__file__))
        self.path = method_path.replace("_" + fn_base, "_???")
        self.device = device
        self.eps = eps

        self.approaches = approaches
        self.normtype = normtype

        self.progbar = lambda it, desc=None: print_utils.myprogbar(
            it, desc=desc, leave=True, doit=self.fabric.is_global_zero
        )

    ###########################################################################

    @torch.inference_mode()
    def run(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        extra,
        top_k_attrib,
    ):
        # Load data
        print("Load scores...")
        all_idx = None
        idx_map = {}
        all_scores = []
        all_weights = []
        for approach, weight in self.approaches.items():
            path = self.path.replace("???", approach)
            fn = os.path.join(path, "attrib-ids_all.pt")
            _, idx, scores = torch.load(fn, weights_only=True, map_location="cpu")
            print("\t", approach, idx.size(), scores.size())
            if all_idx is None:
                all_idx = idx.clone()
                for i, k in enumerate(idx.tolist()):
                    idx_map[k] = i
                all_scores.append(scores)
            else:
                indices = []
                for k in idx.tolist():
                    indices.append(idx_map[k])
                all_scores.append(scores[:, indices])
            all_weights.append(weight)
        assert idx is not None
        all_scores = torch.stack(all_scores, dim=0)
        weights = torch.FloatTensor(all_weights).view(-1, 1, 1)

        # Normalize
        print("Normalize...")
        if self.normtype == "ranks":
            ranks = torch.zeros_like(all_scores).long()
            for i in range(ranks.size(0)):
                for j in range(ranks.size(1)):
                    indices = torch.argsort(all_scores[i, j], descending=True)
                    ranks[i, j, indices] = torch.arange(1, ranks.size(2) + 1)
            scores = all_scores.size(-1) - ranks.float()
            scores /= scores.amax(-1, keepdim=True) + self.eps
        elif self.normtype == "hi-lo":
            lo = torch.quantile(all_scores, 0.05, dim=-1, keepdim=True)
            hi = torch.quantile(all_scores, 0.95, dim=-1, keepdim=True)
            scores = (all_scores - lo) / (hi - lo + self.eps)
        else:
            raise NotImplementedError

        # Weight
        scores = (weights * scores).sum(0)

        # Sort and get correct indices
        ids = torch.argsort(scores, dim=-1, descending=True)
        ids = ids[:, :top_k_attrib]
        ret_idx = []
        for i in range(len(ids)):
            ret_idx.append(all_idx[ids[i]])
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx, all_idx, scores

    ###########################################################################
