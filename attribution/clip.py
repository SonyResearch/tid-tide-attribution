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
            all_idx.append(idx)
            all_sim.append(sim)
        all_idx = torch.cat(all_idx, dim=0)
        all_sim = torch.cat(all_sim, dim=-1)

        # Gather across ranks so top-k is computed over the full training set.
        local_n = all_idx.shape[0]
        local_n_t = torch.tensor([local_n], device=self.device, dtype=torch.long)
        all_n = self.fabric.all_gather(local_n_t).flatten()
        max_n = int(all_n.max().item()) if all_n.numel() > 0 else 0

        if local_n < max_n:
            pad_n = max_n - local_n
            pad_idx = torch.full((pad_n,), -1, device=self.device, dtype=all_idx.dtype)
            pad_sim = torch.full(
                (all_sim.shape[0], pad_n),
                -1.0e9,
                device=self.device,
                dtype=all_sim.dtype,
            )
            all_idx = torch.cat([all_idx, pad_idx], dim=0)
            all_sim = torch.cat([all_sim, pad_sim], dim=-1)

        gathered_idx = self.fabric.all_gather(all_idx)
        gathered_sim = self.fabric.all_gather(all_sim)

        idx_parts = []
        sim_parts = []
        for i in range(gathered_idx.shape[0]):
            n_i = int(all_n[i].item())
            if n_i == 0:
                continue
            idx_parts.append(gathered_idx[i][:n_i])
            sim_parts.append(gathered_sim[i][:, :n_i])

        all_idx = torch.cat(idx_parts, dim=0) if idx_parts else all_idx[:0]
        all_sim = torch.cat(sim_parts, dim=-1) if sim_parts else all_sim[:, :0]

        self.fabric.print(
            f"  [gathered {all_idx.shape[0]} indices and {all_sim.shape[1]} sims across ranks]"
        )

        # Sort and get correct indices
        ids = torch.argsort(all_sim, dim=-1, descending=True)
        ids = ids[:, :top_k_attrib]
        ret_idx = []
        for i in range(len(ids)):
            ret_idx.append(all_idx[ids[i]])
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx.cpu(), all_idx.cpu(), all_sim.cpu()
