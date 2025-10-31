import sys, os
import torch
from einops import rearrange, repeat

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
        batchsize=32,
        tau=3,
        tinterval=[0, 1],
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batchsize = batchsize
        self.tau = tau
        self.tinterval = tinterval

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
        # Dataloader with our batch size
        ds_train = dl_train.dataset
        # ds_train.set_num_datapoints(1000)
        dl_train = torch.utils.data.DataLoader(
            ds_train,
            batch_size=self.batchsize,
            shuffle=False,
            num_workers=8,
            drop_last=False,
            persistent_workers=False,
            pin_memory=True,
        )
        dl_train = self.fabric.setup_dataloaders(dl_train)

        dd = {}
        for batch in self.progbar(dl_train):
            idx, x, y = batch
            for i in range(y.size(0)):
                s = ""
                for j in range(y.size(1)):
                    s += str(int(y[i, j].item()))
                if s not in dd:
                    dd[s] = 1
                else:
                    dd[s] += 1
        count = {}
        for key, val in dd.items():
            if val not in count:
                count[val] = 1
            else:
                count[val] += 1
        keys = list(count.keys())
        keys.sort()
        for k in keys:
            print(f"{k}: {count[k]}")
        sys.exit()

        # Get items we need
        xgen = rearrange(samp_gen_attrib_x, "bg c h w -> bg 1 1 c h w")
        # ygen = samp_gen_attrib_y
        ngen1 = rearrange(extra["noised1"], "bg ng c h w -> bg ng 1 c h w")
        ngen2 = rearrange(extra["noised2"], "bg ng c h w -> bg ng 1 c h w")
        egen1 = rearrange(extra["expect1"], "bg ng c h w -> bg ng 1 (c h w)")
        egen2 = rearrange(extra["expect2"], "bg ng c h w -> bg ng 1 (c h w)")
        tsteps = extra["t_steps"][0, :-1]  # bg,ng+1 -> ng
        bg, ng = egen2.size()[:2]  # always discard last step (using egen2)

        # # Preliminary
        # prev = None
        # dmin = torch.inf
        # dmax = 0
        # for batch in self.progbar(dl_train):
        #     if len(batch) >= 3:
        #         idx, xtrain, ytrain = batch[:3]
        #     else:
        #         raise NotImplementedError
        #     xtrain = rearrange(xtrain, "bt c h w -> bt (c h w)")
        #     if prev is not None:
        #         d = tops.pairwise_distance_matrix(prev, xtrain, mode="euc")
        #         dmin = min(dmin, d.min().item())
        #         dmax = max(dmax, d.max().item())
        #     prev = xtrain.clone()
        # radius = tsteps * (prev.size(-1) ** 0.5)
        # print(radius)
        # print(dmin, dmax)
        # print((radius <= dmin).float().mean(), (radius >= dmax).float().mean())
        # sys.exit()

        # Select t interval
        tmin = int(self.tinterval[0] * ng)
        tmax = int(self.tinterval[1] * ng)
        ngen1 = ngen1[:, tmin:tmax]
        ngen2 = ngen2[:, tmin:tmax]
        egen1 = egen1[:, tmin:tmax]
        egen2 = egen2[:, tmin:tmax]
        tsteps = tsteps[tmin : tmax + 1]
        ng = egen2.size(1)

        # Prepare for looping
        cfg = self.conf.model.sampler.cfg
        self.model.eval()

        # Loop generated samples
        ret_idx = []
        export_dist = []
        export_sim = []
        export_err = []
        for i in range(bg):
            desc = f"Sample {i+1:2d}/{bg:2d}"
            # Loop training data
            all_idx = []
            all_dist = []
            all_sim = []
            all_err = []
            for batch in self.progbar(dl_train, desc=desc):
                # Prepare
                if len(batch) >= 3:
                    idx, xtrain, ytrain = batch[:3]
                else:
                    raise NotImplementedError
                bt = len(idx)
                xtrain = rearrange(xtrain, "bt c h w -> 1 bt c h w")
                ytrain = repeat(ytrain, "bt d -> ng bt d", ng=ng)
                ytrain = rearrange(ytrain, "ng bt d -> (ng bt) d")
                # Get predictions
                dist = []
                sim = []
                errs = []
                for ngen, egen, tstep in [
                    (ngen1[i], egen1[i], tsteps[:-1]),
                    (ngen2[i], egen2[i], tsteps[1:]),
                ]:
                    ntrain = ngen - xgen[i] + xtrain  # ng,bt,c,h,w
                    ntrain = rearrange(ntrain, "ng bt c h w -> (ng bt) c h w")
                    tstep_ = rearrange(tstep, "ng -> ng 1")
                    tstep = rearrange(
                        repeat(tstep, "ng -> ng bt", bt=bt), "ng bt -> (ng bt)"
                    )
                    etrain = cfg * self.model(ntrain, tstep, y=ytrain)
                    etrain += (1 - cfg) * self.model(ntrain, tstep)
                    etrain = rearrange(etrain, "(ng bt) c h w -> ng bt (c h w)", bt=bt)
                    d = (egen - etrain).pow(2).sum(-1)
                    # err = (
                    #     (rearrange(xtrain, "1 bt c h w -> 1 bt (c h w)") - etrain)
                    #     .pow(2)
                    #     .sum(-1)
                    # ) / tstep_
                    # err = etrain.pow(2).sum(-1) + 1e-4
                    err = repeat(
                        xtrain.var((-1, -2, -3)) + 1e-4, "1 bt -> ng bt", ng=ng
                    )
                    s = (
                        torch.nn.functional.normalize(egen[i], dim=-1)
                        * torch.nn.functional.normalize(etrain, dim=-1)
                    ).sum(-1)
                    # Append ng
                    dist.append(d)
                    sim.append(s)
                    errs.append(err)
                dist = torch.stack(dist, dim=0)
                dist = rearrange(dist, "k ng bt -> (ng k) bt")
                sim = torch.stack(sim, dim=0)
                sim = rearrange(sim, "k ng bt -> (ng k) bt")
                errs = torch.stack(errs, dim=0)
                errs = rearrange(errs, "k ng bt -> (ng k) bt")
                # Append bt
                all_idx.append(idx)
                all_dist.append(dist)
                all_sim.append(sim)
                all_err.append(errs)
                if len(all_dist) >= 40:
                    break
            all_idx = torch.cat(all_idx, dim=0)  # bt
            all_dist = torch.cat(all_dist, dim=-1)  # ng,bt
            all_sim = torch.cat(all_sim, dim=-1)
            all_err = torch.cat(all_err, dim=-1)

            # Softmax and average

            export_sim.append(all_sim.cpu())
            export_dist.append(all_dist.cpu())
            export_err.append(all_err.cpu())
            if i >= 2:
                export_sim = torch.stack(export_sim, dim=0)
                export_dist = torch.stack(export_dist, dim=0)
                export_err = torch.stack(export_err, dim=0)
                torch.save([export_sim, export_dist, export_err], "erase.pt")
                sys.exit()

            all_sim = (all_sim / self.tau).softmax(-1)
            all_sim = all_sim.mean(0)  # bt
            # Collect indices
            isort = all_sim.argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort].cpu())
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
