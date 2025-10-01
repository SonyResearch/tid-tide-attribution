import sys, os
import torch
from einops import rearrange, repeat

from utils import print_utils
from lib import tensor_ops as tops
from utils import image_utils


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        batchsize=1,
        tau=1,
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

    def run(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        extra,
        top_k_attrib,
    ):
        dl_train = torch.utils.data.DataLoader(
            dl_train.dataset,
            batch_size=self.batchsize,
            shuffle=False,
            num_workers=8,
            drop_last=False,
            persistent_workers=False,
            pin_memory=True,
        )
        dl_train = self.fabric.setup_dataloaders(dl_train)
        progbar = lambda it, desc=None: print_utils.myprogbar(
            it, desc=desc, leave=True, doit=self.fabric.is_global_zero
        )

        with torch.inference_mode():
            xgen = rearrange(samp_gen_attrib_x, "bg c h w -> 1 bg 1 c h w")
            # ygen = samp_gen_attrib_y
            noised1 = rearrange(extra["noised1"], "bg ng c h w -> ng bg 1 c h w")
            noised2 = rearrange(extra["noised2"], "bg ng c h w -> ng bg 1 c h w")
            noised2 = torch.cat([noised2, noised1[-1:]], dim=0)
            expect1 = rearrange(extra["expect1"], "bg ng c h w -> ng bg 1 c h w")
            expect2 = rearrange(extra["expect2"], "bg ng c h w -> ng bg 1 c h w")
            expect2 = torch.cat([expect2, expect1[-1:]], dim=0)
            tsteps = extra["t_steps"][0]  # bg,ng+1 -> ng+1

            egen = (expect1 + expect2).cpu() / 2

            tmin = int(self.tinterval[0] * len(egen))
            tmax = int(self.tinterval[1] * len(egen))
            noised1 = noised1[tmin:tmax]
            noised2 = noised2[tmin:tmax]
            egen = egen[tmin:tmax]
            tsteps = tsteps[tmin : tmax + 1]

            ng, bg = egen.size()[:2]
            cfg = self.conf.model.sampler.cfg
            self.model.eval()

            # Get train expectations
            all_idx = []
            all_etrain = []
            for batch in progbar(dl_train):
                # Prepare
                if len(batch) >= 3:
                    idx, xtrain, ytrain = batch[:3]
                else:
                    raise NotImplementedError
                bt = len(idx)
                xtrain = repeat(xtrain, "bt c h w -> ng bg bt c h w", ng=ng, bg=bg)
                ytrain = repeat(ytrain, "bt d -> ng bg bt d", ng=ng, bg=bg)
                # Get expect pred
                etrain = torch.zeros_like(xtrain)
                for noised, tstep in [(noised1, tsteps[:-1]), (noised2, tsteps[1:])]:
                    ntrain = xtrain + (noised - xgen)  # ng,bg,bt,c,h,w
                    ntrain = rearrange(ntrain, "ng bg bt c h w -> (ng bg bt) c h w")
                    tstep = repeat(tstep, "ng -> ng bg bt", bg=bg, bt=bt)
                    tstep = rearrange(tstep, "ng bg bt -> (ng bg bt)")
                    ytra = rearrange(ytrain, "ng bg bt d -> (ng bg bt) d")
                    aux = cfg * self.model(ntrain, tstep, y=ytra)
                    aux += (1 - cfg) * self.model(ntrain, tstep)
                    etrain += 0.5 * rearrange(
                        aux, "(ng bg bt) c h w -> ng bg bt c h w", ng=ng, bg=bg
                    )
                all_idx.append(idx.cpu())
                all_etrain.append(etrain.cpu())
                # """
                if len(all_idx) >= 10:
                    break
                # """
            idx = torch.cat(all_idx, dim=0)
            etrain = torch.cat(all_etrain, dim=2)  # ng,bg,bt,c,h,w
            del all_etrain
            # """
            aux1 = (etrain[:, :, 7] + 1) / 2
            aux1 = rearrange(aux1, "n b c h w -> (b n) c h w")
            aux2 = (egen[:, :, 0] + 1) / 2
            aux2 = rearrange(aux2, "n b c h w -> (b n) c h w")
            image_utils.save_image_grid(aux1, "img1.png", ncols=ng)
            image_utils.save_image_grid(aux2, "img2.png", ncols=ng)
            sys.exit()
            # """

            # Difference
            egen = rearrange(egen, "ng bg 1 c h w -> ng bg 1 (c h w)")
            etrain = rearrange(etrain, "ng bg bt c h w -> ng bg bt (c h w)")
            sigma2 = etrain.var(dim=2, keepdim=True) + 1e-5
            scores = -((egen - etrain).pow(2) / (2 * sigma2)).mean(-1)  # ng,bg,bt

            # Softmax & average
            scores = (scores / self.tau).softmax(dim=-1).mean(0)

            # Sort and get correct indices
            ids = torch.argsort(scores, dim=-1, descending=True)
            ids = ids[:, :top_k_attrib]
            ret_idx = []
            for i in range(len(ids)):
                ret_idx.append(idx[ids[i]])
            ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
