import sys, os
import torch
from einops import rearrange, repeat

from utils import print_utils, image_utils
from lib import tensor_ops as tops


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        tinterval=[0, 0.55],
        tdown=None,
        lr=0.02,
        niters=5000,
    ):
        assert tinterval[1] >= tinterval[0] and tinterval[0] >= 0 and tinterval[1] <= 1

        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.tinterval = torch.FloatTensor(tinterval)
        self.tdown = 1 if tdown is None else max(1, int(tdown))
        self.lr = lr
        self.niters = niters

        self.progbar = lambda it, desc=None: print_utils.myprogbar(
            it, desc=desc, leave=True, doit=self.fabric.is_global_zero
        )

    def run(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        extra,
        top_k_attrib,
    ):
        size_c, size_h, size_w = samp_gen_attrib_x.size()[1:]

        # Get data
        xgen = rearrange(extra["expect1"], "b n c h w -> b n (c h w)")
        tmin, tmax = (self.tinterval * xgen.size(1)).long().tolist()
        tmax += 1 if tmax == tmin else 0
        t = torch.arange(tmin, tmax, self.tdown)
        xgen = xgen[:, t]
        all_idx = []
        xtrain = []
        for batch in self.progbar(dl_train, desc="Get dataset"):
            idx, x, y = batch[:3]
            all_idx.append(idx)
            xtrain.append(rearrange(x, "b c h w -> b (c h w)"))
            # if len(xtrain) > 10:
            #     break
        all_idx = torch.cat(all_idx, dim=0)
        xtrain = torch.cat(xtrain, dim=0)

        # Declare model
        class Model(torch.nn.Module):
            def __init__(self, ng, bt):
                super().__init__()
                self.weights = torch.nn.Parameter(torch.zeros(bt, ng))

            def get_weights(self, collapse=True):
                aux = self.weights.softmax(0)
                if collapse:
                    aux = aux.mean(1)
                return aux

            def forward(self, xtrain):
                w = self.get_weights(collapse=False)
                w = rearrange(w, "b n -> b n 1")
                xt = rearrange(xtrain, "b d -> b 1 d")
                xp = (w * xt).sum(0)
                return xp

        # Loop generated samples
        ret_idx = []
        all_viz = None
        for i in range(len(xgen)):
            xg = xgen[i]
            # Reset model & optim
            model = Model(len(xg), len(xtrain))
            model = self.fabric.setup(model)
            optim = torch.optim.Adam(model.parameters(), lr=self.lr)
            optim = self.fabric.setup_optimizers(optim)
            # Iterate
            model.train()
            desc = f"Sample {i+1:2d}/{len(xgen):2d}"
            for n in self.progbar(range(self.niters), desc=desc):
                # Forward
                xp = model.forward(xtrain)
                errors = (xg - xp).pow(2).mean(1)
                loss = errors.mean()
                if n == 0 or (n + 1) % 100 == 0 or n + 1 == self.niters:
                    self.fabric.print(f" [L={loss:.6f}] ", end="\r")
                # Backward
                optim.zero_grad(set_to_none=True)
                self.fabric.backward(loss)
                optim.step()

            """
            # Print & viz
            print("Errors per t =  ", end="")
            for e in errors.tolist():
                print(f"{e:.6f}  ", end="")
            print()

            aux = torch.stack([xg, xp], dim=0)
            aux = rearrange(
                aux, "n b (c h w) -> (n b) c h w", c=size_c, h=size_h, w=size_w
            )
            aux = (aux + 1) / 2
            if all_viz is None:
                all_viz = aux.clone()
            else:
                all_viz = torch.cat([all_viz, aux], dim=0)
            image_utils.save_image_grid(all_viz, "erase.png", ncols=len(xg))
            # """

            weights = model.get_weights()

            # Collect indices
            isort = weights.argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort].cpu())
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
