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
        batchsize=256,
        lr=1e-3,
        niters=20000,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batchsize = batchsize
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

        # Get data
        xgen = rearrange(samp_gen_attrib_x, "b c h w -> b (c h w)")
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
            def __init__(self, n):
                super().__init__()
                self.weights = torch.nn.Parameter(torch.zeros(n))

            def get_weights(self):
                return self.weights.softmax(0)

            def forward(self, xtrain):
                w = self.get_weights().unsqueeze(1)
                xpred = (w * xtrain).sum(0)
                return xpred

        # Loop
        ret_idx = []
        for i in range(len(xgen)):
            desc = f"Sample {i+1:2d}/{len(xgen):2d}"
            model = Model(len(xtrain))
            model = self.fabric.setup(model)
            optim = torch.optim.Adam(model.parameters(), lr=self.lr)
            optim = self.fabric.setup_optimizers(optim)
            model.train()
            xg = xgen[i]
            for n in self.progbar(range(self.niters), desc=desc):
                xp = model.forward(xtrain)
                error = (xg - xp).pow(2).mean()
                wd = model.get_weights().mean()
                loss = error  # + 1 * wd
                if (n + 1) % 100 == 0:
                    print(
                        f" [loss={loss:.6f}, err={error:.6f}, wd={wd:.6f}] ", end="\r"
                    )
                optim.zero_grad(set_to_none=True)
                self.fabric.backward(loss)
                optim.step()

            aux = torch.stack([xg, xp], dim=0)
            aux = rearrange(aux, "b (c h w) -> b c h w", c=3, h=32, w=32)
            aux = (aux + 1) / 2
            image_utils.save_image_grid(aux, "erase.png")

            # print(model.get_weights().sort(descending=True).values)

            weights = model.get_weights()
            # Collect indices
            isort = weights.argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort].cpu())
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
