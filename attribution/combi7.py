import sys, os
import torch
from einops import rearrange, repeat

from utils import print_utils, pytorch_utils
from lib import tensor_ops as tops
from lib import runningstats

torch.set_printoptions(precision=3, edgeitems=4, linewidth=140)

DEBUG_MODE = False


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        tinterval=[0, 0.5],
        tdown=None,
        tweight=None,  # "pow_0.2",
        deltas=[0.5, 1],
        alphas=[
            1,  # f(x)
            1,  # activ
            1,  # grad
            1,  # grad_nx1
            # 1, # grad_nx2
            1,  # grad_y
        ],
        eps=1e-9,
        normalize=True,
        use_dotproduct=False,
        use_cfg=True,
        use_heun=False,
        use_noise2=False,
        use_output_backward=False,
        seed=45,
    ):
        self.conf = conf
        self.cfg = self.conf.model.sampler.cfg
        self.fabric = fabric
        self.fabric.seed_everything(seed, workers=True)
        self.model = model
        self.model.train()
        for p in self.model.parameters():
            p.requires_grad = True
        self.method_path = method_path
        self.tinterval = torch.FloatTensor(tinterval)
        self.tdown = max(1, int(tdown)) if tdown is not None else 1
        self.tweight = tweight
        self.delta_x, self.delta_y = deltas
        self.alphas = torch.FloatTensor(alphas).unsqueeze(0).to(self.fabric.device)
        self.eps = eps
        self.normalize = normalize
        self.use_dotproduct = use_dotproduct
        self.use_cfg = use_cfg
        self.use_heun = use_heun
        self.use_noise2 = use_noise2
        self.use_output_backward = use_output_backward

        self.activation = {}

        def getActivation(name):
            def hook(model, input, output):
                self.activation[name] = output.detach()

            return hook

        self.hooks = []
        for name, module in self.model.named_modules():
            if "." in name and name.split(".")[-2] == "dit_backbone":
                self.hooks.append(module.register_forward_hook(getActivation(name)))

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
        if DEBUG_MODE:
            print("!!!!! Running in DEBUG mode !!!!!")

        # Dataloader
        dl_train = torch.utils.data.DataLoader(
            dl_train.dataset,
            batch_size=1,
            shuffle=False,
            num_workers=8,
            prefetch_factor=7,
            drop_last=False,
        )
        dl_train = self.fabric.setup_dataloaders(dl_train)

        # Get items we need
        xgen = samp_gen_attrib_x  # bg,c,h,w
        ygen = samp_gen_attrib_y  # bg,d
        nxgen1 = extra["noised1"]  # bg,ng,c,h,w
        nxgen2 = torch.cat([extra["noised2"], nxgen1[:, -1:]], dim=1)  # bg,ng,c,h,w
        tsteps = extra["t_steps"][0]  # ng+1

        # Select t interval
        tmin, tmax = (self.tinterval * (len(tsteps) - 2)).long().tolist()
        tmax += 1 if tmax == tmin else 0
        t = torch.arange(tmin, tmax + 1, self.tdown)
        nxgen1 = nxgen1[:, t]
        nxgen2 = nxgen2[:, t]
        tsteps1 = tsteps[t]
        tsteps2 = tsteps[t + 1]
        tsteps_w = self.get_t_weight(tsteps1, self.tweight)
        print("t-weights =", tsteps_w.flatten())
        bg = len(xgen)
        ng = len(tsteps1)

        # Get gradient stats
        if self.normalize:
            gsigma = None
            count = 0
            for batch in self.progbar(dl_train, desc="Stats"):
                idx, xtra, ytra = batch[:3]
                tsteps1_ = rearrange(tsteps1, "ng -> ng 1 1 1")
                tsteps2_ = rearrange(tsteps2, "ng -> ng 1 1 1")
                rand = torch.randn_like(xtra)
                noised1 = xtra + tsteps1_ * rand
                noised2 = xtra + 0.99 * tsteps2_ * (
                    rand + 0.01 * torch.randn_like(xtra)
                )  # hacky...
                cond = repeat(ytra, "1 d -> ng d", ng=ng)
                target = repeat(xtra, "1 c h w -> ng c h w", ng=ng)
                grad = self.collect_gradients(
                    noised1, noised2, tsteps1, tsteps2, tsteps_w, cond, target
                )
                with torch.inference_mode():
                    if gsigma is None:
                        gsigma = [0] * len(grad)
                    for k in range(len(gsigma)):
                        gsigma[k] += grad[k].pow(2)
                    count += 1
                    if DEBUG_MODE and count >= 250:
                        break
            with torch.inference_mode():
                gmask = []
                for k in range(len(gsigma)):
                    gsigma[k] = (gsigma[k] / count).sqrt()
                    print(
                        f"Sigma stats ({k+1}) = {gsigma[k].min():.2e}, {gsigma[k].mean():.2e}, {gsigma[k].max():.2e}"
                    )
                    gmask.append(gsigma[k] > self.eps)
        else:
            aux = [None] * self.alphas.size(-1)
            gsigma = aux
            gmask = aux

        # Compare gradients
        ret_idx = []
        for i in range(bg):
            ii = [i]  # trick to keep the dim
            desc = f"Sample {i+1:2d}/{bg:2d}"
            # Get generated info
            ngen1 = nxgen1[i]  # ng,c,h,w
            ngen2 = nxgen2[i]  # ng,c,h,w
            cgen = repeat(ygen[ii], "1 d -> ng d", ng=ng)
            tgen = repeat(xgen[i], "c h w -> ng c h w", ng=ng)
            ggen = self.collect_gradients(
                ngen1, ngen2, tsteps1, tsteps2, tsteps_w, cgen, tgen
            )
            # Loop timesteps
            all_idx = []
            all_sim = []
            # Loop training data
            for batch in self.progbar(dl_train, desc=desc):
                idx, xtra, ytra = batch[:3]
                # Get trainpoint info
                ntra1 = nxgen1[i] + self.delta_x * (xtra - xgen[ii])
                ntra2 = nxgen2[i] + self.delta_x * (xtra - xgen[ii])
                ctra = ygen[ii] + self.delta_y * (ytra - ygen[ii])
                ctra = repeat(ctra, "1 d -> ng d", ng=ng)
                ttra = repeat(xgen[i], "c h w -> ng c h w", ng=ng)
                gtra = self.collect_gradients(
                    ntra1, ntra2, tsteps1, tsteps2, tsteps_w, ctra, ttra
                )
                # Compute similarity
                with torch.inference_mode():
                    sim = []
                    for gs, gm, gg, gt in zip(gsigma, gmask, ggen, gtra):
                        if self.normalize:
                            gg = torch.where(gm, gg / gs, 0)
                            gt = torch.where(gm, gt / gs, 0)
                        if self.use_dotproduct:
                            tmp = (gg * gt).mean(-1, keepdim=True)
                        else:
                            tmp = tops.cosine_similarity(gg, gt, dim=-1, keepdim=True)
                        tmp = tmp.mean(0, keepdim=True)
                        sim.append(tmp)
                    sim = torch.cat(sim, dim=-1)  # 1,3
                    all_idx.append(idx)
                    all_sim.append(sim)
                    if DEBUG_MODE and len(all_sim) >= 32:
                        break
            all_idx = torch.cat(all_idx, dim=0)  # bt
            all_sim = torch.cat(all_sim, dim=0)  # bt,3
            # --- Analysis ---
            if DEBUG_MODE:
                print()
                print(all_sim.size())
                print(all_sim)
                print(torch.corrcoef(all_sim.T))
                sys.exit()
            # ----------------
            # Similarity weights
            all_sim = (all_sim * self.alphas).sum(-1)
            # Collect indices
            isort = all_sim.argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort].cpu())
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx

    def collect_gradients(self, nx1, nx2, t1, t2, t_weight, y, x):
        # Forward-backward
        self.activation = {}
        nx1 = nx1.clone().requires_grad_(True)
        nx2 = nx2.clone().requires_grad_(True)
        y = y.clone().requires_grad_(True)
        p = self.model_prediction(nx1, nx2, t1, t2, y)
        if self.use_output_backward:
            loss = (t_weight * p).mean()
        else:
            loss = (t_weight * (x - p)).pow(2).mean()
        self.model.zero_grad()
        self.fabric.backward(loss)
        # Collect grads
        grads = []
        for par in self.model.parameters():
            grads.append(par.grad.flatten())
        grads = torch.cat(grads, dim=0)
        # Collect activations
        activ = []
        for val in self.activation.values():
            val = val.contiguous().view(len(val), -1)
            val = (val - val.mean(-1, keepdim=True)) / (
                val.std(-1, keepdim=True) + self.eps
            )
            activ.append(val)
        activ = torch.cat(activ, dim=-1)
        # Return
        ret = [
            rearrange(p.detach(), "b c h w -> b (c h w)"),
            activ.detach(),
            rearrange(grads.detach(), "d -> 1 d"),
            rearrange(nx1.grad.detach(), "b c h w -> b (c h w)"),
        ]
        if self.use_noise2:
            ret += [rearrange(nx2.grad.detach(), "b c h w -> b (c h w)")]
        ret += [y.grad.detach()]
        return ret

    def model_prediction(self, nx1, nx2, t1, t2, y):
        # Expects:
        #    nx1,nx2 = b,c,h,w
        #    t1,t2 = b
        #    y = b,d
        assert t1.min() > self.eps
        # Prepare
        t1_ = rearrange(t1, "k -> k 1 1 1")
        t2_ = rearrange(t2, "k -> k 1 1 1")
        A = 1 / t1_ + (t2_ - t1_) / (t1_ * t2_)
        B = 1 / t2_
        sel = t2 < self.eps
        if sel.any():
            t2[sel] = t1[sel]
            A[sel] = 1
            B[sel] = 0
        # Predictions
        if self.use_cfg:
            p1 = self.cfg * self.model(nx1, t1, y=y) + (1 - self.cfg) * self.model(
                nx1, t1
            )
        else:
            p1 = self.model(nx1, t1, y=y)
        if not self.use_heun:
            return p1
        if not self.use_noise2:
            nx2 = nx1 + (t2_ - t1_) * (nx1 - p1) / t1_
        if self.use_cfg:
            p2 = self.cfg * self.model(nx2, t2, y=y) + (1 - self.cfg) * self.model(
                nx2, t2
            )
        else:
            p2 = self.model(nx2, t2, y=y)
        # Weighting
        return (A * p1 + B * p2) / (A + B)

    def get_t_weight(self, t, name):
        if name is None or name == "ones":
            weight = torch.ones_like(t)
        elif name == "edm_loss":
            weight = (
                (t**2 + self.model.sigma_data**2) / (t * self.model.sigma_data) ** 2
            ).sqrt()
        elif name == "score":
            weight = 1 / t
        elif name.startswith("pow_"):
            _, exp = name.split("_")
            weight = t.pow(float(exp))
        else:
            raise NotImplementedError
        return rearrange(weight, "ng -> ng 1 1 1")
