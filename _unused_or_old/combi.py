import sys, os
import torch
from einops import rearrange, repeat

from utils import print_utils, pytorch_utils
from lib import tensor_ops as tops
from lib import runningstats, image_metrics

torch.set_printoptions(precision=3, edgeitems=4, linewidth=140)

DEBUG_MODE = False
LOAD_IDX_SIM = False


class Attributor(object):

    ###########################################################################

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        tinterval=[0, 0.7],
        tdown=None,
        tweight=None,  # "pow_-0.2",
        deltas=[1, 1],
        alphas={
            # "x": 0,
            "y": 0.8,
            "F": 1,
            # "lpips": 0,
            # "clip": 0,
            # "dino": 0,
            # "E": 0,
            "A": 0.7,
            # "gFp": 1,
            # "gFx": 1,
            # "gFy": 1,
            # "gLp": 0,
            # "gLx": 0,
            # "gLy": 0,
            # "gCp": 1,
            # "gCx": 1,
            # "gCy": 1,
        },
        normalize=True,
        use_dotproduct=False,
        use_cfg=True,
        use_heun=True,
        use_noise2=True,
        use_act_norm=True,
        use_loss_norm=False,
        eps=1e-9,
        seed=45,
    ):
        self.conf = conf
        self.cfg = self.conf.model.sampler.cfg
        self.fabric = fabric
        self.fabric.seed_everything(seed, workers=True)
        self.model = model
        self.method_path = method_path
        self.tinterval = torch.FloatTensor(tinterval)
        self.tdown = max(1, int(tdown)) if tdown is not None else 1
        self.tweight = tweight
        self.delta_x, self.delta_y = deltas
        self.alphas = alphas
        self.keys = []
        for key, val in self.alphas.items():
            if val != 0:
                self.keys.append(key)
        self.fabric.print("Values to calc:", self.keys)
        self.normalize = normalize
        self.use_dotproduct = use_dotproduct
        self.use_cfg = use_cfg
        self.use_heun = use_heun
        self.use_noise2 = use_noise2
        self.act_norm_dim = -1 if use_act_norm else None
        self.use_loss_norm = use_loss_norm
        self.eps = eps
        # Hook/activation stuff -- Needs to be changed depending or architecture
        self.activation = {}

        def getActivation(name):
            def hook(model, input, output):
                self.activation[name] = output.detach()

            return hook

        self.hooks = []
        for name, module in self.model.named_modules():
            cond = (".dit_backbone." in name) and (".mlp.3" in name)
            # cond = "." in name and name.split(".")[-2] == "dit_backbone"
            # cond = (
            #     "." in name
            #     and len(name.split(".")) >= 3
            #     and name.split(".")[-3] == "dit_backbone"
            #     and name.split(".")[-1] == "adapter"
            # )
            if cond:
                self.hooks.append(module.register_forward_hook(getActivation(name)))
        # self.fabric.print(f"{len(self.hooks)} hooks")
        # Image metrics stuff
        which = []
        for key in ["lpips", "clip", "dino"]:
            if self.do(key):
                which.append(key)
        self.immetrics = image_metrics.ImageMetrics(
            which=which, device=self.fabric.device
        )
        # Progbar
        self.progbar = lambda it, desc=None: print_utils.myprogbar(
            it, desc=desc, leave=True, doit=self.fabric.is_global_zero
        )

    ###########################################################################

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
        # Get similarities
        fn_idx_sim = os.path.join(self.method_path, "combi-precomputed-idx_sim.pt")
        if not LOAD_IDX_SIM:
            idx, sim = self.compute_idx_sim(
                dl_train, samp_gen_attrib_x, samp_gen_attrib_y, extra
            )
            self.fabric.barrier()
            idx = pytorch_utils.gather_and_cat(self.fabric, idx, dim=1).cpu()
            sim = pytorch_utils.gather_and_cat(self.fabric, sim, dim=1).cpu()
            if self.fabric.is_global_zero:
                torch.save([self.keys, idx, sim], fn_idx_sim)
        else:
            self.fabric.print("Load idx and sim (and overwrite self.keys)...")
            self.keys, idx, sim = torch.load(
                fn_idx_sim, weights_only=True, map_location="cpu"
            )
            for key in self.keys:
                assert key in self.alphas, f"Wrong alpha key {key} (or wrong file load)"
        self.fabric.print(self.keys)
        self.fabric.print(f"Collected {len(sim)} items of size {sim[0].size()}")
        # --- Analysis ---
        if DEBUG_MODE:
            print()
            print(sim.size())
            print(self.keys)
            tmp = rearrange(sim, "bg bt n -> n (bg bt)")
            print(torch.corrcoef(tmp))
            input("Now one by one... ")
            for i in range(len(sim)):
                print(sim[i, :20])
                print(torch.corrcoef(sim[i].T))
                input()
            # sys.exit()
        # ----------------
        self.fabric.print("Similarity combination...")
        # Similarity weights;  sim = bg,bt,n
        sim -= sim.median(1, keepdim=True).values
        sim /= sim.abs().amax(1, keepdim=True) + self.eps
        for k, key in enumerate(self.keys):
            sim[:, :, k] *= self.alphas[key]
        sim = sim.sum(-1)  # bg,bt
        # Collect indices
        ret_idx = []
        for i in range(len(sim)):
            isort = sim[i].argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(idx[i, isort])
        ret_idx = torch.stack(ret_idx, dim=0)  # bg,top_k
        self.fabric.print("Return")
        return ret_idx, idx, sim

    def compute_idx_sim(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        extra,
    ):
        # Dataloader
        dl_train = torch.utils.data.DataLoader(
            dl_train.dataset,
            batch_size=1,
            shuffle=True,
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
        # self.fabric.print("t-weights =", tsteps_w.flatten())
        bg = len(xgen)
        ng = len(tsteps1)

        # Get value stats
        if self.normalize:
            sigma = {}
            count = torch.zeros(1, device=self.fabric.device)
            for batch in self.progbar(dl_train, desc="Stats"):
                idx, xtra, ytra = batch[:3]
                tsteps1_ = rearrange(tsteps1, "ng -> ng 1 1 1")
                tsteps2_ = rearrange(tsteps2, "ng -> ng 1 1 1")
                rand = torch.randn_like(xtra)
                noised1 = xtra + tsteps1_ * rand
                noised2 = xtra + tsteps2_ * (
                    0.99 * rand + 0.141 * torch.randn_like(rand)
                )  # std = (0.99^2+0.141^2)^0.5 = 0.9999904
                cond = repeat(ytra, "1 d -> ng d", ng=ng)
                target = repeat(xtra, "1 c h w -> ng c h w", ng=ng)
                values = self.collect_values(
                    noised1, noised2, tsteps1, tsteps2, tsteps_w, cond, target, target
                )
                with torch.inference_mode():
                    for key in self.keys:
                        if key in self.immetrics.which:
                            continue
                        if key not in sigma:
                            sigma[key] = 0
                        sigma[key] += values[key].pow(2)
                    count += 1
                    if DEBUG_MODE and count >= 100:
                        break
            with torch.inference_mode():
                mask = {}
                self.fabric.barrier()
                count = self.fabric.all_gather(count).sum()
                for key in self.keys:
                    if key in self.immetrics.which:
                        self.fabric.print(f"Sigma stats ({key}) = None")
                        continue
                    sigma[key] = self.fabric.all_gather(sigma[key]).sum(0)
                    sigma[key] = (sigma[key] / count).sqrt()
                    self.fabric.print(
                        f"Sigma stats ({key}) = {sigma[key].min():.2e}, {sigma[key].mean():.2e}, {sigma[key].max():.2e}"
                    )
                    mask[key] = sigma[key] > self.eps
                    sigma[key] += self.eps

        # Compare values
        ret_idx = []
        ret_sim = []
        for i in range(bg):
            ii = [i]  # trick to keep the dim
            desc = f"Sample {i+1:2d}/{bg:2d}"
            # Get generated info
            ngen1 = nxgen1[i]  # ng,c,h,w
            ngen2 = nxgen2[i]  # ng,c,h,w
            cgen = repeat(ygen[ii], "1 d -> ng d", ng=ng)
            tgen = repeat(xgen[i], "c h w -> ng c h w", ng=ng)
            vgen = self.collect_values(
                ngen1, ngen2, tsteps1, tsteps2, tsteps_w, cgen, tgen, tgen
            )
            # Loop training data
            all_idx = []
            all_sim = []
            for batch in self.progbar(dl_train, desc=desc):
                idx, xtra, ytra = batch[:3]
                # Get trainpoint info
                ntra1 = nxgen1[i] + self.delta_x * (xtra - xgen[ii])
                ntra2 = nxgen2[i] + self.delta_x * (xtra - xgen[ii])
                ctra = ygen[ii] + self.delta_y * (ytra - ygen[ii])
                ctra = repeat(ctra, "1 d -> ng d", ng=ng)
                ttra = xgen[ii] + self.delta_x * (xtra - xgen[ii])
                ttra = repeat(ttra, "1 c h w -> ng c h w", ng=ng)
                vtra = self.collect_values(
                    ntra1, ntra2, tsteps1, tsteps2, tsteps_w, ctra, tgen, ttra
                )
                # Compute similarity
                with torch.inference_mode():
                    sim = []
                    for key in self.keys:
                        if key in self.immetrics.which and self.do(key):
                            tmp1 = ((xgen[ii] + 1) / 2).clamp(0, 1)
                            tmp2 = ((xtra + 1) / 2).clamp(0, 1)
                            tmp = self.immetrics.calc(key, tmp1, tmp2).unsqueeze(-1)
                            tmp *= -1 if key == "lpips" else 1
                        else:
                            vg, vt = vgen[key], vtra[key]
                            if self.normalize:
                                vg = torch.where(mask[key], vg / sigma[key], 0)
                                vt = torch.where(mask[key], vt / sigma[key], 0)
                            if self.use_dotproduct:
                                tmp = (vg * vt).mean(-1, keepdim=True)
                            else:
                                tmp = tops.cosine_similarity(
                                    vg, vt, dim=-1, keepdim=True
                                )
                            tmp = tmp.mean(0, keepdim=True)  # 1,1
                        sim.append(tmp)
                    sim = torch.cat(sim, dim=-1)  # 1,n
                    all_idx.append(idx)
                    all_sim.append(sim)
                    if DEBUG_MODE and len(all_sim) >= 32:
                        break
            all_idx = torch.cat(all_idx, dim=0)  # bt
            all_sim = torch.cat(all_sim, dim=0)  # bt,n
            ret_idx.append(all_idx)
            ret_sim.append(all_sim)
        ret_idx = torch.stack(ret_idx, dim=0)  # bg,bt
        ret_sim = torch.stack(ret_sim, dim=0)  # bg,bt,n
        return ret_idx, ret_sim

    ###########################################################################

    def collect_values(
        self, nx1, nx2, t1, t2, t_weight, y, xtrue, xalt, loss_factor=100
    ):
        self.model.eval()  # we do not want dropouts to (randomly) intervene
        ret = {}
        # non-gradient stuff
        if self.do("x") or self.do("y") or self.do("F") or self.do("E") or self.do("A"):
            with torch.inference_mode():
                # x and y
                if self.do("x"):
                    ret["x"] = rearrange(xalt, "b c h w -> b (c h w)")
                if self.do("y"):
                    ret["y"] = y
                # F, E and A
                if self.do("F") or self.do("E") or self.do("A"):
                    p, a = self.model_prediction(nx1, nx2, t1, t2, y)
                    if self.do("F"):
                        ret["F"] = rearrange(p, "b c h w -> b (c h w)")
                    if self.do("E"):
                        ret["E"] = rearrange(xalt - p, "b c h w -> b (c h w)")
                    if self.do("A"):
                        ret["A"] = a
        # gradient stuff
        if (
            self.do("gF", flex=True)
            or self.do("gL", flex=True)
            or self.do("gC", flex=True)
        ):
            for p in self.model.parameters():
                p.requires_grad = True
            nx1 = nx1.clone().requires_grad_(True)
            nx2 = nx2.clone().requires_grad_(True)
            y = y.clone().requires_grad_(True)
            p, _ = self.model_prediction(nx1, nx2, t1, t2, y)
            # gF
            if self.do("gF", flex=True):
                loss = t_weight * p
                if self.use_loss_norm:
                    loss = torch.nn.functional.normalize(loss, dim=(-1, -2, -3))
                loss = loss_factor * loss.mean()
                nx1.grad = None
                nx2.grad = None
                y.grad = None
                self.model.zero_grad()
                self.fabric.backward(loss, retain_graph=True)
                if self.do("gFp"):
                    grads = []
                    for par in self.model.parameters():
                        grads.append(par.grad.detach().view(1, -1))
                    ret["gFp"] = torch.cat(grads, dim=-1)
                if self.do("gFx"):
                    ret["gFx"] = rearrange(nx1.grad.detach(), "b c h w -> b (c h w)")
                    if self.use_heun and self.use_noise2:
                        aux = rearrange(nx2.grad.detach(), "b c h w -> b (c h w)")
                        ret["gFx"] = torch.cat([ret["gFx"], aux], dim=0)
                if self.do("gFy"):
                    ret["gFy"] = y.grad.detach()
            # gL
            if self.do("gL", flex=True):
                loss = (t_weight * (xalt - p)).pow(2)
                if self.use_loss_norm:
                    loss = torch.nn.functional.normalize(loss, dim=(-1, -2, -3))
                loss = loss_factor * loss.mean()
                nx1.grad = None
                nx2.grad = None
                y.grad = None
                self.model.zero_grad()
                self.fabric.backward(loss, retain_graph=True)
                if self.do("gLp"):
                    grads = []
                    for par in self.model.parameters():
                        grads.append(par.grad.detach().view(1, -1))
                    ret["gLp"] = torch.cat(grads, dim=-1)
                if self.do("gLx"):
                    ret["gLx"] = rearrange(nx1.grad.detach(), "b c h w -> b (c h w)")
                    if self.use_heun and self.use_noise2:
                        aux = rearrange(nx2.grad.detach(), "b c h w -> b (c h w)")
                        ret["gLx"] = torch.cat([ret["gLx"], aux], dim=0)
                if self.do("gLy"):
                    ret["gLy"] = y.grad.detach()
            # gC
            if self.do("gC", flex=True):
                loss = (t_weight * (xtrue - p)).pow(2)
                if self.use_loss_norm:
                    loss = torch.nn.functional.normalize(loss, dim=(-1, -2, -3))
                loss = loss_factor * loss.mean()
                nx1.grad = None
                nx2.grad = None
                y.grad = None
                self.model.zero_grad()
                self.fabric.backward(loss, retain_graph=True)
                if self.do("gCp"):
                    grads = []
                    for par in self.model.parameters():
                        grads.append(par.grad.detach().view(1, -1))
                    ret["gCp"] = torch.cat(grads, dim=-1)
                if self.do("gCx"):
                    ret["gCx"] = rearrange(nx1.grad.detach(), "b c h w -> b (c h w)")
                    if self.use_heun and self.use_noise2:
                        aux = rearrange(nx2.grad.detach(), "b c h w -> b (c h w)")
                        ret["gCx"] = torch.cat([ret["gCx"], aux], dim=0)
                if self.do("gCy"):
                    ret["gCy"] = y.grad.detach()
        # Return
        return ret

    ###########################################################################

    def model_prediction(self, nx1, nx2, t1, t2, y):
        # Expects:
        #    nx1,nx2 = b,c,h,w
        #    t1,t2 = b
        #    y = b,d
        assert t1.min() > self.eps
        # Prepare
        t1_ = rearrange(t1, "k -> k 1")
        t2_ = rearrange(t2, "k -> k 1")
        Aa = 1 / t1_ + (t2_ - t1_) / (t1_ * t2_)
        Ba = 1 / t2_
        t1_ = rearrange(t1, "k -> k 1 1 1")
        t2_ = rearrange(t2, "k -> k 1 1 1")
        Ap = 1 / t1_ + (t2_ - t1_) / (t1_ * t2_)
        Bp = 1 / t2_
        sel = t2 < self.eps
        if sel.any():
            t2[sel] = t1[sel]
            Ap[sel] = 1
            Bp[sel] = 0
            Aa[sel] = 1
            Ba[sel] = 0
        # Predictions
        if self.use_cfg:
            self.activation = {}
            p1c = self.model(nx1, t1, y=y)
            a1c = self.get_activation()
            self.activation = {}
            p1u = self.model(nx1, t1)
            a1u = self.get_activation()
            p1 = self.cfg * p1c + (1 - self.cfg) * p1u
            a1 = self.cfg * a1c + (1 - self.cfg) * a1u
        else:
            self.activation = {}
            p1 = self.model(nx1, t1, y=y)
            a1 = self.get_activation()
        if not self.use_heun:
            return p1, a1
        if not self.use_noise2:
            nx2 = nx1 + (t2_ - t1_) * (nx1 - p1) / t1_
        if self.use_cfg:
            self.activation = {}
            p2c = self.model(nx2, t2, y=y)
            a2c = self.get_activation()
            self.activation = {}
            p2u = self.model(nx2, t2)
            a2u = self.get_activation()
            p2 = self.cfg * p2c + (1 - self.cfg) * p2u
            a2 = self.cfg * a2c + (1 - self.cfg) * a2u
        else:
            self.activation = {}
            p2 = self.model(nx2, t2, y=y)
            a2 = self.get_activation()
        # Weighting
        return (Ap * p1 + Bp * p2) / (Ap + Bp), (Aa * a1 + Ba * a2) / (Aa + Ba)

    def get_activation(self):
        activ = []
        for val in self.activation.values():
            val = val.detach().contiguous()
            if self.act_norm_dim is not None:
                val = torch.nn.functional.normalize(val, dim=self.act_norm_dim)
            val = val.view(len(val), -1)
            # val = (val - val.mean(-1, keepdim=True)) / (
            #     val.std(-1, keepdim=True) + self.eps
            # )
            activ.append(val)
        return torch.cat(activ, dim=-1)

    ###########################################################################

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

    def do(self, txt, flex=False):
        for key in self.keys:
            if flex:
                if txt in key and self.alphas[key] > 0:
                    return True
            else:
                if txt == key and self.alphas[key] > 0:
                    return True
        return False

    ###########################################################################
