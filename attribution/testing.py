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
        tinterval=[0, 1],
        tdown=None,
        hpars=[10, 2],
    ):
        assert tinterval[1] >= tinterval[0] and tinterval[0] >= 0 and tinterval[1] <= 1

        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.tinterval = torch.FloatTensor(tinterval)
        self.tdown = 1 if tdown is None else max(1, int(tdown))
        self.alpha, self.beta = hpars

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
        # Get items we need
        _, c, h, w = samp_gen_attrib_x.size()
        # xgen = rearrange(samp_gen_attrib_x, "bg c h w -> bg 1 1 (c h w)")
        ygen = samp_gen_attrib_y
        ngen1 = rearrange(extra["noised1"], "bg ng c h w -> bg ng 1 (c h w)")
        ngen2 = rearrange(extra["noised2"], "bg ng c h w -> bg ng 1 (c h w)")
        # egen1 = rearrange(extra["expect1"], "bg ng c h w -> bg ng 1 (c h w)")
        # egen2 = rearrange(extra["expect2"], "bg ng c h w -> bg ng 1 (c h w)")
        tsteps = extra["t_steps"][0, :-1]  # bg,ng+1 -> ng
        bg, ng, _, dim = ngen2.size()  # always discard last step (using ngen2)

        aux = ngen1[:, :, 0]
        aux = aux[:, 1:] - aux[:, :-1]
        aux = torch.nn.functional.normalize(aux, dim=-1)
        cossim = (aux[:, :-1] * aux[:, 1:]).sum(-1).acos() * 180 / torch.pi
        print(cossim[0])
        print(cossim[1])
        print(cossim[7])
        print(cossim[8])
        print(aux[:, 0])
        print(aux[:, 1])
        sys.exit()

        # Select t interval
        tmin, tmax = (self.tinterval * ng).long().tolist()
        tmax += 1 if tmax == tmin else 0
        t = torch.arange(tmin, tmax, self.tdown)
        ngen1 = ngen1[:, t]
        ngen2 = ngen2[:, t]
        # egen1 = egen1[:, t]
        # egen2 = egen2[:, t]
        tsteps1 = tsteps[t]
        tsteps2 = tsteps[t + 1]
        ng = len(t)

        # Get expects
        cfg = self.conf.model.sampler.cfg
        self.model.eval()
        aux_n = rearrange(ngen1, "bg ng 1 (c h w) -> (bg ng) c h w", c=c, h=h, w=w)
        aux_y = repeat(ygen, "bg d -> (bg ng) d", ng=ng)
        aux_t = repeat(tsteps1, "ng -> (bg ng)", bg=bg)
        egen1c = self.model(aux_n, aux_t, y=aux_y)
        egen1c = rearrange(egen1c, "(bg ng) c h w -> bg ng 1 (c h w)", bg=bg)
        egen1u = self.model(aux_n, aux_t)
        egen1u = rearrange(egen1u, "(bg ng) c h w -> bg ng 1 (c h w)", bg=bg)
        aux_n = rearrange(ngen2, "bg ng 1 (c h w) -> (bg ng) c h w", c=c, h=h, w=w)
        aux_t = repeat(tsteps2, "ng -> (bg ng)", bg=bg)
        egen2c = self.model(aux_n, aux_t, y=aux_y)
        egen2c = rearrange(egen2c, "(bg ng) c h w -> bg ng 1 (c h w)", bg=bg)
        egen2u = self.model(aux_n, aux_t)
        egen2u = rearrange(egen2u, "(bg ng) c h w -> bg ng 1 (c h w)", bg=bg)
        del aux_n, aux_y, aux_t

        # Loop generated samples
        ret_idx = []
        for i in range(bg):
            desc = f"Sample {i+1:2d}/{bg:2d}"
            # Loop training data
            all_idx = []
            all_sim = []
            for batch in self.progbar(dl_train, desc=desc):
                # Prepare
                if len(batch) >= 3:
                    idx, xtrain, ytrain = batch[:3]
                else:
                    raise NotImplementedError
                # bt = len(idx)
                xtrain = rearrange(xtrain, "bt c h w -> 1 bt (c h w)")
                # ytrain = repeat(ytrain, "bt d -> (ng bt) d", ng=ng)
                # Get predictions
                sim = 0
                for ngen, egenc, egenu, tsteps in [
                    (ngen1[i], egen1c[i], egen1u[i], tsteps1),
                    (ngen2[i], egen2c[i], egen2u[i], tsteps2),
                ]:
                    # Position in space
                    u = torch.nn.functional.normalize(ngen - xtrain, dim=-1)
                    r = rearrange(tsteps, "ng -> ng 1 1") * (dim**0.5)
                    ntrain = xtrain + r * u
                    # sigma = rearrange(tsteps, "ng -> ng 1") * (2**0.5) / 2
                    # d = (ngen - ntrain).pow(2).sum(-1) / (sigma.pow(2) * dim)
                    d = (ngen - ntrain).pow(2).mean(-1)
                    s1 = (-self.alpha * d).exp()
                    # Direction
                    v1c = torch.nn.functional.normalize(egenc - ngen, dim=-1)
                    v1u = torch.nn.functional.normalize(egenu - ngen, dim=-1)
                    v2 = torch.nn.functional.normalize(xtrain - ngen, dim=-1)
                    s = cfg * (v1c * v2).sum(-1) + (1 - cfg) * (v1u * v2).sum(-1)
                    s2 = s.sign() * s.abs().pow(self.beta)
                    # Mix
                    # print()
                    # print(s1[:, 0])
                    # print(s1[:, 2])
                    # print(s1[:, 3])
                    # print(s1[:, 4])
                    # print("---")
                    # print(s2[:, 0])
                    # print(s2[:, 2])
                    # print(s2[:, 3])
                    # print(s2[:, 4])
                    # input()
                    sim += 0.5 * (s1 * s2).mean(0)
                # Append bt
                all_idx.append(idx)
                all_sim.append(sim)
            all_idx = torch.cat(all_idx, dim=0)  # bt
            all_sim = torch.cat(all_sim, dim=0)  # bt
            # Collect indices
            isort = all_sim.argsort(descending=True)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort].cpu())
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
