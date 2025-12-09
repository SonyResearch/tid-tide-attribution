import sys, os
import torch
from einops import rearrange, repeat
from scipy import stats

from utils import print_utils
from lib import tensor_ops as tops
from lib import runningstats

torch.set_printoptions(precision=3, edgeitems=4, linewidth=140)


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        tinterval=[0, 1],
        tdown=2,
        alphas=[0.1, 0.1],
        seed=45,
        eps=1e-9,
    ):
        assert tinterval[1] >= tinterval[0] and tinterval[0] >= 0 and tinterval[1] <= 1

        self.conf = conf
        self.cfg = self.conf.model.sampler.cfg
        self.fabric = fabric
        self.fabric.seed_everything(seed, workers=True)
        self.model = model
        self.model.eval()
        self.method_path = method_path
        self.device = device
        self.tinterval = torch.FloatTensor(tinterval)
        self.tdown = tdown
        self.alpha_x, self.alpha_y = alphas
        self.eps = eps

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
        xgen = samp_gen_attrib_x  # bg,c,h,w
        ygen = samp_gen_attrib_y  # bg,d
        ngenx = extra["noised1"][:, 0]  # bg,c,h,w
        tsteps = extra["t_steps"][0]  # ng+1
        bg = len(xgen)
        ng = len(tsteps)

        # Select t interval
        if self.tdown is not None:
            tsteps = tsteps[:: self.tdown]
        tmin, tmax = (self.tinterval * (len(tsteps) - 1)).long().tolist()
        tmax += 1 if tmax == tmin else 0
        tsteps1 = tsteps[tmin:tmax]
        tsteps2 = tsteps[tmin + 1 : tmax + 1]
        includes_last_sampling_step = tsteps2[-1] < self.eps
        ng = len(tsteps1)

        # Heun predictions
        def heun_pred_loop(
            noised, tstep1, tstep2, cond, interm_noises=None, interm_t=None
        ):
            # Prepare
            tstep1_ = rearrange(tstep1, "k -> 1 k 1 1 1")
            tstep2_ = rearrange(tstep2, "k -> 1 k 1 1 1")
            tdelta_ = tstep2_ - tstep1_
            A = 1 / tstep1_ + tdelta_ / (tstep1_ * tstep2_)
            B = 1 / tstep2_
            if includes_last_sampling_step:
                A[:, -1] = 1
                B[:, -1] = 0
            pred1 = []
            pred2 = []

            def denoise(x, t, y):
                t = torch.as_tensor([t] * len(x), device=x.device)
                Dx = self.cfg * self.model(x, t, y=y)
                if self.cfg != 1:
                    Dx += (1 - self.cfg) * self.model(x, t)
                return Dx

            # Sampler loop
            x_next = noised.clone()
            for i, (t_cur, t_next) in enumerate(zip(tstep1, tstep2)):
                x_cur = x_next
                if interm_noises is not None:
                    x_hat = x_cur + interm_noises[i]
                    t_hat = t_cur + interm_t[i]
                else:
                    x_hat = x_cur
                    t_hat = t_cur
                # 1st order
                d_phi = denoise(x_hat, t_hat, cond)
                d_cur = (x_hat - d_phi) / t_hat
                x_next = x_hat + (t_next - t_hat) * d_cur
                pred1.append(d_phi)
                # 2nd order
                if not (includes_last_sampling_step and i == len(tstep2) - 1):
                    d_phi = denoise(x_next, t_next, cond)
                    d_prime = (x_next - d_phi) / t_next
                    x_next = x_hat + (t_next - t_hat) * (d_cur + d_prime) / 2
                pred2.append(d_phi)
            # Weighting
            pred1 = torch.stack(pred1, dim=1)
            pred2 = torch.stack(pred2, dim=1)
            pred = (A * pred1 + B * pred2) / (A + B)
            return x_next, pred

        # # Estimate typical variability
        # dl_train_shuf = torch.utils.data.DataLoader(
        #     dl_train.dataset,
        #     batch_size=dl_train.batch_size,
        #     shuffle=True,
        #     num_workers=8,
        #     drop_last=True,
        #     persistent_workers=False,
        #     pin_memory=True,
        # )
        # dl_train_shuf = self.fabric.setup_dataloaders(dl_train_shuf)
        # stats = runningstats.Stats(dim=0, eps=self.eps)
        # for batch in self.progbar(dl_train_shuf, desc="Typical variability"):
        #     _, xtra, ytra = batch[:3]
        #     xa, xb = xtra.chunk(2, dim=0)
        #     ya, yb = ytra.chunk(2, dim=0)
        #     xb = xa + self.alpha * (xb - xa)
        #     yb = ya + self.alpha * (yb - ya)
        #     noise = tsteps1[0] * torch.randn_like(xa)
        #     _, preda = heun_pred_loop(xa + noise, tsteps1, tsteps2, ya)
        #     _, predb = heun_pred_loop(xb + noise, tsteps1, tsteps2, yb)
        #     dist = (preda - predb).pow(2)
        #     stats.add(dist)
        #     # if stats.count > 500:
        #     #     break

        # pgen
        xgen, pgen = heun_pred_loop(ngenx, tsteps1, tsteps2, ygen)

        # Loop generated samples
        print("Loop...")
        ret_idx = []
        for i in range(bg):
            ii = [i]  # trick to keep the dim
            desc = f"Sample {i+1:2d}/{bg:2d}"
            # Loop training data
            all_idx = []
            all_dist = []
            all_euc = []
            for batch in self.progbar(dl_train, desc=desc):
                idx, xtra, ytra = batch[:3]
                # ptra
                ntrax = ngenx[ii] + self.alpha_x * (xtra - xgen[ii])
                ctra = ygen[ii] + self.alpha_y * (ytra - ygen[ii])
                _, ptra = heun_pred_loop(ntrax, tsteps1, tsteps2, ctra)
                # Different
                dist = (pgen[ii] - ptra).pow(2)  # bt,ng,c,h,w
                # dist = stats.zscore(dist)
                dist = dist.mean((-1, -2, -3)).sqrt()  # bt,ng
                euc = (xgen[ii] - xtra).pow(2).sum((-1, -2, -3))
                # print()
                # print(dist[10:20].T)
                # input()
                dist = dist.mean(-1)  # bt
                # Append bt
                all_idx.append(idx)
                all_dist.append(dist)
                all_euc.append(euc)
                if len(all_idx) >= 4:
                    break
            all_idx = torch.cat(all_idx, dim=0)  # bt
            all_dist = torch.cat(all_dist, dim=0)  # bt
            all_euc = torch.cat(all_euc, dim=0)

            rho = stats.kendalltau(
                all_dist.cpu().numpy(), all_euc.cpu().numpy()
            ).statistic
            print(rho)
            input()

            # Collect indices
            isort = all_dist.argsort(descending=False)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort].cpu())
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
