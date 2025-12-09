import sys, os
import torch
from einops import rearrange, repeat
from scipy import stats

from utils import print_utils, image_utils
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
        alpha=1,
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
        self.alpha = alpha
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
        ngenx = extra["noised1"]  # bg,ng,c,h,w
        tsteps = extra["t_steps"][0]  # ng+1
        xgen = xgen[6:]
        ygen = ygen[6:]
        ngenx = ngenx[6:]
        bg, ng, c, h, w = ngenx.size()
        sqrtdx = (c * h * w) ** 0.5
        sqrtdy = ygen.size(-1) ** 0.5

        # Select t interval
        # tsteps = tsteps[::2]
        tmin, tmax = (self.tinterval * (len(tsteps) - 1)).long().tolist()
        tmax += 1 if tmax == tmin else 0
        ngenx = ngenx[:, tmin]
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
        # rstats = runningstats.Stats(dim=0, eps=self.eps)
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
        #     rstats.add(dist)
        #     if rstats.count > 500:
        #         break

        # pgen
        _, pgen = heun_pred_loop(ngenx, tsteps1, tsteps2, ygen)

        # Loop generated samples
        print("Loop...")
        ret_idx = []
        for i in range(bg):
            ii = [i]  # trick to keep the dim
            desc = f"Sample {i+1:2d}/{bg:2d}"
            # Loop training data
            all_idx = []
            all_sim = []
            all_dist = []
            for batch in self.progbar(dl_train, desc=desc):
                idx, xtra, ytra = batch[:3]
                # sim
                sim_y = tops.cosine_similarity(ygen[ii], ytra, dim=-1)
                sim_x = tops.cosine_similarity(xgen[ii], xtra, dim=(-1, -2, -3))
                sim = sim_x
                same_class = sim_y > 0.99
                # ptra
                ntrax = ngenx[ii] + self.alpha * (xtra - xgen[ii])
                ctra = ygen[ii] + self.alpha * (ytra - ygen[ii])
                _, ptra = heun_pred_loop(ntrax, tsteps1, tsteps2, ctra)
                # Different
                dist = (pgen[ii] - ptra).pow(2)  # bt,ng,c,h,w
                # dist = rstats.zscore(dist)
                dist = dist.mean((-1, -2, -3))  # .sqrt()  # bt,ng

                # dif = rearrange(xtra - xgen[ii], "bt c h w -> bt 1 c h w")
                # dist = dist / (dif.pow(2).mean((-1, -2, -3)).sqrt() + self.eps)

                # # print()
                # tmp = torch.cat(
                #     [pgen[ii], (pgen[ii] - ptra[:20]).pow(2) * 20 - 1], dim=0
                # )
                # # tmp = torch.cat([pgen[ii], ptra[:20]], dim=0)
                # tmp = rearrange(tmp, "bt ng c h w -> (bt ng) c h w")
                # tmp = ((tmp + 1) / 2).clamp(min=0, max=1)
                # image_utils.save_image_grid(tmp, "erase.png", ncols=ng)
                # # print(dist[10:20].T)
                # # input()
                # sys.exit()

                dist = dist.mean(-1)  # bt
                # Append bt
                all_idx.append(idx[same_class])
                all_sim.append(sim[same_class])
                all_dist.append(dist[same_class])

                if len(all_idx) >= 5:
                    break

            all_idx = torch.cat(all_idx, dim=0)  # bt
            all_sim = torch.cat(all_sim, dim=0)  # bt
            all_dist = torch.cat(all_dist, dim=0)  # bt

            rho_p = stats.pearsonr(
                all_sim.cpu().numpy(), -all_dist.cpu().numpy()
            ).statistic
            rho_k = stats.kendalltau(
                all_sim.cpu().numpy(), -all_dist.cpu().numpy()
            ).statistic
            print(rho_p, rho_k)
            input()

            # Collect indices
            isort = all_dist.argsort(descending=False)
            if len(isort) > top_k_attrib:
                isort = isort[:top_k_attrib]
            ret_idx.append(all_idx[isort].cpu())
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
