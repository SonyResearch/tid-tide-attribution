import sys, os
import torch
from einops import rearrange, repeat
from copy import deepcopy

from lib import augment
from lib import tensor_ops as tops
from utils import print_utils, pytorch_utils

DEBUG_MODE = False
DEBUG_PARAM_NAMES = False


###########################################################################
###########################################################################


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        seed=45,
        batch_size=100,
        num_noises=50,
        lr_factor=10,
        lamb=0.05,
        loss_null=1,
        max_steps=None,
        frozen_params=[
            "encoder.",
            "decoder.",
            "s_embedder.",
            # "y_embedder.",
            ".xdrop",
            "a_embedder.",
            "x_embedder.",
            "pos_enc.",
            ".attention.qkv",
            ".attention.proj",
            # ".mlp.",
            ".adapter.",
            "unpatchify.",
            "last.",
            ".bias",
        ],
        use_aug=False,
        force_same_noise_train=False,
        force_same_noise_infer=True,
        t_sched=0.7,
        force_t_sched_train=False,
        use_loss_ratio=True,
        eps=1e-3,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model.cpu()
        self.method_path = method_path
        self.device = device

        self.batch_size = num_noises if batch_size is None else batch_size
        self.num_noises = num_noises
        self.conf.training.optim.lr /= lr_factor
        self.lamb = lamb
        self.loss_null = loss_null
        self.max_steps = max_steps
        self.frozen_params = frozen_params
        self.use_aug = use_aug
        self.force_same_noise_train = force_same_noise_train
        self.force_same_noise_infer = force_same_noise_infer
        self.t_sched = t_sched
        self.force_t_sched_train = force_t_sched_train
        self.use_loss_ratio = use_loss_ratio
        self.eps = eps

        if self.use_aug:
            self.augment = augment.Augmentations(self.conf.augmentation)
        if self.force_t_sched_train:
            assert self.batch_size == self.num_noises
        self.progbar = lambda it, desc=None: print_utils.myprogbar(
            it, desc=desc, leave=True, doit=self.fabric.is_global_zero
        )
        self.fabric.seed_everything(seed, workers=True)

        if DEBUG_PARAM_NAMES:
            for name, pars in self.model.module.named_parameters():
                print(name)
            sys.exit()

    ###########################################################################

    def run(
        self,
        dl_train,
        xgen,
        ygen,
        extra,
        top_k_attrib,
    ):
        if DEBUG_MODE:
            print("\n!!!!! DEBUG MODE !!!!!\n")

        # Dataloaders
        dl_inference = torch.utils.data.DataLoader(
            dl_train.dataset,
            batch_size=max(1, (16 * self.batch_size) // self.num_noises),
            shuffle=False,
            num_workers=8,
            drop_last=False,
        )
        dl_unlearn = torch.utils.data.DataLoader(
            dl_train.dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=8,
            drop_last=True,
        )
        dl_inference, dl_unlearn = self.fabric.setup_dataloaders(
            dl_inference, dl_unlearn
        )

        # Auto-setup?
        if self.t_sched == "auto":
            self.t_sched = self.estimate_t_sched(dl_unlearn)
        if self.loss_null == "auto":
            model = deepcopy(self.model.module).to(self.device)
            self.loss_null = self.estimate_null_loss(model, dl_unlearn)

        # Inference (original model)
        print("Original losses...")
        model = deepcopy(self.model.module).to(self.device)
        all_idx, loss_t, noiseinfo = self.compute_inference_losses(model, dl_inference)
        loss_t = loss_t.unsqueeze(0)  # 1,Nt,Nn

        # Loop samples
        loss_u = []
        loss_c = []
        for i in range(len(xgen)):
            print(f"Sample {i+1}/{len(xgen)}...")
            # Unlearn
            model = deepcopy(self.model.module).to(self.device)
            model = self.compute_unlearning(model, dl_unlearn, xgen[i], ygen[i])
            # Inference (unlearned model)
            _, losses, _ = self.compute_inference_losses(
                model, dl_inference, noiseinfo=noiseinfo
            )
            loss_u.append(losses)
            # Inference (force class)
            _, losses, _ = self.compute_inference_losses(
                model, dl_inference, noiseinfo=noiseinfo, force_y=ygen[i]
            )
            loss_c.append(losses)
            if DEBUG_MODE and i + 1 >= 3:
                break
        loss_u = torch.stack(loss_u, dim=0)  # Ng,Nt,Nn
        loss_c = torch.stack(loss_c, dim=0)  # Ng,Nt,Nn
        if DEBUG_MODE:
            print("Loss sizes =", loss_t.size(), loss_u.size())
            print(loss_t[0])
            print(loss_u[0])

        # Scores
        scores = self.compute_scores(loss_t, loss_u, loss_c)
        if DEBUG_MODE:
            print("Scores")
            print(scores[0])

        # Get top-k
        ret_idx = get_topk(top_k_attrib, all_idx, scores)

        return ret_idx, all_idx, scores

    ###########################################################################

    @torch.inference_mode()
    def compute_inference_losses(self, model, dl, noiseinfo=None, force_y=None):
        # Need noiseinfo?
        if noiseinfo == None:
            for batch in dl:
                idx, x, y = batch[:3]
                break
            noiseinfo = self.get_noise_info([self.num_noises] + list(x.size()[1:]))
        # Prepare
        model.eval()
        noise, sigma, weight = noiseinfo
        # Loop
        idxs = []
        losses = []
        num = 0
        for batch in self.progbar(dl, desc="Inference"):
            # Prepare
            idx, x, y = batch[:3]
            bsz = len(x)
            x = repeat(x, "b c h w -> (n b) c h w", n=len(noise))
            y = repeat(y, "b d -> (n b) d", n=len(noise))
            if force_y is not None:
                y = repeat(force_y, "d -> b d", b=len(y))
            if self.force_same_noise_infer:
                n = repeat(noise, "n c h w -> (n b) c h w", b=bsz)
                s = repeat(sigma, "n -> (n b)", b=bsz)
                w = repeat(weight, "n 1 1 1 -> (n b) 1 1 1", b=bsz)
            else:
                n, s, w = self.get_noise_info(x.size())
            # Predict
            xhat = self.get_model_pred(model, x, n, s, y)
            # Loss
            loss = self.get_model_loss(x, xhat, w=w, reduction="pixels")
            loss = rearrange(loss, "(n b) -> b n", b=bsz)
            if not self.force_same_noise_infer:
                loss = loss.mean(-1)
            idxs.append(idx)
            losses.append(loss)
            num += len(loss)
            if DEBUG_MODE and num >= 500:
                break
        idxs = torch.cat(idxs, dim=0)
        losses = torch.cat(losses, dim=0)
        return idxs, losses, noiseinfo

    def compute_unlearning(self, model, dl, xgen_i, ygen_i):
        # Prepare
        model.train()
        optim = pytorch_utils.get_optimizer(self.conf.training.optim, model)
        optim = self.fabric.setup_optimizers(optim)
        for name, pars in model.named_parameters():
            pars.requires_grad = not self.is_frozen_param(name)
        # Loop
        epoch = 0
        step = 0
        while True:
            for batch in self.progbar(dl, desc=f"Unlearn {epoch+1:d}"):
                # Prepare
                xr = batch[1]
                yr = batch[2]
                ar = None
                xf = repeat(xgen_i, "c h w -> b c h w", b=len(xr))
                yf = repeat(ygen_i, "d -> b d", b=len(xr))
                af = None
                if self.use_aug:
                    with torch.inference_mode():
                        xr, ar = self.augment(xr)
                        xf, af = self.augment(xf)
                    xr, ar = xr.clone(), ar.clone()
                    xf, af = xf.clone(), af.clone()
                # Predict
                nr, sr, wr = self.get_noise_info(xr.size(), training=True)
                if self.force_same_noise_train:
                    nf, sf, wf = nr, sr, wr
                else:
                    nf, sf, wf = self.get_noise_info(xf.size(), training=True)
                xrhat = self.get_model_pred(model, xr, nr, sr, yr, a=ar)
                xfhat = self.get_model_pred(model, xf, nf, sf, yf, a=af)
                # Losses
                lr = self.get_model_loss(xr, xrhat, w=wr)
                lf = self.get_model_loss(xf, xfhat, w=wf)
                loss = lr - self.lamb * lf
                if DEBUG_MODE:
                    print(f"    L = {lr.item():.3f} vs {lf.item():.3f}")
                # Done?
                if (self.loss_null is not None and lf > self.loss_null) or (
                    self.max_steps is not None and step >= self.max_steps
                ):
                    return model
                # Step
                optim.zero_grad(set_to_none=True)
                self.fabric.backward(loss)
                optim.step()
                step += 1
            epoch += 1

    @torch.inference_mode()
    def compute_scores(self, loss_t, loss_u, loss_c):
        # Loss comparison
        if self.use_loss_ratio:
            scores = (loss_u - loss_t) / (loss_c + self.eps)
        else:
            scores = loss_u - loss_t
        if self.force_same_noise_infer:
            scores = scores.mean(-1)  # Ng,Nt
        return scores

    ###########################################################################

    def get_noise_info(self, size, training=False):
        if not self.force_t_sched_train and (training or self.t_sched is None):
            s = torch.randn([size[0], 1, 1, 1], device=self.device)
            sigma = (self.model.sigma_P_std * s + self.model.sigma_P_mean).exp()
        else:
            num = int(size[0] / self.t_sched)
            s = torch.arange(num, device=self.fabric.device)
            s = rearrange(s, "n -> n 1 1 1")
            sigma_min = self.conf.model.sampler.sigma_min
            sigma_max = self.conf.model.sampler.sigma_max
            rho = self.conf.model.sampler.rho
            sigma = (
                sigma_max ** (1 / rho)
                + s / (num - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
            ) ** rho
            sigma = sigma[: size[0]]
        noise = sigma * torch.randn(size, device=self.device)
        weight = (sigma**2 + self.model.sigma_data**2) / (
            sigma * self.model.sigma_data
        ) ** 2
        return noise, sigma.view(-1), weight

    def get_model_pred(self, model, x, n, s, y, a=None):
        return model(x + n, s, y=y, a=a)

    def get_model_loss(self, x, xhat, w=None, reduction="mean"):
        if w == None:
            w = 1
        loss = w * (xhat - x).pow(2)
        if reduction is None or reduction == "none":
            pass
        elif reduction == "mean":
            loss = loss.mean()
        elif reduction == "pixels":
            loss = loss.mean((-1, -2, -3))
        else:
            raise NotImplementedError
        return loss

    def is_frozen_param(self, name):
        for txt in self.frozen_params:
            if txt in name:
                return True
        return False

    ###########################################################################

    @torch.inference_mode()
    def estimate_t_sched(self, dl, num_consec=3, qtl=0.05):
        distances = []
        prev_x = []
        for batch in self.progbar(dl, desc="Distances"):
            _, x, _ = batch[:3]
            if len(prev_x) > 0:
                a = rearrange(x, "b c h w -> b (c h w)")
                b = rearrange(torch.cat(prev_x, dim=0), "b c h w -> b (c h w)")
                dist = tops.pairwise_distance_matrix(a, b, mode="neuc")
                distances.append(dist.view(-1).cpu())
            prev_x.append(x)
            if len(prev_x) > num_consec:
                prev_x = prev_x[1:]
            if DEBUG_MODE and len(distances) > 10:
                break
        distances = torch.cat(distances, dim=0)
        self.t_sched, tmp = 1, self.t_sched
        _, sigma, _ = self.get_noise_info([self.num_noises] + list(x.size()[1:]))
        self.t_sched = tmp
        distances, _ = torch.sort(distances, descending=False)
        threshold = distances[int(qtl * len(distances))] / 2
        pc = (sigma > threshold).float().mean()
        print(f"Estimated pc={pc:.2f}")
        return pc

    @torch.inference_mode()
    def estimate_null_loss(self, model, dl, num_estimates=1000):
        model.eval()
        losses = []
        num = 0
        for batch in self.progbar(dl, desc="Null loss"):
            _, x, y = batch[:3]
            n, s, w = self.get_noise_info(x.size(), training=True)
            for p in model.parameters():
                idx = torch.randperm(p.numel())
                p.copy_(p.view(-1)[idx].view(p.size()))
            xhat = self.get_model_pred(model, x, n, s, y)
            l = self.get_model_loss(x, xhat, w=w, reduction="pixels")
            losses.append(l)
            num += len(l)
            if num >= num_estimates:
                break
        losses = torch.cat(losses, dim=0)
        loss_null = losses.mean().item()
        print(f"Estimated L_null={loss_null:.3f}")
        return loss_null


###########################################################################
###########################################################################


@torch.inference_mode()
def get_topk(topk, all_idx, scores):
    # Sort and get correct indices
    ids = torch.argsort(scores, dim=-1, descending=True)
    ids = ids[:, :topk]
    ret_idx = []
    for i in range(len(ids)):
        ret_idx.append(all_idx[ids[i]])
    ret_idx = torch.stack(ret_idx, dim=0)
    return ret_idx


###########################################################################
###########################################################################
