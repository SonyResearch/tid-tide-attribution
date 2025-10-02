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
        batchsize=64,
        num_timesteps=32,
        num_noisings=20,
        tau=2,
        tinterval=[0.05, 0.6],
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batchsize = batchsize
        self.num_timesteps = num_timesteps
        self.num_noisings = num_noisings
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
        self.model.eval()

        # Setup dataloader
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

        # Declare variables
        nt, nn = self.num_timesteps, self.num_noisings
        bg = len(samp_gen_attrib_x)
        tmin = int(self.tinterval[0] * nt)
        tmax = int(self.tinterval[1] * nt)
        cfg = self.conf.model.sampler.cfg

        # Get timesteps
        sigma_max = self.conf.model.sampler.sigma_max
        sigma_min = self.conf.model.sampler.sigma_min
        rho = self.conf.model.sampler.rho
        step_indices = torch.arange(nt, device=self.fabric.device)
        tsteps = (
            sigma_max ** (1 / rho)
            + step_indices
            / (nt - 1)
            * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
        ) ** rho

        # Select timesteps
        tsteps = tsteps[tmin:tmax]
        nt = len(tsteps)

        # Get needed variables
        xgen = repeat(samp_gen_attrib_x, "bg c h w -> nt bg c h w", nt=nt)
        ygen = repeat(samp_gen_attrib_y, "bg d -> nt bg d", nt=nt)
        tstep_ = rearrange(tsteps, "nt -> nt 1 1 1 1")
        noises = []
        for _ in range(nn):
            noise = tstep_ * torch.randn_like(xgen[:, :1])
            noises.append(noise)

        # Compute xgen expectations
        ygen = rearrange(ygen, "nt bg d -> (nt bg) d")
        tstep_ = repeat(tsteps, "nt -> nt bg", bg=bg)
        tstep_ = rearrange(tstep_, "nt bg -> (nt bg)")
        egens = []
        for noise in noises:
            xnoised = xgen + noise
            xnoised = rearrange(xnoised, "nt bg c h w -> (nt bg) c h w")
            expect = cfg * self.model(xnoised, tstep_, y=ygen)
            expect += (1 - cfg) * self.model(xnoised, tstep_)
            expect = rearrange(expect, "(nt bg) c h w -> nt bg (c h w)", nt=nt)
            egens.append(expect)

        # Compute train expectations
        all_idx = []
        all_scores = []
        for batch in self.progbar(dl_train):
            # Prepare
            if len(batch) >= 3:
                idx, xtrain, ytrain = batch[:3]
            else:
                raise NotImplementedError
            bt = len(idx)
            xtrain = repeat(xtrain, "bt c h w -> nt bt c h w", nt=nt)
            ytrain = repeat(ytrain, "bt d -> nt bt d", nt=nt)
            # Compute xtrain expectations
            ytrain = rearrange(ytrain, "nt bt d -> (nt bt) d")
            tstep_ = repeat(tsteps, "nt -> nt bt", bt=bt)
            tstep_ = rearrange(tstep_, "nt bt -> (nt bt)")
            etrains = []
            for noise in noises:
                xnoised = xtrain + noise
                xnoised = rearrange(xnoised, "nt bt c h w -> (nt bt) c h w")
                expect = cfg * self.model(xnoised, tstep_, y=ytrain)
                expect += (1 - cfg) * self.model(xnoised, tstep_)
                expect = rearrange(expect, "(nt bt) c h w -> nt bt (c h w)", nt=nt)
                etrains.append(expect)

            # Compute differences
            scores = 0
            for egen, etrain in zip(egens, etrains):
                egen = torch.nn.functional.normalize(egen, dim=-1)
                etrain = torch.nn.functional.normalize(etrain, dim=-1)
                scores += torch.bmm(egen, etrain.transpose(1, 2))
            scores /= len(egens)

            # Append
            all_idx.append(idx.cpu())
            all_scores.append(scores.cpu())

        all_idx = torch.cat(all_idx, dim=0)
        all_scores = torch.cat(all_scores, dim=-1)  # ng,bg,bt

        # Softmax & average
        all_scores = (all_scores / self.tau).softmax(dim=-1).mean(0)

        # Sort and get correct indices
        ids = torch.argsort(all_scores, dim=-1, descending=True)
        ids = ids[:, :top_k_attrib]
        ret_idx = []
        for i in range(len(ids)):
            ret_idx.append(all_idx[ids[i]])
        ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
