import torch

from einops import rearrange
from tqdm import tqdm
from lib import tensor_ops as tops


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cpu",
        batch_size=64,
        num_workers=8,
        num_tsteps=32
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.num_tsteps = num_tsteps

    def run(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        extra,
        top_k_attrib,
    ):
        t_steps, noised1, expect1 = extra["t_steps"], extra["noised1"], extra["expect1"]
        print(t_steps.shape, noised1.shape, expect1.shape)
        dims = samp_gen_attrib_x[0].view(-1).shape[0]
        print("Dims for computing radius: ", dims)

        total_tsteps= t_steps[0][:-1]
        radius = total_tsteps * torch.sqrt(torch.tensor(dims))
        radius = radius.to(self.device)
        print(radius.shape)

        ds_train = dl_train.dataset
        dl_train = torch.utils.data.DataLoader(
            ds_train,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False,
            persistent_workers=False,
            pin_memory=True,
        )
        dl_train = self.fabric.setup_dataloaders(dl_train)

        noised1 = rearrange(noised1, "b t c h w -> b t (c h w)").to(self.device)
        expect1 = rearrange(expect1, "b t c h w -> b t (c h w)").to(self.device)
        print(t_steps.shape, noised1.shape, expect1.shape)

        with torch.inference_mode():
            all_idx, dist_q, theta, all_y = [], [], [], []
            self.bsz = self.batch_size
            for it, batch in tqdm(
                enumerate(dl_train),
                total=len(dl_train),
                desc=f"Computing distance",
            ):
                
                if len(batch) == 2:
                    idx, x = batch
                    y = None
                elif len(batch) >= 3:
                    idx, x, y = batch[:3]
                else:
                    raise NotImplementedError

                bsz = x.shape[0]
                # print(bsz)
                if it == 0:
                    noised1 = noised1.unsqueeze(1).expand(-1, bsz, -1, -1)
                    expect1 = expect1.unsqueeze(1).expand(-1, bsz, -1, -1)
                if bsz != self.bsz:
                    print(bsz)
                    noised1 = noised1[:,:bsz,:,:]
                    expect1 = expect1[:,:bsz,:,:]
                self.bsz = bsz

                x = rearrange(x, "b c h w -> b (c h w)")
                x = (
                    x.unsqueeze(1).expand(-1, noised1.shape[2], -1).to(self.device)
                )  # [128, 32, 3072]

                all_idx.append(idx)
                all_y.append(y)

                dist = x - noised1  # [100, 128, 32, 3072]
                dist_q.append(
                    torch.abs(torch.norm(dist, dim=-1) - radius)
                )  # [100, bs, 32]

                dist2 = expect1 - noised1  #.unsqueeze(0).expand(-1, bsz, -1, -1)
                dist = torch.nn.functional.normalize(dist, dim=-1)
                dist2 = torch.nn.functional.normalize(dist2, dim=-1)
                cos_sim = (dist * dist2).sum(dim=-1)
                theta.append(cos_sim)  # [100, bs, 32]

                # Not using tops bcoz it computes pairwaise sim matrix which is very big and exceeds available memory (also not desirable here)!
                # dist = rearrange(dist, "b1 b2 t d -> (b1 b2 t) d")
                # dist2 = rearrange(dist2, "b1 b2 t d -> (b1 b2 t) d")
                # cos_sim = tops.pairwise_distance_matrix(dist,dist2,mode="cossim")
                # cos_sim = rearrange(cos_sim, "(b1 b2 t) d -> b1 b2 t d", b1=len(samp_gen_attrib_x), b2=bsz, t=self.num_tsteps)

            del dist, dist2, noised1, expect1
            torch.cuda.empty_cache()

            dist_q = torch.cat(dist_q, dim=1)  # [100,50k,32]
            theta = torch.cat(theta, dim=1)  # [100,50k,32]
            all_y = torch.cat(all_y, dim=0)  # [50k,32,10]
            all_idx = torch.cat(all_idx, dim=0)

            all_y = all_y.unsqueeze(0).expand(len(samp_gen_attrib_y), -1, -1)  # [100,50k,10]
            sample_y = samp_gen_attrib_y.unsqueeze(1).expand(-1, all_y.shape[1], -1).to(
                self.device
            )
            y1 = torch.nn.functional.normalize(sample_y, dim=-1)
            y2 = torch.nn.functional.normalize(all_y, dim=-1)
            cos_sim2 = (y1 * y2).sum(dim=-1)  # [100, bs]

            S_cond = torch.maximum(torch.tensor(0), cos_sim2)
            S_img = torch.exp(-dist_q) * theta
            S_img = S_img.mean(dim=2)  # mean across timesteps dimension        # [100, 50k]
            sim = S_cond * S_img

            ids = torch.argsort(sim, dim=-1, descending=True)
            ids = ids[:,:top_k_attrib]

            ret_idx = []
            for i in range(len(ids)):
                ret_idx.append(all_idx[ids[i]])
            ret_idx = torch.stack(ret_idx, dim=0)
        return ret_idx
