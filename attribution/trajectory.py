import torch

from einops import rearrange
from tqdm import tqdm


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cuda",
        batch_size=128,
        num_workers=8,
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size
        self.num_workers = num_workers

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

        radius = t_steps[0][:-1] * torch.sqrt(torch.tensor(dims))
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

        xgen = rearrange(samp_gen_attrib_x, "b c h w -> b (c h w)").to(self.device)
        noised1 = rearrange(noised1, "b t c h w -> b t (c h w)").to(self.device)
        expect1 = rearrange(expect1, "b t c h w -> b t (c h w)").to(self.device)
        print(t_steps.shape, noised1.shape, expect1.shape)

        attrib_idx = []
        with torch.no_grad():
            for id, (sample_x, sample_y) in enumerate(zip(xgen, samp_gen_attrib_y)):

                torch.cuda.empty_cache()
                all_idx, dist_q, theta, all_y = [], [], [], []
                for batch in tqdm(
                    dl_train,
                    total=len(dl_train),
                    desc=f"Computing distance for attrib sample {id}",
                ):

                    if len(batch) == 2:
                        idx, x = batch
                        y = None
                    elif len(batch) >= 3:
                        idx, x, y = batch[:3]
                    else:
                        raise NotImplementedError

                    bsz = x.shape[0]
                    x = rearrange(x, "b c h w -> b (c h w)")
                    x = (
                        x.unsqueeze(1).expand(-1, noised1.shape[1], -1).to(self.device)
                    )  # [128, 32, 3072]
                    y = (
                        y.unsqueeze(1).expand(-1, noised1.shape[1], -1).to(self.device)
                    )  # [128, 32, 10]

                    all_idx.append(idx)
                    all_y.append(y)

                    dist = x - noised1[id]
                    dist_q.append(
                        torch.abs(torch.norm(dist, dim=-1) - radius)
                    )  # [bs, 32]

                    dist2 = (expect1[id] - noised1[id]).unsqueeze(0).expand(bsz, -1, -1)
                    dist = torch.nn.functional.normalize(dist, dim=-1)
                    dist2 = torch.nn.functional.normalize(dist2, dim=-1)
                    cos_sim = (dist * dist2).sum(dim=-1)
                    theta.append(cos_sim)  # [bs, 32]

                dist_q = torch.cat(dist_q, dim=0)  # [50k,32]
                theta = torch.cat(theta, dim=0)  # [50k,32]
                all_y = torch.cat(all_y, dim=0)  # [50k,32,10]
                all_idx = torch.cat(all_idx, dim=0)

                sample_y_ = sample_y.repeat(all_y.shape[0], all_y.shape[1], 1).to(
                    self.device
                )
                y1 = torch.nn.functional.normalize(sample_y_, dim=-1)
                y2 = torch.nn.functional.normalize(all_y, dim=-1)
                cos_sim2 = (y1 * y2).sum(dim=-1)  # [bs, 32]

                S_cond = torch.maximum(torch.tensor(0), cos_sim2)
                S_img = torch.exp(-dist_q) * theta
                sim = S_cond * S_img

                sim = sim.mean(dim=1)  # mean across timesteps
                ids = torch.argsort(sim, dim=-1, descending=True)
                ids = ids[:top_k_attrib]

                attrib_idx.append(all_idx[ids])

        attrib_idx = torch.stack(attrib_idx)
        print(attrib_idx.shape)
        return attrib_idx
