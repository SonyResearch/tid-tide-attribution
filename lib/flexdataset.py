import sys, os
import torch, torchvision

###################################################################################################


class Dataset(torch.utils.data.Dataset):

    def __init__(
        self,
        conf,
        split,
        seed=44,
        verbose=False,
        return_caption=False,
    ):
        # Params
        self.split = split
        self.rng = torch.Generator("cpu").manual_seed(seed)
        self.verbose = verbose
        self.return_caption = return_caption
        # Load metadata
        self.meta = torch.load(
            os.path.join(conf.path, "metadata.pt"), weights_only=True, mmap="cpu"
        )
        # Select partition
        if split.startswith("full"):
            self.filenames = []
            for part in ["train", "valid", "test"]:
                if part in self.meta["filenames"]:
                    self.filenames += self.meta["filenames"][part]
        elif split.startswith("orig-"):
            part = split.split("-")[-1]
            self.filenames = self.meta["filenames"][part]
        elif split.startswith("half-"):
            part = split.split("-")[-1]
            filenames = self.meta["filenames"]["train"]
            ids = torch.randperm(len(filenames), generator=self.rng)
            if part == "a":
                ids = ids[: len(ids) // 2]
            else:
                ids = ids[len(ids) // 2 :]
            self.filenames = [filenames[i] for i in ids]
        else:
            raise NotImplementedError
        # Expand path
        for i in range(len(self.filenames)):
            self.filenames[i] = os.path.join(conf.path, self.filenames[i])
        # Transform
        self.normalize = torchvision.transforms.Normalize(
            mean=self.meta["image_mean"],
            std=self.meta["image_std"],
            inplace=True,
        )
        # Print
        if self.verbose:
            print(f"  {conf.name} :: {self.split} :: {len(self.filenames)} images")

    def __len__(self):
        return len(self.filenames)

    def set_num_datapoints(self, n, seed=None):
        if n <= len(self.filenames):
            if seed is not None:
                ids = torch.randperm(
                    len(self.filenames), generator=torch.Generator().manual_seed(seed)
                )
            else:
                ids = torch.randperm(len(self.filenames), generator=self.rng)
            filenames = self.filenames[:]
            self.filenames = [filenames[i] for i in ids[:n]]
            msg = f"  Set dataset size to {n} (sampled data)"
        else:
            msg = f"  With {n}>{len(self.filenames)} we keep the dataset a is"
        if self.verbose:
            print(msg)

    def __getitem__(self, idx):
        tmp = torch.load(self.filenames[idx], weights_only=True, mmap="cpu")
        if len(tmp) == 3:
            i, x, y = tmp
        elif len(tmp) == 4:
            i, x, y, c = tmp
        else:
            raise NotImplementedError
        x = self.normalize(x.float() / 255)
        if self.return_caption:
            return i, x, y, c
        return i, x, y

    def denormalize(self, x, to_uint=False):
        assert x.ndim >= 3
        mean = self.meta["image_mean"].to(dtype=x.dtype, device=x.device)
        std = self.meta["image_std"].to(dtype=x.dtype, device=x.device)
        while mean.ndim < x.ndim:
            mean = mean.unsqueeze(0)
            std = std.unsqueeze(0)
        x = (x * std + mean).clamp(min=0, max=1)
        if to_uint:
            x = (255.5 * x).to(torch.uint8)
        return x


###################################################################################################
