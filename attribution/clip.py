import sys, os
import torch, torchvision
import open_clip
import torch.nn.functional as F
from torchvision.transforms import ToPILImage

sys.path.append(os.getcwd())
from utils import print_utils


class Attributor(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        method_path,
        device="cuda",
        batch_size=256,
        path_clip_weights="pointer_to/cache/",
    ):
        self.conf = conf
        self.fabric = fabric
        self.model = model
        self.method_path = method_path
        self.device = device
        self.batch_size = batch_size

        # CLIP model
        print("Loading CLIP Model...")
        self.clip_model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="laion2b_s32b_b82k", cache_dir=path_clip_weights
        )
        self.clip_model.eval()  # model in train mode by default, impacts some models with BatchNorm or stochastic depth active
        self.tokenizer = open_clip.get_tokenizer(
            "ViT-L-14", cache_dir=path_clip_weights
        )  # ViT-L-14 - 768 dim embeddings
        self.clip_model = self.clip_model.to(device=self.device)

    def run(
        self,
        dl_train,
        samp_gen_attrib_x,
        samp_gen_attrib_y,
        extra,
        top_k_attrib,
    ):
        ds_train = dl_train.dataset
        progbar = lambda it, desc=None: print_utils.myprogbar(
            it, desc=desc, leave=True, doit=self.fabric.is_global_zero
        )

        # top_k_attrib = self.conf.attribution.top_k_attrib  # to be done later
        to_pil = ToPILImage()
        if not os.path.exists(os.path.join(self.method_path, "clip_feats-train.pt")):
            all_clip_feats = []
            all_clip_idx = []
            with torch.no_grad():
                for batch in progbar(dl_train):
                    if len(batch) == 2:
                        idx, x = batch
                        y = None
                    elif len(batch) >= 3:
                        idx, x, y = batch[:3]
                    else:
                        raise NotImplementedError

                    x = ds_train.denormalize(x.cpu(), to_uint=True)
                    images = [to_pil(img) for img in x]  # list of PIL images

                    # Apply CLIP preprocessing (expects PIL images)
                    x = torch.stack([self.preprocess(img) for img in images])

                    x = x.float().to(self.device)
                    img_feats = self.clip_model.encode_image(x)
                    img_feats = F.normalize(img_feats, dim=-1)
                    all_clip_feats.append(img_feats.cpu())
                    all_clip_idx.append(idx.cpu())

                clip_feats_train = torch.cat(all_clip_feats, dim=0)
                clip_idx_train = torch.cat(all_clip_idx, dim=0)
                # print(clip_feats_train.shape, all_clip_idx.shape)

                if self.fabric.is_global_zero:
                    fn = os.path.join(self.method_path, "clip_feats-train.pt")
                    torch.save([clip_feats_train, clip_idx_train], fn)
        else:
            print("Load stored CLIP embeddings for train set...")
            fn_clip = os.path.join(self.method_path, "clip_feats-train.pt")
            clip_feats_train, clip_idx_train = torch.load(
                fn_clip, weights_only=True, map_location="cpu"
            )
            print(" ", clip_feats_train.size())

        with torch.no_grad():
            x = ds_train.denormalize(samp_gen_attrib_x.cpu(), to_uint=True)
            images = [to_pil(img) for img in x]  # list of PIL images

            # Apply CLIP preprocessing (expects PIL images)
            x = torch.stack([self.preprocess(img) for img in images])

            x = x.float().to(self.device)
            samp_img_feats = self.clip_model.encode_image(x)
            samp_img_feats = F.normalize(samp_img_feats, dim=-1).cpu()

        cosine_sim = samp_img_feats @ clip_feats_train.T
        print(f"Cosine similarity matrix of {cosine_sim.shape}")  # 100*50k for CIFAR10
        sorted_sim, sorted_idx = torch.sort(cosine_sim, descending=True)

        return sorted_idx[:, :top_k_attrib]
