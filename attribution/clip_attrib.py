import sys, os
import torch, torchvision
import open_clip
import torch.nn.functional as F
from torchvision.transforms import ToPILImage

sys.path.append(os.getcwd())    
from utils import print_utils


class CLIPAttrib(object):

    def __init__(
        self,
        conf,
        fabric,
        model,
        device="cuda",
        batch_size=256,
        path_clip_weights="pointer_to/cache/"
    ):
        self.conf = conf  
        self.fabric = fabric
        self.model = model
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
        ds_train,
        dl_train,
        method_path,
        samp_gen_attrib,
        samp_gen_ref,
        num_attrib=50
    ):
        progbar = lambda it, desc=None: print_utils.myprogbar(
            it, desc=desc, leave=True, doit=self.fabric.is_global_zero
        )

        samp_gen_attrib_x, samp_gen_attrib_y = samp_gen_attrib
        normalize = torchvision.transforms.Normalize(
            mean=0.5,
            std=0.5,
            inplace=True,
        )
        samp_gen_attrib_x = normalize(samp_gen_attrib_x)
        # print("Max: ",xx.max()," Min: ",xx.min())  # x is in [-1, 1]

        # num_attrib = self.conf.attribution.num_attrib  # to be done later
        to_pil = ToPILImage()
        if not os.path.exists(os.path.join(method_path, "clip_feats_train.pt")):
            all_clip_feats, all_clip_idx = [], []
            with torch.no_grad():
                for batch in progbar(dl_train):
                    if len(batch) == 2:
                        idx, x = batch
                        y = None
                    elif len(batch) >= 3:
                        idx, x, y = batch[:3]
                    else:
                        raise NotImplementedError

                    images = [to_pil(img) for img in x]  # list of PIL images

                    # Apply CLIP preprocessing (expects PIL images)
                    x = torch.stack([self.preprocess(img) for img in images])
                    
                    x = x.float().to(self.device)
                    img_feats = self.clip_model.encode_image(x)
                    img_feats = F.normalize(img_feats, dim=-1).cpu()
                    all_clip_feats.append(img_feats)
                    all_clip_idx.append(idx)

                clip_feats_train = torch.cat(all_clip_feats, dim=0)
                all_clip_idx = torch.cat(all_clip_idx, dim=0)
                print(clip_feats_train.shape, all_clip_idx.shape)

                if self.fabric.is_global_zero:
                    fn = os.path.join(method_path, "clip_feats_train.pt")
                    torch.save(clip_feats_train, fn)
                    # fn2 = os.path.join(method_path, "clip_idx_train.pt")
                    # torch.save(all_clip_idx, fn2)
        else:
            print("Load stored CLIP embeddings for train set...")
            fn_clip = os.path.join(method_path, "clip_feats_train.pt")
            clip_feats_train = torch.load(fn_clip, weights_only=True)
            print(" ", clip_feats_train.size())

        with torch.no_grad():
            images = [to_pil(img) for img in samp_gen_attrib_x]  # list of PIL images

            # Apply CLIP preprocessing (expects PIL images)
            x = torch.stack([self.preprocess(img) for img in images])
            
            x = x.float().to(self.device)
            samp_img_feats = self.clip_model.encode_image(x)
            samp_img_feats = F.normalize(samp_img_feats, dim=-1).cpu()

        cosine_sim = samp_img_feats @ clip_feats_train.T  
        print(cosine_sim.shape)     # 100*50k for CIFAR10
        sorted_sim, sorted_idx = torch.sort(cosine_sim, descending=True)

        all_idx = []
        for samp_id in sorted_idx:
            all_idx.append(samp_id[:num_attrib])

        all_idx = torch.cat(all_idx, dim=0)
        # print(all_idx.shape, all_idx)

        tot = num_attrib*len(samp_gen_attrib_x)
        fn3 = os.path.join(method_path, f"remove_idx_train_top{tot}.pt")
        torch.save(all_idx, fn3)
        
