import sys, os, argparse
import warnings
import torch
from tqdm import tqdm
import open_clip
import torch.nn.functional as F
import numpy as np
from torchvision.transforms import ToPILImage

sys.path.append(os.getcwd())
from utils import print_utils

parser = argparse.ArgumentParser()
parser.add_argument("--folder", type=str, default=None, required=True)
parser.add_argument("--tag_ref", type=str, default="ref", required=False)
parser.add_argument("--tag_gen", type=str, default="gen", required=False)
parser.add_argument("--batch_size", type=int, default=256, required=False)
parser.add_argument("--nworkers", type=int, default=4, required=False)
parser.add_argument("--device", type=str, default="cuda", required=False)
parser.add_argument(
    "--path_clip_weights", type=str, default="pointer_to/cache/", required=False
)
parser.add_argument("extra", nargs="*")
args = parser.parse_args()
print_utils.print_config(args, bar="==")

###############################################################################

# Data
print("Load samples...")
fn_ref = os.path.join(args.folder, args.tag_ref + ".pt")
fn_gen = os.path.join(args.folder, args.tag_gen + ".pt")
samp_ref_x, samp_ref_y = torch.load(fn_ref, weights_only=True)
print(" ", samp_ref_x.size())
samp_gen_x, samp_gen_y = torch.load(fn_gen, weights_only=True)
print(" ", samp_gen_x.size())

# CLIP model
print("Loading CLIP Model...")
clip_model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-L-14", pretrained="laion2b_s32b_b82k", cache_dir=args.path_clip_weights
)
clip_model.eval()  # model in train mode by default, impacts some models with BatchNorm or stochastic depth active
tokenizer = open_clip.get_tokenizer(
    "ViT-L-14", cache_dir=args.path_clip_weights
)  # ViT-L-14 - 768 dim embeddings
clip_model = clip_model.to(device=args.device)
logit_scale = (
    clip_model.logit_scale.exp()
)  # torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07)).exp()

# Loop
print("Update stats...")
clip_scores_real, clip_scores_gen = [], []
to_pil = ToPILImage()

with torch.no_grad():
    for samples, text_embs, real in zip(
        [samp_ref_x, samp_gen_x], [samp_ref_y, samp_gen_y], [True, False]
    ):
        desc = "Real" if real else "Gen"
        for i in tqdm(
            range(0, len(samples), args.batch_size), ascii=True, ncols=80, desc=desc
        ):
            if i + args.batch_size > len(samples):
                x = samples[i:]
                y = text_embs[i:]
            else:
                x = samples[i : i + args.batch_size]
                y = text_embs[i : i + args.batch_size]

            images = [to_pil(img) for img in x]  # list of PIL images

            # Apply CLIP preprocessing (expects PIL images)
            x = torch.stack([preprocess(img) for img in images])

            x = x.float().to(args.device)
            img_feats = clip_model.encode_image(x)
            img_feats = F.normalize(img_feats, dim=-1)
            text_feats = y.float().to(device=args.device)

            # cosine similarity as logits
            logits_per_image = (img_feats * text_feats).sum(
                dim=1
            )  # img_feats @ text_feats.t()
            if real:
                clip_scores_real.append(torch.clamp(logits_per_image, min=0.0))
            else:
                clip_scores_gen.append(torch.clamp(logits_per_image, min=0.0))

# Compute
print("Compute...")
clip_scores_real = torch.cat(clip_scores_real, dim=0)
print(f"  Real CLIP Score = {clip_scores_real.mean().item():.3f}")
clip_scores_gen = torch.cat(clip_scores_gen, dim=0)
print(f"  Gen CLIP Score = {clip_scores_gen.mean().item():.3f}")
