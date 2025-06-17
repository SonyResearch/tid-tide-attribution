import sys, os, argparse
from torchmetrics.image.fid import FrechetInceptionDistance
import warnings
import torch
from tqdm import tqdm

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
    "--path_inception_weights",
    type=str,
    default="pointer_to/cache/weights-inception-2015-12-05-6726825d.pth",
    required=False,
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

# Init FID
print("Init FID...")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fe_path = (
        None
        if not os.path.exists(args.path_inception_weights)
        else args.path_inception_weights
    )
    fid = FrechetInceptionDistance(
        feature=2048,
        reset_real_features=True,
        normalize=False,  # we use image values 0..255 (torch.uint8)
        input_img_size=list(samp_ref_x.size()[1:]),
        feature_extractor_weights_path=fe_path,
    ).to(args.device)
if fe_path is None:
    os.system(
        "mv "
        + os.path.expanduser("~")
        + "/.cache/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth "
        + args.path_inception_weights
    )
fid.eval()

# Loop
print("Update stats...")
with torch.inference_mode():
    for samples, real in zip([samp_ref_x, samp_gen_x], [True, False]):
        desc = "Real" if real else "Gen"
        for i in tqdm(
            range(0, len(samples), args.batch_size), ascii=True, ncols=80, desc=desc
        ):
            if i + args.batch_size > len(samples):
                x = samples[i:]
            else:
                x = samples[i : i + args.batch_size]
            if x.size(1) == 1:
                x = x.repeat([1, 3, 1, 1])
            x = x.to(args.device)
            fid.update(x, real=real)

# Compute
print("Compute...")
res = fid.compute().item()
print(f"  FID = {res:.2f}")

###############################################################################
