import sys, os, argparse
import torch, lightning
from einops import rearrange
from omegaconf import OmegaConf

# from scipy import stats
# import open_clip, torchvision

from lib import flexdataset
from utils import print_utils, image_utils

###############################################################################
# Arguments
###############################################################################

# Load arguments
parser = argparse.ArgumentParser()
parser.add_argument("--fn_pre", type=str, default=None, required=True)
parser.add_argument("--fn_post", type=str, default=None, required=True)
parser.add_argument("--num_attrib", type=int, default=100, required=False)
# parser.add_argument(
#     "--path_clip_weights", type=str, default="pointer_to/cache/", required=False
# )
parser.add_argument("--device", type=str, default="cuda", required=False)
args, args_extra = parser.parse_known_args()
print_utils.print_config(args, bar="==")
k = args.num_attrib

# Load model config
log_path, _ = os.path.split(args.fn_pre)
conf = OmegaConf.load(os.path.join(log_path, "configuration.yaml"))

###############################################################################
# PyTorch/Fabric
###############################################################################

# Init pytorch
torch.backends.cudnn.benchmark = True  # seems it is same speed as False?
torch.backends.cudnn.deterministic = False
torch.set_float32_matmul_precision("medium")
torch.autograd.set_detect_anomaly(False)

# Init fabric
fabric = lightning.Fabric(
    accelerator=args.device,
    devices=1,
    num_nodes=1,
    strategy=lightning.fabric.strategies.DDPStrategy(broadcast_buffers=False),
    precision="32",
)
fabric.launch()

###############################################################################
# Data
###############################################################################

fabric.print("Load dataset specs...")
dataset = flexdataset.Dataset(
    conf.data,
    "orig-test",
    seed=conf.seed,
    augment=False,
    return_extra=False,
)

fabric.print("Load generated data...")
idx_pre, x_pre, y_pre, xgen_pre, extra_pre = torch.load(
    args.fn_pre, weights_only=True, map_location=fabric.device
)
fabric.print(f"  {xgen_pre.size()}")
idx_post, x_post, y_post, xgen_post, extra_post = torch.load(
    args.fn_post, weights_only=True, map_location=fabric.device
)
fabric.print(f"  {xgen_post.size()}")
for i in range(len(idx_pre)):
    assert idx_pre[i] == idx_post[i], "ERROR: sample indices do not match"
    assert (
        y_pre[i] - y_post[i]
    ).abs().sum() < 1e-4, "ERROR: sample conditions do not match"

fabric.print("Set images to [-1,1]...")
xgen_pre = 2 * dataset.denormalize(xgen_pre) - 1
xgen_post = 2 * dataset.denormalize(xgen_post) - 1

# Just for informative purposes
fn = os.path.splitext(args.fn_pre)[0] + "_cross_seed_sim.pt"
cross_seed_sim, sim_max, sim_mean, sim_std = torch.load(
    fn, weights_only=True, map_location=fabric.device
)
fabric.print(
    f"Cross-seed similarities: max={sim_max:.2f}, mean={sim_mean:.2f}, std={sim_std:.2f}"
)

###############################################################################
# Load CLIP model
###############################################################################

# fabric.print("Load CLIP model...")
# clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
#     "ViT-L-14", pretrained="laion2b_s32b_b82k", cache_dir=args.path_clip_weights
# )
# clip_model.eval()  # model in train mode by default, impacts some models with BatchNorm or stochastic depth active
# tokenizer = open_clip.get_tokenizer(
#     "ViT-L-14", cache_dir=args.path_clip_weights
# )  # ViT-L-14 - 768 dim embeddings
# clip_model = clip_model.to(device=fabric.device)

# to_pil = torchvision.transforms.ToPILImage()


# def get_clip_feats_image(x):
#     # Do denormalization manually because we do not want to load a dataset just for that
#     x = (255.5 * x).to(torch.uint8).cpu()
#     # Peprocess list of PIL images
#     images = [to_pil(img) for img in x]
#     x = torch.stack([clip_preprocess(img) for img in images])
#     x = x.float().to(fabric.device)
#     # Encode and return
#     feats = clip_model.encode_image(x)
#     return torch.nn.functional.normalize(feats, dim=-1)

###############################################################################
# Aux functions
###############################################################################


def compute_and_print_quantiles(
    target, control, q=[0.05, 0.25, 0.5, 0.75, 0.95], fmt="5.3f"
):
    quants = torch.FloatTensor(q).to(target.device)
    qtarget = torch.quantile(target, quants)
    qcontrol = torch.quantile(control, quants)
    fmtq = " {:" + fmt.split(".")[0] + ".2f} "
    fmtv = " {:" + fmt + "} "
    fabric.print(f"   Quantile      = ", end="")
    for val in quants.tolist():
        fabric.print(fmtq.format(val), end="")
    fabric.print()
    fabric.print(f"   Target seeds  = ", end="")
    for val in qtarget.tolist():
        fabric.print(fmtv.format(val), end="")
    fabric.print()
    fabric.print(f"   Control seeds = ", end="")
    for val in qcontrol.tolist():
        fabric.print(fmtv.format(val), end="")
    fabric.print()
    return qtarget, qcontrol, q


###############################################################################
# Compute measures
###############################################################################

fabric.print()
fabric.print("Results")
fabric.print("  " + args.fn_pre)
fabric.print("  " + args.fn_post)
fabric.print("=" * 100)

# Similarities
xy1 = rearrange(xgen_pre, "b c h w -> b (c h w)")
xy2 = rearrange(xgen_post, "b c h w -> b (c h w)")
xy1 = torch.nn.functional.normalize(xy1, dim=-1)
xy2 = torch.nn.functional.normalize(xy2, dim=-1)
x1, y1 = xy1[:k], xy1[k:]
x2, y2 = xy2[:k], xy2[k:]
sim1 = (x1 * x2).sum(-1)
sim2 = (y1 * y2).sum(-1)
# mu1 = sim1.mean()
# mu2 = sim2.mean()
# ci1 = 1.96 * sim1.std() / (len(sim1) ** 0.5)
# ci2 = 1.96 * sim2.std() / (len(sim2) ** 0.5)
# fabric.print("Average similarity:")
# fabric.print(f"  Target seeds  = {mu1:.3f}+-{ci1:.3f}")
# fabric.print(f"  Control seeds = {mu2:.3f}+-{ci2:.3f}")

# # Similarity lift
# lift = mu1 - mu2
# lift_ci = 1.96 * (sim1.var() / len(sim1) + sim2.var() / len(sim2)) ** 0.5
# fabric.print(f"  [Similarity lift = {lift:+.3f}+-{lift_ci:.3f}]")

# Similarity quantiles
fabric.print("Cosine similarity:")
compute_and_print_quantiles(sim1, sim2, fmt="5.3f")

# MMD
#    see https://jmlr.csail.mit.edu/papers/volume13/gretton12a/gretton12a.pdf
#    using Laplacian kernel
# kernbw = 0.02
# kern1 = (-(sim1.view(-1, 1) - sim1.view(1, -1)).abs() / kernbw).exp()
# kern1.fill_diagonal_(0)
# kern2 = (-(sim2.view(-1, 1) - sim2.view(1, -1)).abs() / kernbw).exp()
# kern2.fill_diagonal_(0)
# kern12 = (-(sim1.view(-1, 1) - sim2.view(1, -1)).abs() / kernbw).exp()
# mmd = (
#     (
#         kern1.sum() / (len(sim1) * (len(sim1) - 1))
#         + kern2.sum() / (len(sim2) * (len(sim2) - 1))
#         - 2 * kern12.mean()
#     )
#     .clamp(min=0)
#     .sqrt()
# )
# fabric.print(f"MMD = {mmd:.3f}")

# Hit rate
# xy = rearrange(x_pre, "b c h w -> b (c h w)")
# xy = torch.nn.functional.normalize(xy, dim=-1)
# simref = torch.matmul(xy, xy.T)
# simref = simref[torch.triu(torch.ones_like(simref) == 1, 1)]
# # fabric.print(f"[Training data mean={simref.mean():.2f}, std={simref.std():.2f}]")
# refthres = simref.mean() + 3 * simref.std()

# xy1 = rearrange(xgen_pre, "b c h w -> b (c h w)")
# xy2 = rearrange(xgen_post, "b c h w -> b (c h w)")
# xy1 = torch.nn.functional.normalize(xy1, dim=-1)
# xy2 = torch.nn.functional.normalize(xy2, dim=-1)
# x1, y1 = xy1[:k], xy1[k:]
# x2, y2 = xy2[:k], xy2[k:]
# sim1 = (x1 * x2).sum(-1)
# sim2 = (y1 * y2).sum(-1)

# mu1 = (sim1 < refthres).float().mean()
# mu2 = (sim2 < refthres).float().mean()
# ci1 = 1.96 * (mu1 * (1 - mu1) / len(sim1)) ** 0.5
# ci2 = 1.96 * (mu2 * (1 - mu2) / len(sim2)) ** 0.5
# mu1, ci1, mu2, ci2 = 100 * mu1, 100 * ci1, 100 * mu2, 100 * ci2
# fabric.print(f"Change rate (%) @ 3*sigma_traindata ({refthres:.2f}):")
# fabric.print(f"  Target seeds  = {mu1:4.1f}+-{ci1:4.1f}")
# fabric.print(f"  Control seeds = {mu2:4.1f}+-{ci2:4.1f}")

# hr = {}
# for thres in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
#     hit1 = sim1 < thres
#     hit2 = sim2 < thres
#     mu1 = hit1.float().mean()
#     mu2 = hit2.float().mean()
#     ci1 = 1.96 * (mu1 * (1 - mu1) / len(sim1)) ** 0.5
#     ci2 = 1.96 * (mu2 * (1 - mu2) / len(sim2)) ** 0.5
#     hr[str(thres)] = [100 * mu1, 100 * ci1, 100 * mu2, 100 * ci2]
# fabric.print("Change rate (%) for threshold: ")
# fabric.print("                   ", end="")
# for thres in hr.keys():
#     fabric.print(f"   {float(thres):4.2f}   ", end="")
# fabric.print()
# fabric.print("  Target seeds  =  ", end="")
# for thres in hr.keys():
#     mu1, ci1, mu2, ci2 = hr[thres]
#     fabric.print(f"{mu1:4.1f}+-{ci1:3.1f} ", end="")
# fabric.print()
# fabric.print("  Control seeds =  ", end="")
# for thres in hr.keys():
#     mu1, ci1, mu2, ci2 = hr[thres]
#     fabric.print(f"{mu2:4.1f}+-{ci2:3.1f} ", end="")
# fabric.print()

# MSE
xy1 = rearrange(xgen_pre, "b c h w -> b (c h w)")
xy2 = rearrange(xgen_post, "b c h w -> b (c h w)")
x1, y1 = xy1[:k], xy1[k:]
x2, y2 = xy2[:k], xy2[k:]
dist1 = (x1 - x2).pow(2).sum(-1).sqrt()
dist2 = (y1 - y2).pow(2).sum(-1).sqrt()

fabric.print("Euclidean distance:")
compute_and_print_quantiles(dist1, dist2, fmt="5.2f")

fabric.print("=" * 100)

###############################################################################
# Finish
###############################################################################

# Save
fabric.print("Save stuff...")
if fabric.is_global_zero:
    fn = os.path.join(os.path.split(args.fn_post)[0], "eval_data.pt")
    data = {
        "sim_targets": sim1.cpu(),
        "sim_control": sim2.cpu(),
        "dist_targets": dist1.cpu(),
        "dist_control": dist2.cpu(),
    }
    torch.save(data, fn)
    for pp, xx in zip(["pre", "post"], [xgen_pre, xgen_post]):
        for tt in ["targets", "control"]:
            if tt == "targets":
                x = xx[:k]
            else:
                x = xx[k:]
            x = (x[: min(100, len(x))] + 1) / 2
            fn = os.path.join(os.path.split(args.fn_post)[0], f"eval_img-{tt}-{pp}.png")
            image_utils.save_image_grid(x, fn)

# Done
fabric.print("Done!")
