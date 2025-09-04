import sys, os, argparse
import torch, lightning
from einops import rearrange
from scipy import stats

# import open_clip, torchvision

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

fn = os.path.splitext(args.fn_pre)[0] + "_cross_seed_sim.pt"
cross_seed_sim, sim_max, sim_mean, sim_std = torch.load(
    fn, weights_only=True, map_location=fabric.device
)
fabric.print(f"Cross seed sim max: {sim_max}, mean: {sim_mean}, std: {sim_std}")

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
#     x = (x * 0.5 + 0.5).clamp(0, 1)
#     x = (255.5 * x).to(torch.uint8).cpu()
#     # Peprocess list of PIL images
#     images = [to_pil(img) for img in x]
#     x = torch.stack([clip_preprocess(img) for img in images])
#     x = x.float().to(fabric.device)
#     # Encode and return
#     feats = clip_model.encode_image(x)
#     return torch.nn.functional.normalize(feats, dim=-1)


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
simref = torch.matmul(xy1, xy1.T)
simref = simref[torch.triu(torch.ones_like(simref) == 1, 1)]
mu1 = sim1.mean()
mu2 = sim2.mean()
ci1 = 1.96 * sim1.std() / (len(sim1) ** 0.5)
ci2 = 1.96 * sim2.std() / (len(sim2) ** 0.5)
fabric.print(f"Similarity = {mu1:.3f} +- {ci1:.3f} / {mu2:.3f} +- {ci2:.3f}")
fabric.print(f"             (ref similarity = {simref.mean():.3f})")

# Similarity delta
# rsim1 = sim1 / (1 - simref.mean())
# rsim2 = sim2 / (1 - simref.mean())
# delta = rsim2.mean() - rsim1.mean()
# ci = 1.96 * (rsim1.var() / len(rsim1) + rsim2.var() / len(rsim2) + 1e-10).sqrt()
# fabric.print(f"Delta ratio (0..1; higher better) = {delta:.3f} +- {ci:.3f}")

# # p-value - 1 vs 2
# res = stats.mannwhitneyu(sim1.cpu().numpy(), sim2.cpu().numpy(), alternative="less")
# fabric.print(
#     f"p-value A vs B (A is stochastichally less than B; lower is better) = {res.pvalue:.6f}"
# )

# p-value - 1 vs seed
# res1 = stats.mannwhitneyu(
#     sim1.cpu().numpy(), simref.cpu().numpy(), alternative="greater"
# )
# res2 = stats.mannwhitneyu(sim2.cpu().numpy(), simref.cpu().numpy(), alternative="less")
# # fabric.print(
# #     f"p-value A/B vs R (A/B are stochastically similar to R; higher is better) = {res1.pvalue:.6f} / {res2.pvalue:.6f}"
# # )
# geomean = (res1.pvalue * res2.pvalue) ** 0.5
# fabric.print(f"p-balance (0..1; higher better) = {geomean:.2e}")

# MSE
# xy1 = rearrange(xgen_pre, "b c h w -> b (c h w)")
# xy2 = rearrange(xgen_post, "b c h w -> b (c h w)")
# x1, y1 = xy1[:k], xy1[k:]
# x2, y2 = xy2[:k], xy2[k:]
# mse1 = (x1 - x2).pow(2).mean(-1)
# mse2 = (y1 - y2).pow(2).mean(-1)
# mu1 = mse1.mean()
# mu2 = mse2.mean()
# ci1 = 1.96 * mse1.std() / (len(mse1) ** 0.5)
# ci2 = 1.96 * mse2.std() / (len(mse2) ** 0.5)
# fabric.print(f"MSE = {mu1:.2e} +- {ci1:.2e} / {mu2:.2e} +- {ci2:.2e}")

# Hit ratio 
# xy1 = rearrange(xgen_pre, "b c h w -> b (c h w)")
# xy2 = rearrange(xgen_post, "b c h w -> b (c h w)")
# xy1 = torch.nn.functional.normalize(xy1, dim=-1)
# xy2 = torch.nn.functional.normalize(xy2, dim=-1)
# x1, y1 = xy1[:k], xy1[k:]
# x2, y2 = xy2[:k], xy2[k:]
# sim1 = (x1 * x2).sum(-1)
# sim2 = (y1 * y2).sum(-1)
threshold = 0.7
hit1 = sim1 < threshold
hit2 = sim2 < threshold
r1 = hit1.float().sum()/len(sim1)
r2 = hit2.float().sum()/len(sim2)
fabric.print(f"Hit ratio of pixel cosine similarity < {threshold} = {r1:.3f} ({hit1.float().sum()}) / {r2:.3f} ({hit2.float().sum()})")

fn = os.path.splitext(args.fn_post)[0] + "_same_seed_sim.pt"
torch.save([sim1, sim2], fn)

fn = os.path.splitext(args.fn_post)[0] + f"_T-{threshold}.png"
pre_post_attrib = torch.cat([xgen_pre[:k][hit1], xgen_post[:k][hit1]], dim=0)
# fabric.print(pre_post_attrib.shape)  # [16, 3, 64, 64]
pre_post_attrib = (pre_post_attrib * 0.5 + 0.5).clamp(min=0, max=1)
image_utils.save_image_grid(pre_post_attrib, fn, ncols=int(pre_post_attrib.shape[0]/2))

# Done
fabric.print("=" * 100)
fabric.print()
fabric.print("Done!")
