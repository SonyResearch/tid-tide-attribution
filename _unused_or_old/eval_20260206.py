import sys, argparse, os
from omegaconf import OmegaConf
import torch, lightning
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from lib import flexdataset, image_metrics
from utils import image_utils

###############################################################################

# Definitions
CM2I = 0.3937
METHOD_NAME = {
    "ref": "Ref",
    "random": "Rand",
    "dtrak": "DTRAK",
    "das": "DAS",
    "unlearning": "Unlearn",
}
METHOD_COLOR = {
    "random": "tab:blue",
}
METRIC_NAME = {
    "mae": "MAE",
    "medae": "MedAE",
    "ssim": "SSIM",
    "cos": "Cosine similarity",
    "euc": "Euclidean distance",
    "lpips": "LPIPS loss",
    "dino": "DINOv2 similarity",
    "clip": "CLIP similarity",
    "correl": "Correlation",
    "comp": "Composite similarity",
}
NUM_MAX_VIZ_IMG = 40
BOXPLOT_WIDTH_FACTOR = 2
NUM_REF_ROLLS = 2

###############################################################################

# Load arguments
parser = argparse.ArgumentParser()
parser.add_argument("--logpath", type=str, default="pointer_to/logs/", required=False)
parser.add_argument("--jobs", type=str, default=None, required=True)
parser.add_argument("--methods", type=str, default=None, required=True)
parser.add_argument("--metrics", type=str, default="ssim,comp", required=False)
parser.add_argument("--fn_out", type=str, default="erase.png", required=False)
parser.add_argument("--device", type=str, default="cuda", required=False)
parser.add_argument("--calc_ref", action="store_true")
args = parser.parse_args()
args.jobs = args.jobs.split(",")
args.methods = args.methods.split(",")
args.metrics = args.metrics.split(",")
fn_base, fn_ext = os.path.splitext(args.fn_out)


# Load model config
conf = OmegaConf.load(
    os.path.join(args.logpath, args.jobs[0] + "--pre", "configuration.yaml")
)

# Load data
print("Load data...")
dataset = flexdataset.Dataset(
    conf.data,
    "orig-test",
    seed=conf.seed,
    augment=False,
    return_extra=False,
)
data = {}
for job in args.jobs:
    data[job] = {}
    for method in args.methods:
        data[job][method] = {}
        for pp in ["pre", "post"]:
            if pp == "pre":
                fn = os.path.join(args.logpath, job + f"--pre", "samples.pt")
            else:
                fn = os.path.join(args.logpath, job + f"--post_{method}", "samples.pt")
            idx, x, y, xgen, extra = torch.load(
                fn, weights_only=True, map_location="cpu"
            )
            data[job][method][pp] = {
                "idx": idx,
                "x": x,
                "y": y,
                "xgen": xgen,
                "extra": extra,
            }
            print(f"  {job}  {method}  {pp}  ::  {len(x)}")

###############################################################################


def get_num_attrib(jobname):
    num_attrib = None
    for s in jobname.split("_"):
        if s.startswith("na"):
            try:
                num_attrib = int(s[2:])
            except:
                pass
        if num_attrib is not None:
            break
    if num_attrib is None:
        sys.exit('ERROR: Couldn\'t find/parse "na" in jobname')
    return num_attrib


# Concatenate jobs and keep only useful data
print("Select data, concatenate, and denormalize...")
idx = {}
xgen = {}
for method in args.methods:
    idx[method] = {}
    xgen[method] = {}
    for grp in ["targets", "control"]:
        idx[method][grp] = {}
        xgen[method][grp] = {}
        for pp in ["pre", "post"]:
            # Concat jobs
            idx[method][grp][pp] = None
            xgen[method][grp][pp] = None
            for job in args.jobs:
                num_attrib = get_num_attrib(job)
                if grp == "control":
                    aux_idx = data[job][method][pp]["idx"][num_attrib:]
                    aux_xgen = data[job][method][pp]["xgen"][num_attrib:]
                else:
                    aux_idx = data[job][method][pp]["idx"][:num_attrib]
                    aux_xgen = data[job][method][pp]["xgen"][:num_attrib]
                if idx[method][grp][pp] == None:
                    idx[method][grp][pp] = aux_idx
                    xgen[method][grp][pp] = aux_xgen
                else:
                    idx[method][grp][pp] = torch.cat(
                        [idx[method][grp][pp], aux_idx], dim=0
                    )
                    xgen[method][grp][pp] = torch.cat(
                        [xgen[method][grp][pp], aux_xgen], dim=0
                    )
            # Denormalize
            xgen[method][grp][pp] = dataset.denormalize(xgen[method][grp][pp])

# Check idx
print("Check idx match...")
for method in args.methods:
    for grp in ["targets", "control"]:
        assert (
            idx[method][grp]["pre"] - idx[method][grp]["post"]
        ).abs().sum() < 0.5, f"\n{method} {grp} idxs do not match"

###############################################################################

# Ref seed distances
if args.calc_ref:
    xgen["ref"] = {}
    for grp in ["targets", "control"]:
        aux = xgen["random"][grp]["pre"]
        tmp1 = []
        tmp2 = []
        for k in range(min(NUM_REF_ROLLS, len(aux) - 1)):
            tmp1.append(aux)
            tmp2.append(aux.roll(1 + k, dims=0))
        xgen["ref"][grp] = {}
        xgen["ref"][grp]["pre"] = torch.cat(tmp1, dim=0)
        xgen["ref"][grp]["post"] = torch.cat(tmp2, dim=0)
    args.methods = ["ref"] + args.methods

# Metrics
print("Init metrics...")
torch.set_float32_matmul_precision("medium")
fabric = lightning.Fabric(
    accelerator=args.device,
    devices=1,
    num_nodes=1,
    strategy=lightning.fabric.strategies.DDPStrategy(broadcast_buffers=False),
    precision="32",
)
fabric.launch()
fabric.barrier()
img_metrics = image_metrics.ImageMetrics(which=args.metrics, device=fabric.device)

print("Compute metrics...")
with torch.inference_mode():
    metrics = {}
    metnames = []
    for what in args.metrics:
        metnames.append(what)
        metrics[what] = {}
        for method in args.methods:
            metrics[what][method] = {}
            for grp in ["targets", "control"]:
                xpre = xgen[method][grp]["pre"]
                xpost = xgen[method][grp]["post"]
                metrics[what][method][grp] = img_metrics.calc(what, xpre, xpost).cpu()

###############################################################################

# Viz xgen
print("Viz images...")
nmax = min(NUM_MAX_VIZ_IMG, len(xgen[args.methods[0]]["targets"]["post"]))
for grp in ["targets", "control"]:
    x = []
    for method in args.methods:
        if method == "ref":
            continue
        namemethod = METHOD_NAME[method] if method in METHOD_NAME else method
        for pp in ["pre", "post"]:
            if pp == "pre" and method != "random":
                continue
            xg = xgen[method][grp][pp]
            xg = xg[:nmax]
            txt = " " if pp == "pre" and method == "random" else namemethod
            xpp = image_utils.text_as_image(txt, xg.size()[1:]).unsqueeze(0)
            x.append(xpp)
            x.append(xg)
    x = torch.cat(x, dim=0)
    fn = fn_base + "_images-" + grp + ".png"
    image_utils.save_image_grid(x, fn, ncols=nmax + 1)

###############################################################################

print("Print and plot...")

###############################################################################

# Load attrib ids
attrib_idx = {}
for method in args.methods:
    attrib_idx[method] = None
    for job in args.jobs:
        if method == "ref":
            fn = os.path.join(args.logpath, job + f"--post_random", "attrib-ids.pt")
        else:
            fn = os.path.join(args.logpath, job + f"--post_{method}", "attrib-ids.pt")
        aux = torch.load(fn, weights_only=True, map_location="cpu")
        if attrib_idx[method] is None:
            attrib_idx[method] = aux
        else:
            attrib_idx[method] = torch.cat([attrib_idx[method], aux], dim=0)

print("=" * 80)
print("   Common IDs:")
for i in range(len(args.methods)):
    method = args.methods[i]
    if method == "ref":
        continue
    namemethod = METHOD_NAME[method] if method in METHOD_NAME else method
    a = attrib_idx[method]
    overlap = []
    for j in range(0, len(a)):
        aj = set(a[j].tolist())
        for k in range(j + 1, len(a)):
            ak = set(a[k].tolist())
            overlap.append(len(aj & ak) / min(len(aj), len(ak)))
    overlap = torch.FloatTensor(overlap) * 100
    mu = overlap.mean()
    ci = 1.98 * overlap.std() / (len(overlap) ** 0.5)
    print(f"      {namemethod}\r\t\t\t= {mu:5.1f}% +- {ci:3.1f}")

overlap = torch.ones(len(args.methods), len(args.methods))
for i in range(0, len(args.methods)):
    method = args.methods[i]
    if method == "ref":
        continue
    a = attrib_idx[method]
    for j in range(i + 1, len(args.methods)):
        b = attrib_idx[args.methods[j]]
        ovr = torch.zeros(len(a))
        for k in range(len(a)):
            ak = set(a[k].tolist())
            bk = set(b[k].tolist())
            ovr[k] = len(ak & bk) / min(len(ak), len(bk))
        overlap[i, j] = ovr.mean()
        overlap[j, i] = overlap[i, j]

print("=" * 80)
print("   Attributed IDs overlap:")
for i in range(overlap.size(0)):
    method = args.methods[i]
    if method == "ref":
        continue
    namemethod = METHOD_NAME[method] if method in METHOD_NAME else method
    print(f"      {namemethod}\r\t\t\t=", end="")
    for j in range(overlap.size(1)):
        if args.methods[j] == "ref":
            continue
        if i == j:
            print(f"     -  ", end="")
        else:
            print(f"  {100*overlap[i,j]:5.1f}%", end="")
    print()

###############################################################################

# Print & plot
print("=" * 80)
fig, axes = plt.subplots(
    1, len(metnames), figsize=(7 * CM2I * BOXPLOT_WIDTH_FACTOR, 6 * CM2I), dpi=200
)
for i, met in enumerate(metnames):
    namemetric = METRIC_NAME[met] if met in METRIC_NAME else met
    if len(metnames) > 1:
        ax = axes[i]
    else:
        ax = axes
    x = []
    mus = []
    pos = []
    labels = []
    colors = []
    methods = []
    print(f"   {namemetric}:")
    for j, method in enumerate(args.methods):
        namemethod = METHOD_NAME[method] if method in METHOD_NAME else method
        methods.append(namemethod)
        print(f"      {namemethod}\r\t\t\t", end="")
        for grp in ["targets", "control"]:
            vals = metrics[met][method][grp]
            q1, q2, q3 = torch.quantile(
                vals, torch.FloatTensor([0.25, 0.5, 0.75])
            ).tolist()
            mu, sigma = vals.mean().item(), vals.std().item()
            # Select
            if grp == "targets":
                lb = "T"
                offset = 0
                cl = METHOD_COLOR[method] if method in METHOD_COLOR else "tab:blue"
                print(f"med = {q2:.3f} ({q1:.3f},{q3:.3f})", end=" | ")
                print(f"avg = {mu:.3f} ({sigma:.3f})", end="\t\t")
            else:
                lb = "C"
                offset = 1
                cl = "darkgrey"  # "whitesmoke"
                print(f"med = {q2:.3f} ({q1:.3f},{q3:.3f})", end=" | ")
                print(f"avg = {mu:.3f} ({sigma:.3f})")
            # Append
            x.append(vals.tolist())
            mus.append(mu)
            pos.append(3 * j + offset)
            labels.append(lb)
            colors.append(cl)
        if method == "ref" or method == "random":
            vals = torch.cat(
                [metrics[met][method]["targets"], metrics[met][method]["control"]],
                dim=0,
            )
            mn, lo, hi, mx = torch.quantile(
                vals, torch.FloatTensor([0, 0.05, 0.95, 1])
            ).tolist()
            # if method=="ref":
            #     rect = Rectangle(
            #         (-2, mn),
            #         4 * len(args.methods) + 2,
            #         mx - mn,
            #         fill=True,
            #         color="lightgreen",
            #         alpha=0.05,
            #         linewidth=0,
            #     )
            #     ax.add_patch(rect)
            rect = Rectangle(
                (-2, lo),
                4 * len(args.methods) + 2,
                hi - lo,
                fill=True,
                color="lightgreen" if method == "ref" else "lightcoral",
                alpha=0.1,
                linewidth=0,
            )
            ax.add_patch(rect)
            if method == "ref":
                ax.plot(
                    [-2, 4 * len(args.methods) + 2],
                    [mn, mn],
                    "--",
                    color="lightgreen",
                    alpha=0.1,
                    linewidth=1,
                )
                ax.plot(
                    [-2, 4 * len(args.methods) + 2],
                    [mx, mx],
                    "--",
                    color="lightgreen",
                    alpha=0.1,
                    linewidth=1,
                )
    bplot = ax.boxplot(
        x,
        positions=pos,
        whis=(5, 95),
        tick_labels=labels,
        patch_artist=True,
        showfliers=True,
        medianprops={"color": "black"},
        flierprops={"marker": "o", "markersize": 1},
    )
    for patch, color in zip(bplot["boxes"], colors):
        patch.set_facecolor(color)
    ax.plot(pos, mus, "kD", markersize=1)
    ax.set_xlim(-1.5, 3 * len(methods) - 0.5)
    ax.set_xticks(
        (0.5 + 3 * torch.arange(len(methods))).tolist(),
        methods,
        rotation=45,
        ha="right",
    )
    ax.tick_params(axis="x", labelsize=6)
    ax.tick_params(axis="y", labelsize=5)
    ax.set_ylabel(namemetric, fontsize=8)
plt.tight_layout()
plt.savefig(fn_base + "_boxplot" + fn_ext)
print("=" * 80)
