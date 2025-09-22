import sys, argparse, os
from omegaconf import OmegaConf
import torch
import matplotlib.pyplot as plt
from einops import rearrange

from lib import flexdataset

###############################################################################

# Definitions
CM2I = 0.3937
METHOD_NAME = {
    "random": "Random",
    "dtrak": "DTRAK",
    "unlearning": "Unlearn",
}
METHOD_COLOR = {
    "random": "tab:blue",
}
METRIC_NAME = {
    "cossim": "Cosine similarity",
    "eucdist": "Euclidean distance",
}
BOX_SEP = 0.2

###############################################################################

# Load arguments
parser = argparse.ArgumentParser()
parser.add_argument("--logpath", type=str, default="pointer_to/logs/", required=False)
parser.add_argument("--jobs", type=str, default=None, required=True)
parser.add_argument("--methods", type=str, default=None, required=True)
parser.add_argument("--num_attrib", type=int, default=20, required=False)
parser.add_argument("--fn_out", type=str, default="erase.png", required=False)
args = parser.parse_args()
args.jobs = args.jobs.split(",")
args.methods = args.methods.split(",")

# Load model config
conf = OmegaConf.load(
    os.path.join(args.logpath, args.jobs[0] + "_pre", "configuration.yaml")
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
                fn = os.path.join(args.logpath, job + f"_pre", "samples.pt")
            else:
                fn = os.path.join(args.logpath, job + f"_post-{method}", "samples.pt")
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

# Concatenate jobs and keep only useful data
print("Select data, concatenate, and normalize [-1,1]...")
idx = {}
xgen = {}
for method in args.methods:
    idx[method] = {}
    xgen[method] = {}
    for grp in ["control", "targets"]:
        idx[method][grp] = {}
        xgen[method][grp] = {}
        for pp in ["pre", "post"]:
            idx[method][grp][pp] = None
            xgen[method][grp][pp] = None
            for job in args.jobs:
                if grp == "control":
                    aux_idx = data[job][method][pp]["idx"][args.num_attrib :]
                    aux_xgen = data[job][method][pp]["xgen"][args.num_attrib :]
                else:
                    aux_idx = data[job][method][pp]["idx"][: args.num_attrib]
                    aux_xgen = data[job][method][pp]["xgen"][: args.num_attrib]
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
            xgen[method][grp][pp] = 2 * dataset.denormalize(xgen[method][grp][pp]) - 1

# Check idx
print("Check idx match...")
for method in args.methods:
    for grp in ["control", "targets"]:
        assert (
            idx[method][grp]["pre"] - idx[method][grp]["post"]
        ).abs().sum() < 0.5, f"\n{method} {grp} idxs do not match"

###############################################################################

# Metrics
print("Compute metrics...")
metrics = {}
metnames = []
for what in ["cossim", "eucdist"]:
    metnames.append(what)
    metrics[what] = {}
    for method in args.methods:
        metrics[what][method] = {}
        for grp in ["control", "targets"]:
            xpre = xgen[method][grp]["pre"]
            xpost = xgen[method][grp]["post"]
            if what == "cossim":
                xpre = rearrange(xpre, "b c h w -> b (c h w)")
                xpost = rearrange(xpost, "b c h w -> b (c h w)")
                xpre = torch.nn.functional.normalize(xpre, dim=-1)
                xpost = torch.nn.functional.normalize(xpost, dim=-1)
                aux = (xpre * xpost).sum(-1)
            elif what == "eucdist":
                aux = (xpre - xpost).pow(2).sum((1, 2, 3)).sqrt()
            else:
                raise NotImplementedError
            metrics[what][method][grp] = aux

###############################################################################

# Print & plot
print("Print and plot...")
fig, axes = plt.subplots(1, len(metnames), figsize=(15 * CM2I, 6 * CM2I), dpi=200)
print("=" * 80)
for i, met in enumerate(metnames):
    namemetric = METRIC_NAME[met] if met in METRIC_NAME else met
    ax = axes[i]
    x = []
    pos = []
    labels = []
    colors = []
    methods = []
    print(f"   {namemetric}:")
    for j, method in enumerate(args.methods):
        namemethod = METHOD_NAME[method] if method in METHOD_NAME else method
        methods.append(namemethod)
        print(f"      {namemethod}\r\t\t\t= ", end="")
        for grp in ["targets", "control"]:
            vals = metrics[met][method][grp]
            q1, q2, q3 = torch.quantile(
                vals, torch.FloatTensor([0.25, 0.5, 0.75])
            ).tolist()
            # Select
            if grp == "targets":
                lb = "T"
                sign = -1
                cl = METHOD_COLOR[method] if method in METHOD_COLOR else "tab:blue"
                print(f"{q2:.3f} ({q1:.3f},{q3:.3f}) / ", end="")
            else:
                lb = "C"
                sign = 1
                cl = "whitesmoke"
                print(f"{q2:.3f} ({q1:.3f},{q3:.3f})")
            # Append
            x.append(vals.tolist())
            pos.append(j + 1 + BOX_SEP * sign)
            labels.append(lb)
            colors.append(cl)
    bplot = ax.boxplot(
        x,
        positions=pos,
        whis=(5, 95),
        tick_labels=labels,
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": "o", "markersize": 1},
    )
    for median in bplot["medians"]:
        median.set_color("black")
    for patch, color in zip(bplot["boxes"], colors):
        patch.set_facecolor(color)
    ax.set_xticks(torch.arange(1, len(methods) + 1).tolist(), methods)
    ax.tick_params(axis="x", labelsize=6)
    ax.tick_params(axis="y", labelsize=5)
    ax.set_ylabel(namemetric, fontsize=8)
print("=" * 80)
plt.tight_layout()
plt.savefig(args.fn_out)
