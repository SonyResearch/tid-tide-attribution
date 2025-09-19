import sys, argparse, os
import torch
import matplotlib.pyplot as plt

CM2I = 0.3937
METHOD_NAME = {
    "random": "Random",
    "dtrak": "DTRAK",
}
METHOD_COLOR = {
    "random": "tab:blue",
}
BOX_SEP = 0.11

# Load arguments
parser = argparse.ArgumentParser()
parser.add_argument("--logpath", type=str, default="pointer_to/logs/", required=False)
parser.add_argument("--job", type=str, default=None, required=True)
parser.add_argument("--methods", type=str, default=None, required=True)
parser.add_argument("--fn_out", type=str, default="erase.png", required=False)
args = parser.parse_args()
args.methods = args.methods.split(",")

# Load eval files
print("Load data...")
data = {}
methodstr = []
for method in args.methods:
    fn = os.path.join(args.logpath, args.job + f"__post-{method}", "eval_data.pt")
    data[method] = torch.load(fn, weights_only=True, map_location="cpu")
    if method in METHOD_NAME:
        methodstr.append(METHOD_NAME[method])
    else:
        methodstr.append(method)

# Plot
print("Plotting...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14 * CM2I, 6 * CM2I), dpi=200)
for what in ["sim", "dist"]:
    if what == "sim":
        ax = ax1
        ylabel = "Cosine similairity"
    else:
        ax = ax2
        ylabel = "Euclidean distance"
    x = []
    pos = []
    labels = []
    colors = []
    for i, method in enumerate(data.keys()):
        for l in ["T", "C"]:
            if l == "T":
                val = data[method][what + "_targets"]
                sign = -1
                if method in METHOD_COLOR:
                    cl = METHOD_COLOR[method]
                else:
                    cl = "tab:blue"
            else:
                val = data[method][what + "_control"]
                sign = 1
                cl = "whitesmoke"
            x.append(val.tolist())
            pos.append(i + 1 + BOX_SEP * sign)
            labels.append(l)
            colors.append(cl)
    bplot = ax.boxplot(
        x,
        positions=pos,
        tick_labels=labels,
        patch_artist=True,
        flierprops={"marker": "o", "markersize": 1},
    )
    for median in bplot["medians"]:
        median.set_color("black")
    for patch, color in zip(bplot["boxes"], colors):
        patch.set_facecolor(color)
    ax.set_xticks(torch.arange(1, len(methodstr) + 1).tolist(), methodstr)
    ax.tick_params(axis="x", labelsize=6)
    ax.tick_params(axis="y", labelsize=5)
    ax.set_ylabel(ylabel, fontsize=8)
plt.tight_layout()
plt.savefig(args.fn_out)
