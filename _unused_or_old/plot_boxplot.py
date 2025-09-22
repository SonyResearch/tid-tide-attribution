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
parser.add_argument("--jobs", type=str, default=None, required=True)
parser.add_argument("--methods", type=str, default=None, required=True)
parser.add_argument("--fn_out", type=str, default="erase.png", required=False)
args = parser.parse_args()
args.jobs = args.jobs.split(",")
args.methods = args.methods.split(",")

# Load eval files
print("Load data...")
data = {}
methodstr = []
for i, job in enumerate(args.jobs):
    for method in args.methods:
        fn = os.path.join(args.logpath, job + f"_post-{method}", "eval_data.pt")
        tmp = torch.load(fn, weights_only=True, map_location="cpu")
        if i == 0:
            data[method] = tmp
            if method in METHOD_NAME:
                methodstr.append(METHOD_NAME[method])
            else:
                methodstr.append(method)
        else:
            for key in data[method].keys():
                data[method][key] = torch.cat([data[method][key], tmp[key]], dim=0)
print("[Lengths ", end="")
for k1 in data.keys():
    for k2 in data[k1].keys():
        print(f"| {k1} {k2} {len(data[k1][k2])} ", end="")
print("]")

# Plot
print("Plotting...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14 * CM2I, 6 * CM2I), dpi=200)
for what in ["sim", "dist"]:
    # Preproc stuff
    if what == "sim":
        ax = ax1
        ylabel = "Cosine similairity"
    else:
        ax = ax2
        ylabel = "Euclidean distance"
    print(f"  {ylabel}")
    x = []
    pos = []
    labels = []
    colors = []
    for i, method in enumerate(args.methods):
        for l in ["T", "C"]:
            # Select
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
            # Append
            x.append(val.tolist())
            pos.append(i + 1 + BOX_SEP * sign)
            labels.append(l)
            colors.append(cl)
            # Compute & print
            q1, q2, q3 = torch.quantile(
                val, torch.FloatTensor([0.25, 0.5, 0.75])
            ).tolist()
            print(f"    {methodstr[i]}-{l} = {q2:.3f} [{q1:.3f},{q3:.3f}]")
    # Do the actual plot
    bplot = ax.boxplot(
        x,
        positions=pos,
        whis=[0.05, 0.95],
        tick_labels=labels,
        patch_artist=True,
        showfliers=True,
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
