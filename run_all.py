import sys, os, argparse
import time

EXECUTE_CALLS = True
NEED_TRAK_ENV = ("dtrak", "das")

# Load arguments
parser = argparse.ArgumentParser()
parser.add_argument("--what", type=str, default=None, required=True)
parser.add_argument("--job", type=str, default=None, required=True)
parser.add_argument("--attrib", type=str, default=None, required=True)
parser.add_argument("--num_attrib", type=int, default=20, required=False)
parser.add_argument("--control_factor", type=float, default=1.0, required=False)
parser.add_argument("--expand_factor", type=float, default=3.0, required=False)
parser.add_argument("--topk_factor", type=float, default=1.0, required=False)
parser.add_argument("--data_seed", type=int, default=1, required=False)
parser.add_argument("--logpath", type=str, default="pointer_to/logs/", required=False)
parser.add_argument("--time", type=int, default=-1, required=False)  # in minutes
parser.add_argument("--use_last_ckpt", action="store_true")
args, args_extra = parser.parse_known_args()

# Check what to do
args.what = args.what.split(",")
for i, aux in enumerate(args.what):
    if aux not in ("tpre", "gpre", "a", "tpost", "gpost", "e"):
        print("ERROR: Unknown instruction " + aux)
        sys.exit()
    if aux == "tpre" and i > 0:
        input("Are you sure you want to train pre? ")
    elif aux == "gpre" and i > 1:
        input("Are you sure you want to generate pre? ")

# Set num_removal and num_gen depending on data set
if "cifar2" in args.job:
    args.num_removal = int(100 * args.topk_factor)
elif "cifar10" in args.job:
    args.num_removal = int(500 * args.topk_factor)
elif "celeba" in args.job:
    args.num_removal = int(1600 * args.topk_factor)
elif "coco" in args.job:
    args.num_removal = int(1200 * args.topk_factor)
else:
    raise NotImplementedError
args.num_gen = args.num_attrib + int(args.num_attrib * args.control_factor)

# Define filenames
jobname_pre = f"{args.job}_pre"
jobname_post = f"{args.job}_post-{args.attrib}"
logpath_pre = os.path.join(args.logpath, jobname_pre)
logpath_post = os.path.join(args.logpath, jobname_post)
fn_samples_pre = f"{logpath_pre}/samples.pt"
fn_samples_post = f"{logpath_post}/samples.pt"
fn_attributed = f"{logpath_pre}/attrib/{args.attrib}.pt"
confname = "_".join(args.job.split("_")[:3])

# Path check
remove_pre = False
remove_post = False
if "tpre" in args.what and os.path.exists(logpath_pre):
    remove_pre = True
if "tpost" in args.what and os.path.exists(logpath_post):
    remove_post = True
if remove_pre or remove_post:
    print("Hey!\nWill remove data in:")
    if remove_pre:
        print(f"  {logpath_pre}  -->  tpre!")
    if remove_post:
        print(f"  {logpath_post}")
    ans = input("Continue? [y/N] ")
    if ans.lower() != "y":
        print("[Abort]")
        sys.exit()
    print("Remove old stuff...")
    if remove_pre:
        os.system(f"rm -rf {logpath_pre}")
    if remove_post:
        os.system(f"rm -rf {logpath_post}")

###############################################################################
# Helper functions
###############################################################################


def execute(call, in_trak_env=False):
    for ae in args_extra:
        call += " " + ae
    print("\n" + call + "\n")
    if EXECUTE_CALLS:
        try:
            if in_trak_env:
                os.system("/bin/bash scripts/run_in_trak_env.sh " + call)
            else:
                os.system(call)
        except KeyboardInterrupt:
            print()
            # sys.exit()


def get_arg_checkpoint(preorpost):
    if preorpost == "pre":
        logpath = logpath_pre
    elif preorpost == "post":
        logpath = logpath_post
    else:
        raise NotImplementedError
    if args.use_last_ckpt:
        return f" --checkpoint={logpath}/checkpoint_last.ckpt"
    else:
        return f" --checkpoint={logpath}/checkpoint_best.ckpt"


###############################################################################


# Execute args
for instruct in args.what:

    # Train 1st model
    if instruct == "tpre":
        call = f"python slurm/run.py --pyfile=train.py --jobname={jobname_pre}"
        if args.time > 0:
            call += f" --time={args.time}"
        call += f" --conf=configs/{confname}.yaml"
        execute(call)

    # 1st generation
    if instruct == "gpre":
        call = f"python slurm/run.py --pyfile=generate.py --jobname=generate"
        if args.time > 0:
            call += f" --time={args.time}"
        call += get_arg_checkpoint("pre")
        call += f" --fn_out={fn_samples_pre}"
        call += f" --num_gen={args.num_gen} --expand_factor={args.expand_factor}"
        call += f" --data_seed={args.data_seed}"
        os.system("rm -rf pointer_to/logs/generate")
        execute(call)

    # Attribution
    if instruct == "a":
        call = f"python slurm/run.py --pyfile=attrib.py --jobname=attribute"
        if args.time > 0:
            call += f" --time={args.time}"
        call += f" --method={args.attrib}"
        call += get_arg_checkpoint("pre")
        call += f" --fn_samples={fn_samples_pre}"
        call += f" --fn_out={fn_attributed}"
        call += f" --num_attrib={args.num_attrib} --top_k_attrib={args.num_removal}"
        os.makedirs(os.path.split(fn_attributed)[0], exist_ok=True)
        os.system("rm -rf pointer_to/logs/attribute")
        execute(call, in_trak_env=args.attrib in NEED_TRAK_ENV)

    # Train 2nd model
    if instruct == "tpost":
        call = f"python slurm/run.py --pyfile=train.py --jobname={jobname_post}"
        if args.time > 0:
            call += f" --time={args.time}"
        call += f" --conf=configs/{confname}.yaml"
        call += f" data.remove_selected_datapoints={fn_attributed}"
        execute(call)

    # 2nd generation
    if instruct == "gpost":
        call = f"python slurm/run.py --pyfile=generate.py --jobname=generate"
        if args.time > 0:
            call += f" --time={args.time}"
        call += get_arg_checkpoint("post")
        call += f" --pre_seeds={fn_samples_pre}"
        call += f" --fn_out={fn_samples_post}"
        call += f" --num_gen={args.num_gen}"
        call += f" --data_seed={args.data_seed}"
        os.system("rm -rf pointer_to/logs/generate")
        execute(call)

    # Evaluation
    if instruct == "e":
        call = f"python slurm/run.py --pyfile=eval.py --jobname=evaluate"
        if args.time > 0:
            call += f" --time={args.time}"
        call += f" --fn_pre={fn_samples_pre}"
        call += f" --fn_post={fn_samples_post}"
        call += f" --num_attrib={args.num_attrib}"
        os.system("rm -rf pointer_to/logs/evaluate")
        execute(call)
