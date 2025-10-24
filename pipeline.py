import sys, os, argparse
import time

EXECUTE_CALLS = True
NEED_TRAK_ENV = ("dtrak", "das")

# Load arguments
parser = argparse.ArgumentParser()
parser.add_argument("--what", type=str, default=None, required=True)
parser.add_argument("--job", type=str, default=None, required=True)
parser.add_argument("--data_seed", type=int, default=None, required=True)
parser.add_argument("--attrib", type=str, default=None, required=True)
parser.add_argument("--num_attrib", type=int, default=20, required=False)
parser.add_argument("--control_factor", type=float, default=1.0, required=False)
parser.add_argument("--expand_factor", type=float, default=1.0, required=False)
parser.add_argument("--topk_factor", type=float, default=2.0, required=False)
parser.add_argument("--logpath", type=str, default="pointer_to/logs/", required=False)
parser.add_argument("--approach", type=str, default="edm", required=False)  # pass vp or edm
parser.add_argument("--half_epochs", action="store_true")
parser.add_argument("--use_last_ckpt", action="store_true")
parser.add_argument("--no_exec", action="store_true")
args, args_extra = parser.parse_known_args()

# Check what to do
args.what = args.what.split(",")
for i, aux in enumerate(args.what):
    if aux not in ("tpre", "gpre", "a", "tpost", "gpost"):
        print(f'ERROR: Unknown instruction "{aux}"')
        sys.exit()

# Check extra arguments
for ae in args_extra:
    if not ae.startswith("pipe:") and not ae.startswith("slurm:"):
        print(
            'ERROR: Cannot pass extra arguments other than "slurm:xxx=yyy" and "pipe:xxx=yyy"'
        )
        sys.exit()

# Set num_removal and num_gen depending on data set
if "cifar2" in args.job:
    args.num_removal = int(100 * args.topk_factor)
    if args.num_attrib != 10:
        input(f"CIFAR2: Sure you want to run with --num_attrib={args.num_attrib}? ")
elif "cifar10" in args.job:
    args.num_removal = int(500 * args.topk_factor)
elif "celeba" in args.job:
    args.num_removal = int(1628 * args.topk_factor)
elif "coco" in args.job:
    args.num_removal = int(1183 * args.topk_factor)
else:
    raise NotImplementedError
args.num_gen = args.num_attrib + int(args.num_attrib * args.control_factor)

# Define filenames
jobname = f"{args.job}_ds{args.data_seed}_{args.attrib}"
jobname_pre = f"{args.job}_ds{args.data_seed}_pre"
jobname_post = f"{args.job}_ds{args.data_seed}_post-{args.attrib}"
confname = args.job
logpath_pre = os.path.join(args.logpath, jobname_pre)
logpath_post = os.path.join(args.logpath, jobname_post)
fn_samples_pre = f"{logpath_pre}/samples.pt"
fn_samples_post = f"{logpath_post}/samples.pt"
fn_attributed = f"{logpath_post}/attrib-ids.pt"
fn_sh = os.path.join(args.logpath, "tmp", jobname + ".sh")
os.makedirs(os.path.split(fn_sh)[0], exist_ok=True)


###############################################################################
# Helper functions
###############################################################################


def finalize(call, preorpost, in_trak_env=False):
    if preorpost == "pre":
        jobname = jobname_pre
        logpath = logpath_pre
    else:
        jobname = jobname_post
        logpath = logpath_post
    call += (
        f" slurm.jobname={jobname} slurm.logpath={logpath} slurm.nnodes=1 slurm.ngpus=1"
    )
    for ae in args_extra:
        if ae.startswith("pipe:"):
            nameval = ae.split(":")[-1]
            call += f" {nameval}"
    if in_trak_env:
        return "/bin/bash scripts/run_in_trak_env.sh " + call
    return call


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
# Construct .sh lines
###############################################################################

lines = ["#! /bin/bash"]
for instruct in args.what:

    # Train 1st model
    if instruct == "tpre":
        lines.append("rm -rf " + logpath_pre)
        lines.append("mkdir " + logpath_pre)
        call = f"python train.py --conf=configs/{confname}.yaml"
        if args.half_epochs:
            call += " --half_epochs"
        call = finalize(call, "pre")
        lines.append(call)

    # 1st generation
    if instruct == "gpre":
        call = f"python generate.py" + get_arg_checkpoint("pre")
        call += f" --fn_out={fn_samples_pre}"
        call += f" --num_gen={args.num_gen} --expand_factor={args.expand_factor}"
        call += f" --data_seed={args.data_seed}"
        call += f" --approach={args.approach}"
        call = finalize(call, "pre")
        lines.append(call)

    # Attribution
    if instruct == "a":
        lines.append("rm -rf " + logpath_post)
        lines.append("mkdir " + logpath_post)
        call = f"python attrib.py --method={args.attrib}" + get_arg_checkpoint("pre")
        call += f" --fn_samples={fn_samples_pre}"
        call += f" --fn_out={fn_attributed}"
        call += f" --num_attrib={args.num_attrib} --top_k_attrib={args.num_removal}"
        call = finalize(call, "pre", in_trak_env=args.attrib in NEED_TRAK_ENV)
        lines.append(call)

    # Train 2nd model
    if instruct == "tpost":
        call = f"python train.py --conf=configs/{confname}.yaml"
        if args.half_epochs:
            call += " --half_epochs"
        call += f" data.remove_selected_datapoints={fn_attributed}"
        call = finalize(call, "post")
        lines.append(call)

    # 2nd generation
    if instruct == "gpost":
        call = f"python generate.py" + get_arg_checkpoint("post")
        call += f" --pre_seeds={fn_samples_pre}"
        call += f" --fn_out={fn_samples_post}"
        call += f" --num_gen={args.num_gen}"
        call += f" --data_seed={args.data_seed}"
        call += f" --approach={args.approach}"
        call = finalize(call, "post")
        lines.append(call)


###############################################################################
# Finish
###############################################################################

# Write sh
with open(fn_sh, "w") as f:
    for line in lines:
        f.write(line + "\n")
os.system("chmod +x " + fn_sh)

# Create slurm command
call = "srun --export ALL,OMP_NUM_THREADS=1 --unbuffered"
call += f" --job-name {jobname}"
overrided_names = []
for ae in args_extra:
    if ae.startswith("slurm:"):
        name, val = ae.split(":")[-1].split("=")
        call += f" --{name} {val}"
        overrided_names.append(name)
if "partition" not in overrided_names:
    call += " --partition ds"
if "account" not in overrided_names:
    call += " --account ds"
call += " --nodes 1"
if "gres" not in overrided_names:
    call += " --gres gpu:1"
call += f" {fn_sh}"

# Print all & execute
print()
print("--> This is the content of " + fn_sh + ":")
print()
os.system("cat " + fn_sh)
print()
print("--> This is the proposed srun line:")
print()
print(call)
print()
if not args.no_exec:
    print("--> Execute")
    print()
    os.system(call)
    print()
