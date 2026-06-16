import sys, os, argparse

EXECUTE_CALLS = True
NEED_TRAK_ENV = ("dtrak", "das", "das_no_error", "das_no_kernel", "das_no_error_l2")

# Methods that run attribution/rtattrib_posthoc.py directly
POSTHOC_ATTRIB_METHODS = {"rtattrib_posthoc"}

# Environment variables
RUN_ENV = {
    "OMP_NUM_THREADS": "1",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}

# Load arguments
parser = argparse.ArgumentParser()
parser.add_argument("--what", type=str, default=None, required=True)
parser.add_argument("--job", type=str, default=None, required=True)
parser.add_argument("--seed", type=int, default=None, required=True)
parser.add_argument("--attrib", type=str, default=None, required=True)
parser.add_argument("--subsample", type=int, default=0, required=False)
parser.add_argument("--num_attrib", type=int, default=20, required=False)
parser.add_argument("--control_factor", type=float, default=1.0, required=False)
parser.add_argument("--topk_factor", type=float, default=2.0, required=False)
parser.add_argument("--logpath", type=str, default="pointer_to/logs/", required=False)
parser.add_argument("--use_last_ckpt", action="store_true")
parser.add_argument("--no_exec", action="store_true")
parser.add_argument("--ngpus", type=int, default=1, required=False)
parser.add_argument("--base_job", type=str, default=None, required=False,
                    help="Base job whose pre-dir holds reference samples.pt "
                         "(for posthoc methods that skip tpre/gpre)")
args, args_extra = parser.parse_known_args()

# Check what to do
args.what = args.what.split(",")
for i, aux in enumerate(args.what):
    if aux not in ("tpre", "gpre", "a", "tpost", "gpost"):
        print(f'ERROR: Unknown instruction "{aux}"')
        sys.exit()

# Check extra arguments. Only "pipe:xxx=yyy" config overrides are meaningful on
# Dart. Legacy "slurm:xxx=yyy" submission args (partition/account/...) are
# accepted but ignored so existing command lines keep working.
for ae in args_extra:
    if not ae.startswith("pipe:") and not ae.startswith("slurm:"):
        print(
            'ERROR: Cannot pass extra arguments other than "slurm:xxx=yyy" and "pipe:xxx=yyy"'
        )
        sys.exit()

# Set num_removal and num_gen depending on data set
if "cifar10" in args.job:
    args.num_removal = int(500 * args.topk_factor)
elif "artbench10" in args.job:
    args.num_removal = int(499 * args.topk_factor)
elif "celeba" in args.job:
    args.num_removal = int(1628 * args.topk_factor)
elif "wikiart" in args.job:
    args.num_removal = int(736 * args.topk_factor)
elif "coco" in args.job:
    args.num_removal = int(1183 * args.topk_factor)
else:
    raise NotImplementedError
args.num_gen = args.num_attrib + int(args.num_attrib * args.control_factor)

# Define filenames
confname = args.job
jobname_base = f"{args.job}_s{args.seed}_k{args.topk_factor}_na{args.num_attrib}_sb{args.subsample}_g{args.ngpus}"
jobname = f"{args.attrib}_{jobname_base}"
logpath_pre = os.path.join(args.logpath, f"{jobname_base}--pre")
logpath_post = os.path.join(args.logpath, f"{jobname_base}--post_{args.attrib}")
# For posthoc methods, reference samples come from the base pre-dir (--base_job).
if args.base_job is not None:
    base_jobname = f"{args.base_job}_s{args.seed}_k{args.topk_factor}_na{args.num_attrib}_sb{args.subsample}_g{args.ngpus}"
    fn_samples_pre = os.path.join(args.logpath, f"{base_jobname}--pre", "samples.pt")
else:
    fn_samples_pre = f"{logpath_pre}/samples.pt"
fn_samples_post = f"{logpath_post}/samples.pt"
fn_attributed = f"{logpath_post}/attrib-ids.pt"
fn_sh = os.path.join(args.logpath, "tmp", f"{jobname}.sh")
os.makedirs(os.path.split(fn_sh)[0], exist_ok=True)


###############################################################################
# Helper functions
###############################################################################


def finalize(call, preorpost, in_trak_env=False):
    if preorpost == "pre":
        logpath = logpath_pre
    else:
        logpath = logpath_post
    call += f" slurm.jobname={jobname} slurm.logpath={logpath} slurm.nnodes=1 slurm.ngpus={args.ngpus}"
    call += f" seed={args.seed}"
    for ae in args_extra:
        if ae.startswith("pipe:"):
            nameval = ae.split(":")[-1]
            if not nameval.startswith("seed="):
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
# Construct command lines
###############################################################################

lines = ["#! /bin/bash"]
for instruct in args.what:

    # Train 1st model
    if instruct == "tpre":
        lines.append("python scripts/prepare_folder.py " + logpath_pre + " pre")
        call = f"python train.py --conf=configs/{confname}.yaml"
        if args.subsample > 0:
            call += f" data.subsample_train={args.subsample}"
        if args.use_last_ckpt:
            call += f" checkpoint={logpath_pre}/checkpoint_last.ckpt"
        call = finalize(call, "pre")
        lines.append(call)

    # 1st generation
    if instruct == "gpre":
        call = f"python generate.py" + get_arg_checkpoint("pre")
        call += f" --fn_out={fn_samples_pre}"
        call += f" --num_gen={args.num_gen}"
        call = finalize(call, "pre")
        lines.append(call)

    # Attribution
    if instruct == "a":
        lines.append("python scripts/prepare_folder.py " + logpath_post + " post")
        if args.attrib in POSTHOC_ATTRIB_METHODS:
            call = f"python -m attribution.rtattrib_posthoc"
            call += f" --conf=configs/{confname}.yaml"
            call += f" --fn_out={fn_attributed}"
            call += f" --num_attrib={args.num_attrib} --top_k_attrib={args.num_removal}"
            call = finalize(call, "pre")
        else:
            call = f"python -u attrib.py --method={args.attrib}" + get_arg_checkpoint("pre")
            call += f" --fn_samples={fn_samples_pre}"
            call += f" --fn_out={fn_attributed}"
            call += f" --num_attrib={args.num_attrib} --top_k_attrib={args.num_removal}"
            call = finalize(call, "pre", in_trak_env=args.attrib in NEED_TRAK_ENV)
        lines.append(call)

    # Train 2nd model
    if instruct == "tpost":
        call = f"python train.py --conf=configs/{confname}.yaml"
        call += f" data.remove_selected_datapoints={fn_attributed}"
        call += f" attrib.enabled=false"
        if args.subsample > 0:
            call += f" data.subsample_train={args.subsample}"
        call = finalize(call, "post")
        lines.append(call)

    # 2nd generation
    if instruct == "gpost":
        call = f"python generate.py" + get_arg_checkpoint("post")
        call += f" --pre_seeds={fn_samples_pre}"
        call += f" --fn_out={fn_samples_post}"
        call += f" --num_gen={args.num_gen}"
        call = finalize(call, "post")
        lines.append(call)


###############################################################################
# Finish: write the self-contained script, then launch it as a detached
# background job (Dart has no SLURM scheduler). The script runs the stages
# sequentially and survives terminal disconnect.
###############################################################################

# Set the env vars that srun --export used to provide.
for k, v in RUN_ENV.items():
    os.environ[k] = v

# Write sh (for reference / reproducibility only; not submitted to any scheduler)
header = ["#!/bin/bash", "set -e"]
for k, v in RUN_ENV.items():
    header += [f"export {k}={v}"]
with open(fn_sh, "w") as f:
    for line in header + lines[1:]:
        f.write(line + "\n")
os.system("chmod +x " + fn_sh)

# Print all
print()
print("--> This is the content of " + fn_sh + ":")
print()
os.system("cat " + fn_sh)
print()

# Launch the generated script as a detached background job (Dart has no
# scheduler). start_new_session=True runs it in its own session so it survives
# terminal/SSH disconnect; `set -e` in the script aborts on the first failure.
# Logs go to the same paths the SLURM pipeline uses: {fn_sh}.out / {fn_sh}.err.
if not args.no_exec:
    import subprocess
    fn_out, fn_err = fn_sh + ".out", fn_sh + ".err"
    proc = subprocess.Popen(
        ["/bin/bash", fn_sh],
        stdout=open(fn_out, "w"),
        stderr=open(fn_err, "w"),
        start_new_session=True,
    )
    print("--> Launched in background (Dart, detached — survives disconnect)")
    print(f"    PID: {proc.pid}")
    print(f"    out: {fn_out}")
    print(f"    err: {fn_err}")
    print(f"    monitor: tail -f {fn_out}")
    print()
