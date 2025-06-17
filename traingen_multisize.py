import sys, os, argparse

# Load arguments
parser = argparse.ArgumentParser()
parser.add_argument("--conf", type=str, default=None, required=True)
parser.add_argument("--sizes", type=str, default=None, required=True)
parser.add_argument("--no_generation", action="store_true")
parser.add_argument("--num_gen", type=int, default=1000, required=False)
parser.add_argument("--ngpu_gen", type=int, default=1, required=False)
args = parser.parse_args()

args.sizes = args.sizes.split(",")

# Run
for n_str in args.sizes:
    n_int = int(n_str)

    # Base
    filename = os.path.split(args.conf)[-1].replace(".yaml", "")
    tmp = filename.split("_")
    tmp[0] += "-" + n_str
    jobname = "_".join(tmp)

    # Train
    cmd = f"rm -rf pointer_to/logs/{jobname}"
    os.system(cmd)
    cmd = f"python slurm/run.py --pyfile=train.py --jobname={jobname}"
    cmd += f" --conf={args.conf}"
    cmd += f" data.subsample_train={n_int}"
    # cmd += f" training.num_epochs=1 training.num_updates_train=40"
    print("*" * 80)
    print(cmd)
    print("*" * 80)
    os.system(cmd)

    # Generate with both checkpoints
    if not args.no_generation:
        for ck in ["best", "last"]:
            cmd = f"rm -rf pointer_to/logs/gen_{jobname}"
            os.system(cmd)
            cmd = f"python slurm/run.py --pyfile=scripts/gen_fid/generate.py --jobname=gen_{jobname}"
            cmd += f" --partition=ds_l40s --ngpus={args.ngpu_gen}"
            cmd += f" --checkpoint=pointer_to/logs/{jobname}/checkpoint_{ck}.ckpt"
            cmd += f" --num_gen={args.num_gen} --folder_out=samples-{args.num_gen}-{ck}"
            print("*" * 80)
            print(cmd)
            print("*" * 80)
            os.system(cmd)
        cmd = f"rm -rf pointer_to/logs/gen_{jobname}"
        os.system(cmd)
