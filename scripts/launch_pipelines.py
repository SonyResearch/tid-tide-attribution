import sys, os, time, random

SLEEPTIME = 1.5

print(f"Usage: python {sys.argv[0]} seed1-seedN combi1-combiM [--execute]")

# CALL = "python pipeline.py --what=tpre,gpre,a,tpost,gpost --job=miniartbench10_dit_edm --seed=??? --attrib=random&&& --sbatch slurm:partition=sharedp"

# CALL = "python pipeline.py --what=a,tpost,gpost --job=cifar10_dit_edm --seed=??? --attrib=conddino&&& --sbatch slurm:partition=ds_l40s"
CALL = "python pipeline.py --what=tpre,gpre,a,tpost,gpost --job=artbench10_dit_edm --seed=??? --attrib=random&&& --sbatch"

# CALL = "python pipeline.py --what=a,tpost,gpost --job=artbench10_dit_edm --seed=??? --attrib=ssis&&& --sbatch slurm:account=sfxfm slurm:partition=sfxfm"
# CALL = "python pipeline.py --what=a,tpost,gpost --job=coco_dit_edm --seed=??? --attrib=das&&& --sbatch"
# CALL = "python pipeline.py --what=a,tpost,gpost --job=coco_dit_edm --seed=??? --attrib=ssis&&& --sbatch slurm:account=sfxfm slurm:partition=sfxfm"

try:
    lo, hi = sys.argv[1].split("-")
    lo, hi = int(lo), int(hi)
except:
    lo, hi = int(sys.argv[1]), int(sys.argv[1])
SEEDS = [i for i in range(lo, hi + 1)]
if sys.argv[2].lower() == "none":
    NUMS = [None]
else:
    try:
        lo, hi = sys.argv[2].split("-")
        lo, hi = int(lo), int(hi)
    except:
        lo, hi = int(sys.argv[2]), int(sys.argv[2])
    NUMS = [i for i in range(lo, hi + 1)]
EXECUTE = len(sys.argv) > 3 and sys.argv[3].lower() == "--execute"

print()
print("CALL =", CALL)
print("SEEDS =", SEEDS)
print("NUMS =", NUMS)
print("EXECUTE =", EXECUTE)
print()
input('You should have all "combi&&&.py" ready. Ready? ')

i = 1
for n in NUMS:
    for s in SEEDS:
        c = CALL.replace("???", str(s))
        if n is None:
            c = c.replace("&&&", "")
        else:
            c = c.replace("&&&", str(n))
        print("-" * 80)
        print(i, "\t", c)
        print("-" * 80)
        if EXECUTE:
            os.system(c)
        time.sleep(SLEEPTIME + random.uniform(0, SLEEPTIME))
        i += 1

print("Done!")
