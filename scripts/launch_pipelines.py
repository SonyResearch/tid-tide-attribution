import sys, os, time, random

SLEEPTIME = 2

print(f"Usage: python {sys.argv[0]} seed1-seedN combi1-combiM [--execute]")

# CALL = "python pipeline.py --what=a,tpost,gpost --job=cifar10_dit_edm --seed=??? --attrib=combi&&& --sbatch"
CALL = "python pipeline.py --what=a,tpost,gpost --job=cifar10_dit_edm --seed=??? --attrib=ssis&&& --sbatch"

try:
    lo, hi = sys.argv[1].split("-")
    lo, hi = int(lo), int(hi)
except:
    lo, hi = int(sys.argv[1]), int(sys.argv[1])
SEEDS = [i for i in range(lo, hi + 1)]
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
        c = CALL.replace("???", str(s)).replace("&&&", str(n))
        print("-" * 80)
        print(i, "\t", c)
        print("-" * 80)
        if EXECUTE:
            os.system(c)
        time.sleep(SLEEPTIME + random.uniform(0, SLEEPTIME))
        i += 1

print("Done!")
