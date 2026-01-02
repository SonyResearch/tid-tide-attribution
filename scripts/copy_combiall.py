import sys, os

print(
    f"Usage: python {sys.argv[0]} <base_folder_combiall_seed1> seed1-seedN combi1-combiM [--execute]"
)

BASE_FOLDER = sys.argv[1]
assert "_s1_" in sys.argv[1]
assert "?" not in sys.argv[1] and "&" not in sys.argv[1]
BASE_FOLDER = BASE_FOLDER.replace("_s1_", "_???_")
try:
    lo, hi = sys.argv[2].split("-")
    lo, hi = int(lo), int(hi)
except:
    lo, hi = int(sys.argv[2]), int(sys.argv[2])
SEEDS = [i for i in range(lo, hi + 1)]
try:
    lo, hi = sys.argv[3].split("-")
    lo, hi = int(lo), int(hi)
except:
    lo, hi = int(sys.argv[3]), int(sys.argv[3])
NUMS = [i for i in range(lo, hi + 1)]
EXECUTE = len(sys.argv) > 4 and sys.argv[4].lower() == "--execute"

print()
print("FOLDER =", BASE_FOLDER)
print("SEEDS =", SEEDS)
print("NUMS =", NUMS)
print("EXECUTE =", EXECUTE)
print()
input(f'You should have "attribution/combi.py" ready. Ready? ')

base_folder = "_".join(BASE_FOLDER.split("_")[:-1] + ["combi&&&/"])

for c in NUMS:
    # Copy python file
    call = f"cp attribution/combi.py attribution/combi{c}.py"
    print(call)
    if EXECUTE:
        os.system(call)
        pass
    for s in SEEDS:
        # Copy folder
        f_in = base_folder.replace("_???_", f"_s{s}_").replace("&&&", "all")
        f_out = base_folder.replace("_???_", f"_s{s}_").replace("&&&", str(c))
        call = f"cp -r {f_in} {f_out}"
        print(call)
        if EXECUTE:
            os.system("rm -rf " + f_out)
            os.system(call)

print("Done!")
