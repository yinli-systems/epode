"""Print the schema of the newest checkpoint of a worker (0 = legacy take4 format, >= 2 = take5 format, -1 = none)."""
import sys, glob, torch
ck = sorted(glob.glob(f"{sys.argv[1]}/w{sys.argv[2]}_r*.pt"))
print(torch.load(ck[-1], map_location="cpu", weights_only=False, mmap=True).get("schema", 0) if ck else -1)
