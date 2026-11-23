"""make_migration: audited --resume_metadata for a legacy (take4-format) worker checkpoint.
round_tokens = steps since the current round began (midpoint of the two logged steps around the round change);
consumed_tokens = step x tokens/step; ratio = last merged round's total tokens / this worker's tokens.
  python make_migration.py OUT_DIR WORKER_ID TOKENS_PER_STEP DEST.json"""
import sys, json, glob, torch
out, w, tps, dest = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
ck = sorted(glob.glob(f"{out}/w{w}_r*.pt"))[-1]
sd = torch.load(ck, map_location="cpu", weights_only=False, mmap=True)
step, r = sd["step"], sd["outer_round"]; assert sd.get("schema", 0) < 2, "not a legacy checkpoint"
L = [json.loads(l) for l in open(f"{out}/log_w{w}.jsonl")]
S = [x for x in L if "loss" in x and "step" in x and x["step"] <= step]
before = [x["step"] for x in S if x.get("round") == r + 0 and x.get("round") is not None]
after = [x["step"] for x in S if x.get("round") == r + 1]
s0 = (max(before) + min(after)) / 2 if before and after else step
o = [x["outer"] for x in L if "outer" in x and x["outer"]["round"] == r][-1]
ratio = sum(o["tokens_by_worker"].values()) / o["tokens_by_worker"][str(w)]
m = dict(worker_id=w, checkpoint_step=step, outer_round=r, round_tokens=float(round(step - s0) * tps), consumed_tokens=step * tps,
         ratio=round(ratio, 4), audit=f"{ck}: round {r} began between logged steps {max(before) if before else '?'} and {min(after) if after else '?'}; tokens/step {tps}")
json.dump(m, open(dest, "w"), indent=1); print(json.dumps(m))
