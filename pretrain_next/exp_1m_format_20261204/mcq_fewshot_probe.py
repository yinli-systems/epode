#!/usr/bin/env python3
"""mcq_fewshot_probe.py CKPT CFG OUT_JSON (eval pod; 2026-12-04 20:00 Dubai,
 . Does showing more solved examples teach the model to answer multiple-choice questions by LETTER?
Data: MMLU test (cais/mmlu 'all', 14,042 q, local copy raw_evals/mmlu). Eval set = every 14th question (1,003, all subjects);
example pool = the questions with index % 14 == 7 (disjoint, 1,003). Each eval question gets its own fixed random order of the pool,
so the 5 examples are the first 5 of the 10, which are the first 10 of the 25.
Prompt (lm-eval MMLU layout): "The following are multiple choice questions (with answers).\n\n" + k x "Q\nA. ..\nB. ..\nC. ..\nD. ..\n
Answer: X\n\n" + the question + "\nAnswer:"; the answer = argmax of the next-token log-probs of " A" " B" " C" " D".
Conditions: k = 0, 5, 10, 25; and k = 5 with the question's options rotated by one (A<-B<-C<-D<-A) -> content consistency = share of
questions where the CHOSEN CONTENT is the same in both orders (reads the options: high; letter habit / position bias: low; chance ~25%).
Reports accuracy, the distribution of the predicted letters, and content consistency. Prints MCQPROBE {...}."""
import json, os, random, sys, time, torch
sys.path.insert(0, "/opt/flag_eval")
from flag_eval_build import build
import pyarrow.parquet as pq
from tokenizers import Tokenizer
ck, cfg, out = sys.argv[1:4]
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
rows = pq.read_table("/opt/flag_eval/raw_evals/mmlu/main/all/test-00000-of-00001.parquet").to_pylist()
EV = [i for i in range(len(rows)) if i % 14 == 0]; POOL = [i for i in range(len(rows)) if i % 14 == 7]
L = ["A", "B", "C", "D"]; LID = [tok.encode(" " + x, add_special_tokens=False).ids for x in L]
assert all(len(x) == 1 for x in LID), LID; LID = [x[0] for x in LID]
def block(r, choices=None, ans=True):
    ch = choices or r["choices"]
    s = r["question"].strip() + "\n" + "".join(f"{L[j]}. {str(ch[j]).strip()}\n" for j in range(4)) + "Answer:"
    return s + (f" {L[r['answer']]}\n\n" if ans else "")
def prompt(i, k, rot=False):
    order = POOL[:]; random.Random(i).shuffle(order)
    head = "The following are multiple choice questions (with answers).\n\n" + "".join(block(rows[j]) for j in order[:k])
    r = rows[i]; ch = r["choices"]
    if rot: ch = ch[1:] + ch[:1]            # new position p shows old option p+1
    return head + block(r, ch, ans=False)
m = build(ck, cfg)
def run(cond):
    k, rot = cond
    seqs = [(i, [0] + tok.encode(prompt(i, k, rot), add_special_tokens=False).ids) for i in EV]
    seqs.sort(key=lambda x: -len(x[1])); pred = {}; t0 = time.time(); b = 0
    while b < len(seqs):
        n = max(1, 16384 // len(seqs[b][1])); grp = seqs[b:b + n]; b += n
        T = len(grp[0][1]); x = torch.zeros(len(grp), T, dtype=torch.long)
        for j, (_, ids) in enumerate(grp): x[j, :len(ids)] = torch.tensor(ids)
        with torch.no_grad():
            lg = m(x.cuda()).logits
        for j, (i, ids) in enumerate(grp):
            pred[i] = int(torch.argmax(lg[j, len(ids) - 1, LID].float()).item())
        del lg
    return pred, time.time() - t0, sum(len(s) for _, s in seqs)
R = dict(ckpt=ck, n=len(EV)); P = {}
CONDS = [(int(c.rstrip("r")), c.endswith("r")) for c in os.environ.get("MCQ_CONDS", "0,5,10,25,5r").split(",")]   # 12-04: subset for the arm evals
for cond in CONDS:
    p, dt, ntok = run(cond); P[cond] = p; name = f"k{cond[0]}" + ("_rot" if cond[1] else "")
    gold = [(rows[i]["answer"] - 1) % 4 if cond[1] else rows[i]["answer"] for i in EV]   # rotated: old option a sits at a-1
    R[name] = dict(acc=round(100 * sum(p[i] == g for i, g in zip(EV, gold)) / len(EV), 2),
                   letters={L[c]: round(100 * sum(p[i] == c for i in EV) / len(EV), 1) for c in range(4)},
                   seconds=round(dt), tokens=ntok)
    print("COND", name, json.dumps(R[name]), flush=True)
# content chosen: original order picks option p[i]; rotated order position q shows old option (q + 1) % 4
same = sum(P[(5, False)][i] == (P[(5, True)][i] + 1) % 4 for i in EV) if (5, True) in P and (5, False) in P else 0
R["k5_content_consistency"] = round(100 * same / len(EV), 1)
R["k5_same_letter_after_rotation"] = round(100 * sum(P[(5, False)][i] == P[(5, True)][i] for i in EV) / len(EV), 1) if (5, True) in P else None
json.dump(R, open(out, "w"), indent=1); print("MCQPROBE", json.dumps(R), flush=True)
