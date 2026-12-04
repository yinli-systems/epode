#!/usr/bin/env python3
"""mcq_many_probe.py CKPT CFG OUT_JSON. Can the model pick the right option among
k = 4, 10, 26, 50 options? MMLU test (never trained), 600 questions (every 23rd). Options = the correct answer + its 3 original distractors
+ (k - 4) distractors taken from OTHER questions of the same subject with similar length (0.5-2x, distinct); the correct position cycles
evenly over the k positions. Labels: A.. (k <= 26), 1.. (k = 50). Zero-shot plain text: "Question: ..\\n<options>\\nAnswer with the option
label.\\nAnswer:"; the prediction = argmax of the next-token log-probs over the k label tokens (each label is one token; checked).
Reports accuracy (chance = 100/k), the share of the most-chosen label (letter habit), and the share of predictions at the first / last
position. Prints MCQMANY {...}."""
import json, random, sys, torch
sys.path.insert(0, "/opt/flag_eval"); sys.path.insert(0, "/opt/flag_eval/model")
from flag_eval_build import build
import pyarrow.parquet as pq
from tokenizers import Tokenizer
ck, cfg, out = sys.argv[1:4]
tok = Tokenizer.from_file("/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json")
rows = pq.read_table("/opt/flag_eval/raw_evals/mmlu/main/all/test-00000-of-00001.parquet").to_pylist()
by_subj = {}
for r in rows: by_subj.setdefault(r["subject"], []).append(str(r["choices"][r["answer"]]).strip())
EV = rows[::23][:600]; m = build(ck, cfg); R = dict(ckpt=ck, n=len(EV))
for k in (4, 10, 26, 50):
    labs = [chr(65 + i) for i in range(k)] if k <= 26 else [str(i + 1) for i in range(k)]
    lid = [tok.encode(" " + l, add_special_tokens=False).ids for l in labs]
    assert all(len(x) == 1 for x in lid), [l for l, x in zip(labs, lid) if len(x) != 1]
    lid = [x[0] for x in lid]; seqs = []; gold = []
    for i, r in enumerate(EV):
        rng = random.Random(1000 * k + i); correct = str(r["choices"][r["answer"]]).strip()
        wrong = [str(c).strip() for j, c in enumerate(r["choices"]) if j != r["answer"]]
        have = {x.lower() for x in [correct] + wrong}; pool = by_subj[r["subject"]][:]; rng.shuffle(pool)
        for c in pool:
            if len(wrong) >= k - 1: break
            if c.lower() not in have and 0.5 * len(correct) - 3 <= len(c) <= 2 * len(correct) + 6: wrong.append(c); have.add(c.lower())
        for c in pool:                       # small subjects: relax the length rule
            if len(wrong) >= k - 1: break
            if c.lower() not in have: wrong.append(c); have.add(c.lower())
        wrong = wrong[:k - 1]; rng.shuffle(wrong); t = i % k
        if len(wrong) < k - 1: continue
        opts = wrong[:t] + [correct] + wrong[t:]
        text = f"Question: {r['question'].strip()}\n" + "\n".join(f"{labs[j]}. {o}" for j, o in enumerate(opts)) + "\nAnswer with the option label.\nAnswer:"
        seqs.append([0] + tok.encode(text, add_special_tokens=False).ids); gold.append(t)
    preds = []
    order = sorted(range(len(seqs)), key=lambda j: -len(seqs[j])); b = 0; P = {}
    while b < len(order):
        n = max(1, 16384 // len(seqs[order[b]])); grp = order[b:b + n]; b += n; T = len(seqs[grp[0]])
        x = torch.zeros(len(grp), T, dtype=torch.long)
        for j, s in enumerate(grp): x[j, :len(seqs[s])] = torch.tensor(seqs[s])
        with torch.no_grad():
            lg = m(x.cuda()).logits
        for j, s in enumerate(grp): P[s] = int(torch.argmax(lg[j, len(seqs[s]) - 1, lid].float()).item())
        del lg
    preds = [P[j] for j in range(len(seqs))]
    from collections import Counter
    c = Counter(preds); N = len(preds)
    R[f"k{k}"] = dict(n=N, acc=round(100 * sum(p == g for p, g in zip(preds, gold)) / N, 2), chance=round(100 / k, 2),
                      top_label=labs[c.most_common(1)[0][0]], top_label_share=round(100 * c.most_common(1)[0][1] / N, 1),
                      first_pos=round(100 * c[0] / N, 1), last_pos=round(100 * c[k - 1] / N, 1))
    print("K", k, json.dumps(R[f"k{k}"]), flush=True)
json.dump(R, open(out, "w"), indent=1); print("MCQMANY", json.dumps(R), flush=True)
