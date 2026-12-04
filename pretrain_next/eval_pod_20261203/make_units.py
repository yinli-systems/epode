#!/usr/bin/env python3
"""make_units.py OUTDIR [WANT].
Splits one checkpoint's eval into units that 4 A40s pull from a queue (run_step_eval.sh v4). Each task is cut into K shards by doc
index (doc i -> shard i % K; lm-eval `samples`, one index list per leaf task), so every shard has the same mix of long and short docs.
Generation tasks run at a fixed batch of 64 (MBPP 16: its 3-shot prompts are about twice as long) (12-03 test: 128 GSM8K docs in 53 s at 64 vs 3.5 s/doc at 'auto' = 4; 128 runs out of memory),
loglikelihood tasks at 'auto' with cap FE_MAXBS. Writes OUTDIR/units.tsv (longest first) + OUTDIR/shards/*.json.
WANT: 'all' or a comma list of unit groups (mmlu5,gsm8k_cot8,hellaswag0,mbpp_lf3,avg7_0,cmmlu0,humaneval0,mmlu_cloze0,mmlu_cloze5,cmmlu_cloze5) to rerun only those."""
import json, os, sys
O = sys.argv[1]; want = sys.argv[2] if len(sys.argv) > 2 else "all"
S = json.load(open("/opt/flag_eval/task_sizes.json")); size, groups = S["sizes"], S["groups"]
LL = os.environ.get("LL_MAXBS", "64")
AVG7 = ["arc_easy", "arc_challenge", "piqa", "winogrande", "boolq", "openbookqa", "sciq"]
#        unit group,   tasks,          fewshot, batch, maxbs, lm_tasks include, shards, cost (GPU-min at 1 shard, 12-03 estimate)
PLAN = [("mmlu5",      ["mmlu"],        5, "auto", LL,  0, 3, 24),
        ("gsm8k_cot8", ["gsm8k_cot"],   8, "64",   "0", 0, 2, 10),
        ("hellaswag0", ["hellaswag"],   0, "auto", LL,  0, 2, 9),
        ("mbpp_lf3",   ["mbpp_lf"],     3, "16",   "0", 1, 2, 6),   # 3-shot code prompts ~2x GSM8K length: 64 and 32 run out of memory (12-03)
        ("avg7_0",     AVG7,            0, "auto", LL,  0, 1, 7),
        ("cmmlu0",     ["cmmlu"],       0, "auto", LL,  0, 1, 4),
        ("humaneval0", ["humaneval"],   0, "64",   "0", 0, 1, 2),
        # 12-03 10:30Z: MMLU cloze 5-shot (score the answer text, no A-D letters). Saga-7B's history shows MMLU-letters stays near
        # chance until a model binds letters to options (Saga had ~3.8% MC-format data from the start, the flagship s1 has ~0), so
        # cloze is the earlier knowledge signal. Reported as acc_norm (length-normalised, the usual cloze metric; the group line printed by lm-eval shows acc only).
        ("mmlu_cloze0", ["mmlu_continuation"], 0, "auto", LL, 0, 2, 14),
        # 12-03 11:12Z: 5-shot cloze, comparable with Saga's history. With FE_FASTLL=1 (fast_ll.py, validated
        # 12-03 11:54Z on all 14,042 step-2000 questions: 28.07 vs stock 27.95, 2.95x faster) ~27 GPU-min -> 4 shards.
        ("mmlu_cloze5", ["mmlu_continuation"], 5, "auto", LL, 0, 4, 27),
        # 12-04: CMMLU in cloze form, 5-shot (make_cmmlu_cloze.py tasks in
        # lm_tasks/cmmlu_cloze: "问题：..\n答案：", the 4 option texts scored, acc_norm). Letter-format CMMLU sits at chance (25.0) at step 4000,
        # cloze 5-shot 34.05. 11,582 questions, 162 s on the B300 unsharded -> ~10 GPU-min on an A40, 2 shards.
        ("cmmlu_cloze5", ["cmmlu_cloze"], 5, "auto", LL, 1, 2, 10),
        # 12-04 18:00 Dubai: logical reasoning, configs from make_reason_tasks.py
        # (lm_tasks/reason_local: lm-eval's own prompts on the local evalsuite copies). By name only for now (not in 'all').
        ("rbbh_fs3",    ["rbbh_fs"],    3, "32",   "0", 1, 2, 16),   # BBH 27 tasks 3-shot direct answer
        ("ragi_logic0", ["ragi_logic"], 0, "auto", LL,  1, 1, 8),    # AGIEval lsat-ar/lr/rc + logiqa-en/zh, 0-shot MC
        ("ranli0",      ["ranli"],      0, "auto", LL,  1, 1, 5),    # ANLI r1-r3 0-shot
        ("rbbh_cot3",   ["rbbh_cot"],   3, "32",   "0", 1, 6, 90),   # BBH 3-shot chain-of-thought (the usual BBH number)
        # 12-04 18:15 Dubai: pure language ability, configs from make_lang_tasks.py (lm_tasks/lang_local)
        ("lblimp0",     ["lblimp"],     0, "auto", LL,  1, 2, 10),   # BLiMP 67 x 1,000 grammatical/ungrammatical minimal pairs
        ("lambada0",    ["llambada"],   0, "auto", LL,  1, 1, 3),    # LAMBADA (OpenAI) last-word prediction, acc + perplexity
        # 12-04 19:30 Dubai: MMLU-Pro 5-shot, letters (leaderboard protocol = Saga's history) and cloze
        # (cloze: 10 option texts on long 5-shot contexts -> auto batch capped at 16; 64 ran out of memory on the A40 in the smoke test)
        ("mmlupro5",    ["lmmlu_pro"],  5, "auto", LL,  1, 4, 50),
        ("mmluproc5",   ["lmmlu_pro_cloze"], 5, "auto", "16", 1, 4, 55)]
REASON = {"rbbh_fs3", "ragi_logic0", "ranli0", "rbbh_cot3", "lblimp0", "lambada0", "mmlupro5", "mmluproc5"}
NOT_IN_ALL = {"mmlu_cloze0"} | REASON  # 0-shot cloze (~14 GPU-min stock) runs only by name since the switch to 5-shot (12-03)
os.makedirs(f"{O}/shards", exist_ok=True); units = []
for name, tasks, nfs, bs, mb, inc, K, cost in PLAN:
    if (want == "all" and name in NOT_IN_ALL) or (want != "all" and name not in want.split(",")): continue
    leaves = [x for t in tasks for x in groups[t]]
    for k in range(K):
        smp = "-"
        if K > 1:
            smp = f"{O}/shards/{name}_s{k}of{K}.json"
            json.dump({x: [i for i in range(size[x]) if i % K == k] for x in leaves}, open(smp, "w"))
        units.append((cost / K, f"{name}_s{k}of{K}" if K > 1 else name, ",".join(tasks), nfs, bs, mb, inc, smp))
units.sort(key=lambda u: -u[0])
with open(f"{O}/units.tsv", "w") as f:
    for u in units: f.write("\t".join(str(x) for x in u[1:]) + "\n")
print("UNITS", len(units), " ".join(u[1] for u in units))
