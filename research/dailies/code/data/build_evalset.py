"""build_evalset: standard zero-shot benchmark items for Keyframe auto-eval -> one JSON (lm-eval-harness style prompts).

Every item is {task, choices: [[context, continuation], ...], gold}. All tasks here are in the darkroom decontamination
index, so training data was filtered against them.  python build_evalset.py OUT.json
"""
import sys, json, random, re
from datasets import load_dataset, get_dataset_config_names
OUT = sys.argv[1]
rng = random.Random(0)
items = []
def take(rows, n):
    rows = list(rows); rng.shuffle(rows); return rows[:n] if n else rows
def hs_pre(t):
    t = t.strip().replace(" [title]", ". "); t = re.sub(r"\[.*?\]", "", t); return t.replace("  ", " ")
for r in take(load_dataset("Rowan/hellaswag", split="validation"), 2000):
    ctx = hs_pre(r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize())
    items.append(dict(task="hellaswag", choices=[[ctx, " " + hs_pre(e)] for e in r["endings"]], gold=int(r["label"]), norm=True))
for cfg, task in (("ARC-Easy", "arc_easy"), ("ARC-Challenge", "arc_challenge")):
    for r in load_dataset("allenai/ai2_arc", cfg, split="test"):
        if r["answerKey"] not in r["choices"]["label"]: continue
        ctx = f"Question: {r['question']}\nAnswer:"
        items.append(dict(task=task, choices=[[ctx, " " + t] for t in r["choices"]["text"]], gold=r["choices"]["label"].index(r["answerKey"]), norm=True))
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
for r in pq.read_table(hf_hub_download("ybisk/piqa", "plain_text/validation/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")).to_pylist():
    ctx = f"Question: {r['goal']}\nAnswer:"
    items.append(dict(task="piqa", choices=[[ctx, " " + r["sol1"]], [ctx, " " + r["sol2"]]], gold=int(r["label"]), norm=True))
for r in load_dataset("allenai/winogrande", "winogrande_xl", split="validation"):
    i = r["sentence"].index("_"); cont = " " + r["sentence"][i + 1:].strip()
    items.append(dict(task="winogrande", choices=[[r["sentence"][:i] + o, cont] for o in (r["option1"], r["option2"])], gold=int(r["answer"]) - 1, norm=False))
for r in take(load_dataset("google/boolq", split="validation"), 1500):
    ctx = f"{r['passage']}\nQuestion: {r['question']}?\nAnswer:"
    items.append(dict(task="boolq", choices=[[ctx, " no"], [ctx, " yes"]], gold=int(r["answer"]), norm=False))
for r in load_dataset("allenai/openbookqa", "main", split="test"):
    ctx = r["question_stem"]
    items.append(dict(task="openbookqa", choices=[[ctx, " " + t] for t in r["choices"]["text"]], gold=r["choices"]["label"].index(r["answerKey"]), norm=True))
L = "ABCD"
for r in take(load_dataset("cais/mmlu", "all", split="test"), 2000):
    subj = r["subject"].replace("_", " ")
    ctx = f"The following are multiple choice questions (with answers) about {subj}.\n\n{r['question'].strip()}\n" + "".join(f"{L[j]}. {c}\n" for j, c in enumerate(r["choices"])) + "Answer:"
    items.append(dict(task="mmlu", choices=[[ctx, " " + L[j]] for j in range(4)], gold=int(r["answer"]), norm=False))
for cfg in get_dataset_config_names("ceval/ceval-exam"):
    for r in load_dataset("ceval/ceval-exam", cfg, split="val"):
        ctx = f"以下是中国关于{cfg.replace('_', ' ')}考试的单项选择题，请选出其中的正确答案。\n\n{r['question'].strip()}\n" + "".join(f"{l}. {r[l]}\n" for l in L) + "答案："
        items.append(dict(task="ceval", choices=[[ctx, l] for l in L], gold=L.index(r["answer"]), norm=False))
json.dump(items, open(OUT, "w"), ensure_ascii=False)
import collections; print(len(items), dict(collections.Counter(i["task"] for i in items)))
