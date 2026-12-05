"""audit_tok.py OUT.jsonl MODEL_DIR...  (peer-eval pod; 2026-12-05 ~22:10 Dubai). Found on EMO: transformers 5 built its tokenizer
from the tokenizer_class (GPT2Tokenizer) instead of tokenizer.json, so code/whitespace tokenized differently from training (36 vs 30
tokens on a short function). The vLLM venvs used for the peer evals run transformers 5.22 / 5.25. This prints, per model, the token ids
AutoTokenizer gives in THIS python for texts of every kind, plus (if tokenizer.json exists) the ids of the raw tokenizers library."""
import json, os, sys, traceback
out, dirs = sys.argv[1], sys.argv[2:]
TEXTS = ["def add(a, b):\n    \"\"\"Return the sum.\"\"\"\n    return a + b\n\n\nprint(add(2, 3))\n",
         "Question: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether?\nAnswer: 48/2 = 24. 48 + 24 = 72.\n\n",
         "北京是中国的首都，也是一座历史悠久的文化名城。答案：B\n",
         "  multiple   spaces\tand tabs\n\n\nend   ",
         " The capital of France is Paris.",
         "if (x == 1) {\n\treturn [1,2,3];\n}\n// done\n",
         "数学：设 x^2 + 3x - 4 = 0，求 x。$x = 1$ 或 $x=-4$。"]
import transformers
from transformers import AutoTokenizer
rows = []
for d in dirs:
    r = dict(model=os.path.basename(os.path.normpath(d)), tf=transformers.__version__)
    try:
        t = AutoTokenizer.from_pretrained(d, trust_remote_code=True)
        r["cls"] = type(t).__name__
        r["ids"] = [t.encode(x, add_special_tokens=False) for x in TEXTS]
    except Exception as e:
        r["err"] = f"{type(e).__name__}: {str(e)[:200]}"
    tj = os.path.join(d, "tokenizer.json")
    if os.path.exists(tj):
        try:
            from tokenizers import Tokenizer
            T = Tokenizer.from_file(tj)
            r["raw"] = [T.encode(x, add_special_tokens=False).ids for x in TEXTS]
        except Exception as e:
            r["raw_err"] = f"{type(e).__name__}: {str(e)[:200]}"
    rows.append(r); print(r["model"], r.get("cls"), r.get("err", ""), flush=True)
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
