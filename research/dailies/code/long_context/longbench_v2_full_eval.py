"""Full 503-example LongBench-v2 *base-model proxy*, with resume.

Official dataset: https://huggingface.co/datasets/zai-org/LongBench-v2
Method: next-token A/B/C/D likelihood; this is NOT official chat/CoT scoring.
For examples >= 1,048,576 tokens, deterministic head+tail truncation at 1M.
The manifest fixes context, budget, prompt SHA256, domain and order.
Results stream to a local JSONL sidecar and can resume after interruption.
"""
import argparse
import collections
import hashlib
import json
import random
import time
from pathlib import Path

import tiktoken
import torch

from lc_1m_r84_20261102_stream_kv_depths import StreamingKeyframe
import keyframe_train_take5_v4 as K

BUDGETS = (32768, 131072, 1048576)
SAMPLES = (16, 8, 3)
SEED = 20261103


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    assert len(rows) == 503, f"Unexpected LongBench v2 size: {len(rows)}"
    return rows


def prompt(row):
    return (
        row["context"] + "\n\n"
        + "Answer the multiple-choice question using the preceding context. "
        + "Select one letter: A, B, C or D.\n"
        + "Question: " + row["question"] + "\n"
        + "A. " + row["choice_A"] + "\n"
        + "B. " + row["choice_B"] + "\n"
        + "C. " + row["choice_C"] + "\n"
        + "D. " + row["choice_D"] + "\n"
        + "Answer:"
    )


def select_balanced(candidates, count, rng):
    groups = collections.defaultdict(list)
    for r in candidates:
        groups[r["domain"]].append(r)
    for d in groups:
        rng.shuffle(groups[d])
    chosen = []
    while len(chosen) < count:
        avail = [d for d in sorted(groups) if groups[d]]
        if not avail:
            break
        rng.shuffle(avail)
        for d in avail:
            if len(chosen) >= count:
                break
            chosen.append(groups[d].pop())
    return chosen


def prepare(args):
    rows = load_rows(args.dataset)
    enc = tiktoken.get_encoding("cl100k_base")
    metas = []
    t0 = time.time()
    for i, row in enumerate(rows):
        txt = prompt(row)
        n = 1 + len(enc.encode_ordinary(txt))
        m = {"index": i, "id": row["_id"], "domain": row["domain"],
             "sub_domain": row["sub_domain"], "difficulty": row["difficulty"],
             "length_label": row["length"], "tokens": n,
             "sha256": hashlib.sha256(txt.encode()).hexdigest()}
        metas.append(m)
        if (i + 1) % 100 == 0:
            print("LONG_BENCH_TOKENIZED", i + 1, round(time.time()-t0, 1), flush=True)
    rng = random.Random(args.seed)
    selected = []
    lower = 8192
    counts = [int(x) for x in args.counts.split(",")]
    assert len(counts) == len(BUDGETS) and all(x >= 1 for x in counts)
    for budget, n in zip(BUDGETS, counts):
        eligible = [m for m in metas if lower <= m["tokens"] <= budget-1]
        chosen = select_balanced(eligible, n, rng)
        selected.extend([{**m, "budget": budget} for m in chosen])
        print("LONG_BENCH_BIN", budget, "eligible", len(eligible),
              "selected", len(chosen), flush=True)
        lower = budget
    report = {"benchmark": "LongBench-v2", "official_repo": "zai-org/LongBench-v2",
              "protocol": "sampled_exact_full_context_next_label_token_base_model",
              "not_leaderboard_comparable": True, "seed": args.seed,
              "counts_all": collections.Counter(m["domain"] for m in metas),
              "selected": selected, "all_token_counts": [
                  {"index": m["index"], "tokens": m["tokens"]} for m in metas],
              "created_unix": time.time()}
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, "w") as f:
        json.dump(report, f, indent=2)
    print("LONG_BENCH_MANIFEST", args.manifest, "selected", len(selected),
          "time", round(time.time()-t0, 1), flush=True)


def run(args):
    torch.set_grad_enabled(False)
    rows = load_rows(args.dataset)
    manifest = json.load(open(args.manifest))
    enc = tiktoken.get_encoding("cl100k_base")
    labels = "ABCD"
    candidates = [enc.encode_ordinary(" " + c) for c in labels]
    assert all(len(v) == 1 for v in candidates), candidates
    token_ids = [v[0] for v in candidates]
    requested = [int(x) for x in args.budgets.split(",")]
    assert all(x in BUDGETS for x in requested)
    selected = [m for m in manifest["selected"] if m["budget"] in requested]
    selected_ids = {(m["index"], m["sha256"]) for m in selected}
    progress_path = Path(args.out).with_suffix(".jsonl")
    header = {"record_type": "run_header", "checkpoint": args.ckpt,
              "manifest": args.manifest, "theta_global": args.theta_global,
              "yarn_auto": args.yarn_auto, "yarn_factor": args.yarn_factor,
              "yarn_orig": args.yarn_orig, "budgets": requested}
    results = []
    if progress_path.exists():
        with progress_path.open(encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                rec = json.loads(line)
                if line_number == 1:
                    assert rec == header, "Resume header differs: use another --out"
                else:
                    assert (rec["index"], rec["sha256"]) in selected_ids
                    results.append(rec)
        assert len({r["index"] for r in results}) == len(results), "Duplicate progress rows"
        print("LONG_BENCH_RESUMED", len(results), flush=True)
    else:
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        with progress_path.open("w", encoding="utf-8") as f:
            f.write(json.dumps(header) + "\n")
    done = {r["index"] for r in results}
    start = time.time()
    for budget in requested:
        subset = [m for m in selected if m["budget"] == budget
                  and m["index"] not in done]
        if not subset:
            continue
        assert args.yarn_orig > 0
        factor = max(1.0, budget / args.yarn_orig) if args.yarn_auto else args.yarn_factor
        stream = StreamingKeyframe(args.ckpt, budget, args.theta_global, factor,
                                   args.yarn_orig if factor > 1 else 0)
        for m in subset:
            row = rows[m["index"]]
            txt = prompt(row)
            assert hashlib.sha256(txt.encode()).hexdigest() == m["sha256"]
            ids = [K.EOT] + enc.encode_ordinary(txt)
            assert len(ids) == m["tokens"]
            removed = max(0, len(ids) - (budget - 1))
            if removed:
                head = (budget - 1) // 2
                ids = ids[:head] + ids[-(budget - 1 - head):]
            assert len(ids) < budget
            t0 = time.time()
            hidden = stream.prefill(torch.tensor(ids, dtype=torch.long),
                                    args.chunk)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = torch.nn.functional.linear(
                    hidden[:, -1].float(), stream.model.head.weight.float())
            scores = logits[0, token_ids].float()
            prob = scores.softmax(-1).cpu().tolist()
            pred = labels[int(scores.argmax().item())]
            truth = row["answer"].strip().upper()
            assert truth in labels, (m["id"], truth)
            rec = {k: m[k] for k in ("index", "id", "domain", "difficulty",
                                    "length_label", "tokens", "budget", "sha256")}
            rec.update({"truth": truth, "pred": pred, "correct": pred == truth,
                        "choice_probability": [round(x, 6) for x in prob],
                        "elapsed_s": round(time.time()-t0, 2)})
            rec["yarn_factor"] = factor
            rec["tokens_used"] = len(ids)
            rec["truncated_tokens"] = removed
            with progress_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            results.append(rec)
            done.add(rec["index"])
            print("LONG_BENCH_SAMPLE", json.dumps(rec), flush=True)
        del stream
        torch.cuda.empty_cache()
    by_bin = {}
    for budget in requested:
        subset = [r for r in results if r["budget"] == budget]
        if subset:
            by_bin[str(budget)] = {"count": len(subset),
                "correct": sum(r["correct"] for r in subset),
                "accuracy": sum(r["correct"] for r in subset)/len(subset)}
    assert len(results) == len(selected), (len(results), len(selected))
    results.sort(key=lambda r: r["index"])
    out = {"benchmark": "LongBench-v2", "ckpt": args.ckpt,
           "manifest": args.manifest, "sampled": False,
           "not_official_leaderboard_score": True, "method": "single_token_letter",
           "context_truncations": sum(r["truncated_tokens"] > 0 for r in results),
           "truncation_policy": "deterministic_head_tail_1M_cap", "rope_policy": {"yarn_auto": args.yarn_auto, "yarn_factor": args.yarn_factor, "yarn_orig": args.yarn_orig}, "count": len(results),
           "correct": sum(r["correct"] for r in results),
           "by_budget": by_bin, "seconds": round(time.time()-start, 1),
           "results": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("LONG_BENCH_DONE", json.dumps({k:v for k,v in out.items()
          if k!="results"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prepare", "run"))
    p.add_argument("--dataset", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--ckpt")
    p.add_argument("--out")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--counts", default="16,8,3",
                   help="Exact number of full-context examples per 32K, 128K, 1M bin")
    p.add_argument("--budgets", default="32768,131072,1048576")
    p.add_argument("--theta-global", type=float, default=0,
                   help="0 respects each checkpoint\'s own RoPE metadata")
    p.add_argument("--yarn-auto", action="store_true",
                   help="For each context budget, YaRN factor = max(1, budget/orig); never mutate checkpoint.")
    p.add_argument("--yarn-factor", type=float, default=1.0,
                   help="Fixed YaRN factor when --yarn-auto is absent (1 disables YaRN)")
    p.add_argument("--yarn-orig", type=int, default=32768)
    p.add_argument("--chunk", type=int, default=2048)
    a = p.parse_args()
    if a.mode == "prepare":
        prepare(a)
    else:
        assert a.ckpt and a.out
        run(a)
