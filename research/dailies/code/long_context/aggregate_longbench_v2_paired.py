"""Audit a *paired* before/after LongBench-v2 base-model A-D likelihood evaluation.

Accepts final JSON or crash-resilient JSONL samples. Enforces identical
dataset prompt hashes, lengths, labels, truncation and YaRN factors.
With --require-503, refuses to report the complete result unless both
models have exactly all 503 unique questions.
"""
import argparse
import collections
import json
import math
import random
from pathlib import Path


def records(paths):
    out = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            if path.endswith(".jsonl"):
                data = [json.loads(line) for line in f if line.strip()]
                data = [r for r in data if r.get("record_type") != "run_header"]
            else:
                data = json.load(f)["results"]
        for row in data:
            k = row["index"]
            assert k not in out, ("Duplicate index", k, path)
            out[k] = row
    return out


def wilson(successes, n):
    if not n:
        return None
    z = 1.959963984540054
    p = successes / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return [round(mid - half, 6), round(mid + half, 6)]


def exact_mcnemar(gains, losses):
    n = gains + losses
    if n == 0:
        return 1.0
    k = min(gains, losses)
    return min(1.0, 2.0 * sum(math.comb(n, j) for j in range(k + 1)) / (2 ** n))


def boot_paired_delta(pairs, nboot=4000):
    if not pairs:
        return None
    differences = [int(b["correct"]) - int(a["correct"]) for a, b in pairs]
    rng = random.Random(20261103)
    n = len(differences)
    sims = sorted(100 * sum(differences[rng.randrange(n)] for _ in range(n)) / n
                  for _ in range(nboot))
    return [round(sims[int(.025 * (nboot - 1))], 3),
            round(sims[int(.975 * (nboot - 1))], 3)]


def summarize(pairs):
    n = len(pairs)
    old = sum(bool(a["correct"]) for a, _ in pairs)
    new = sum(bool(b["correct"]) for _, b in pairs)
    gains = sum(not a["correct"] and b["correct"] for a, b in pairs)
    losses = sum(a["correct"] and not b["correct"] for a, b in pairs)
    sec_old = sum(float(a.get("elapsed_s", 0)) for a, _ in pairs)
    sec_new = sum(float(b.get("elapsed_s", 0)) for _, b in pairs)
    return {
        "n": n, "baseline_correct": old, "after_correct": new,
        "baseline_accuracy": round(old / n, 6) if n else None,
        "after_accuracy": round(new / n, 6) if n else None,
        "baseline_wilson95": wilson(old, n),
        "after_wilson95": wilson(new, n),
        "delta_percentage_points": round(100 * (new - old) / n, 3) if n else None,
        "paired_bootstrap_delta_pp_95": boot_paired_delta(pairs),
        "gains": gains, "losses": losses,
        "mcnemar_exact_two_sided_p": round(exact_mcnemar(gains, losses), 6),
        "sum_inference_s_baseline": round(sec_old, 1),
        "sum_inference_s_after": round(sec_new, 1)
    }


def analyze(old, new, require_503):
    assert set(old) == set(new) or not require_503, (
        "Matched inputs must cover the same 503 indexes")
    indices = sorted(set(old) & set(new))
    if require_503:
        assert len(indices) == 503, ("Incomplete paired experiment", len(indices))
    pairs = []
    for i in indices:
        a, b = old[i], new[i]
        for field in ("index", "id", "sha256", "truth", "tokens", "budget",
                      "tokens_used", "truncated_tokens", "yarn_factor"):
            assert a[field] == b[field], ("Mismatch", i, field, a[field], b[field])
        pairs.append((a, b))
    buckets = collections.defaultdict(list)
    domains = collections.defaultdict(list)
    difficulties = collections.defaultdict(list)
    for pair in pairs:
        a = pair[0]
        buckets[str(a["budget"])].append(pair)
        domains[a["domain"]].append(pair)
        difficulties[a["difficulty"]].append(pair)
    exact = [pair for pair in pairs if pair[0]["truncated_tokens"] == 0]
    truncated = [pair for pair in pairs if pair[0]["truncated_tokens"] > 0]
    return {
        "benchmark": "LongBench-v2", "scoring": "base_model_next_token_A_D_not_official",
        "input_policy": "full_until_1M_else_deterministic_head_tail",
        "require_503": require_503,
        "baseline_covered": len(old), "after_covered": len(new),
        "paired_covered": len(pairs),
        "total": summarize(pairs),
        "full_context_only": summarize(exact),
        "truncated_1M_only": summarize(truncated),
        "by_budget": {k: summarize(v) for k, v in sorted(buckets.items())},
        "by_domain": {k: summarize(v) for k, v in sorted(domains.items())},
        "by_difficulty": {k: summarize(v) for k, v in sorted(difficulties.items())},
        "discordant_indexes": {
            "gain": [a["index"] for a, b in pairs if not a["correct"] and b["correct"]],
            "loss": [a["index"] for a, b in pairs if a["correct"] and not b["correct"]],
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", nargs="+", required=True, help="JSONL/JSON shard paths")
    p.add_argument("--after", nargs="+", required=True, help="JSONL/JSON shard paths")
    p.add_argument("--out", required=True)
    p.add_argument("--require-503", action="store_true")
    args = p.parse_args()
    report = analyze(records(args.baseline), records(args.after), args.require_503)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("paired_covered", "total",
                                            "full_context_only", "truncated_1M_only")}, indent=2))


if __name__ == "__main__":
    main()
