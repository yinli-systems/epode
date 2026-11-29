"""Data access for predictor v2: the v1 record tables (read-only, imported from bench_gain_predictor) + the new records.

Nothing in bench_gain_predictor/ is modified: its bgp package is imported read-only and given an explicit list of record files.
"""
import glob, math, os, sys
import numpy as np
import pandas as pd

BGP = '/path/to/Epode-Saga7B/bench_gain_predictor'
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BGP)
from bgp import data as D, metrics as M  # noqa: E402

OLD = sorted(glob.glob(f'{BGP}/records/*.jsonl'))
NEW = sorted(glob.glob(f'{H}/records_new/*.jsonl'))

# Items per benchmark in the harness that produced the number (for sampling noise). Sources: ev2 score.json "n" fields,
# lm-eval task sizes, eval18/fast_mc docs. avg8 = mean of 8 tasks (~21k items in total, mean of per-task SEs ~ /sqrt(8)).
N_ITEMS = {'mmlu': 14042, 'mmlu_pro': 12032, 'cmmlu': 11582, 'ceval': 1346, 'gsm8k': 1319, 'gsm8k_chat': 1319, 'math': 5000, 'math500': 500,
           'humaneval': 164, 'humaneval_plus': 164, 'mbpp': 500, 'mbpp_plus': 378, 'ifeval_ps': 541, 'ifeval_il': 834, 'stop_rate': 300,
           'loop_pct': 541, 'trunc': 541, 'mtc': 240, 'multiif': 1350, 'hellaswag': 10042, 'arc_c': 1172, 'arc_e': 2376, 'piqa': 1838,
           'winogrande': 1267, 'boolq': 3270, 'openbookqa': 500, 'sciq': 1000, 'avg8': 21465}
# measured same-weights / re-seed spread where we have it (v1 README section 5, RESULTS_saga7b_1128.md)
MEASURED_SD = {'ifeval_ps': 0.9, 'mt_bench': 0.27, 'judge': 0.17}


def records(include_new=True):
    return D.load_records(OLD + (NEW if include_new else []))


def rows(recs):
    df = D.add_rules(D.build_rows(recs)).reset_index(drop=True)
    return df


def base_metric(m):
    return m[4:] if m.startswith('ev2_') else m


def se_delta(metric, ref, rho=0.0):
    """Standard error (points) of the difference of two scores of the same benchmark, binomial, item-level correlation rho
    between the two models' item outcomes (0 = independent; fine-tuned children of one parent are strongly correlated)."""
    b = base_metric(metric); n = N_ITEMS.get(b)
    if n is None or ref is None or not (0 <= ref <= 100):
        return np.nan
    p = min(max(ref / 100.0, 0.01), 0.99)
    se1 = 100 * math.sqrt(p * (1 - p) / n)
    return se1 * math.sqrt(2 * (1 - rho))
