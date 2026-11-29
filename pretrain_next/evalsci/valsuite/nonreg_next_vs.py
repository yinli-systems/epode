"""No-regression check.
usage: nonreg.py NEW REF [REF ...]   (names under /opt/saga_loop/eval/<name>/summary.json; for base evals pass base_<name>)
Each metric present in NEW is compared with the BEST value among the references that have it (max for higher-is-better,
min for lower-is-better). A metric regresses when it is worse than that by more than its noise tolerance. Long-context metrics
(niah_*, mdqa_*) are skipped on the short-context main line. Prints one line per regression and a final verdict line:
'NONREG OK n_checked' or 'NONREG REGRESS n_bad: metric(new vs ref) ...'. Exit code 0 = OK, 1 = regression."""
import json, os, sys
# pretrain_next: eval root and long-context switch are configurable; the flagship trains 8-16k in pretraining, so
# NONREG_LONG=1 also gates niah_* / mdqa_* (tolerance 3.0); bpb_* (held-out bits per byte) and he_bare_pass (share of
# HumanEval completions that are a bare `pass`, the old K1 failure) are lower-is-better.
ROOT = os.environ.get('NONREG_ROOT', '/opt/saga_loop/eval')
LONG = os.environ.get('NONREG_LONG') == '1'
LOWER = {'signoff', 'endq', 'abrupt', 'template', 'rep4', 'loop', 'trunc', 'copy_prev', 'opener', 'stress_loop', 'stress_loop_mt',
         'stress_trunc', 'he_pass_only', 'he_bare_pass'}
SKIP = (() if LONG else ('niah', 'mdqa', 'vs_pos_nll_8192', 'vs_pos_nll_16384', 'vs_bpb_books_en_b16k')) + ('judge_n', 'seconds', 'mc_err', 'gen_err')


# evalsci/valsuite: vs_* metrics from score_valsuite.py (its <out>.summary.json can be merged into summary.json). Directions
# and floors come from gate_valsuite.RULES (single source of truth). Without item-level files this gate uses the floors only;
# gate_valsuite.py NEW.json REF.json is stricter (paired bootstrap: tol = max(floor, 2 x paired SE)).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.environ.get('VALSUITE_DIR', '/opt/pretrain_next/evalsci/valsuite'))
try:
    import gate_valsuite as _VS
except Exception:                                              # valsuite not deployed: vs_* keys are skipped, nothing else changes
    _VS = None


def lower(k):
    if k.startswith('vs_') and _VS is not None:
        return not _VS.rule(k)[0]
    return k in LOWER or k.startswith('bpb')


def tol(k):
    if k.startswith('vs_') and _VS is not None:
        return _VS.rule(k)[1]                    # score_valsuite reports accuracies as fractions: floor 0.01 = 1 point
    if k.startswith('bpb'): return 0.003
    if k.startswith(('niah', 'mdqa')): return 3.0
    if k.startswith('fr_'): return 3.5        # frontier sets are small (30-500 items): ~1 binomial stderr
    if k.startswith('mcx_'): return 2.0       # extra MC sets, 100-4000 items
    if k.startswith('gx_'): return 1.5        # BBH / DROP / TriviaQA / NQ / GSM-Symbolic
    if k in LOWER: return 0.5 if not k.startswith('stress') else 1.0
    if k.startswith(('j_', 'j3_')): return 0.3
    if k in ('judge', 'judge3'): return 0.15
    if k.startswith(('humaneval', 'mbpp')): return 2.0
    if k.startswith('gsm8k') or k in ('minerva_math', 'math500'): return 1.5
    if k.startswith('sem_'): return 1.5
    if k in ('avg8', 'mmlu', 'cmmlu', 'ceval-valid'): return 0.3
    if k == 'mmlu_pro': return 0.5
    return 1.0                                   # single avg8 tasks, IFEval, others


def load(n):
    try: return json.load(open(n if n.endswith('.json') else f'{ROOT}/{n}/summary.json'))
    except Exception: return None


new, refs = load(sys.argv[1]), [r for r in (load(n) for n in sys.argv[2:]) if r]
if new is None or not refs:
    print('NONREG MISSING', sys.argv[1:]); sys.exit(2)
bad, checked = [], 0
for k, v in new.items():
    if not isinstance(v, (int, float)) or k.startswith(SKIP): continue
    vals = [r[k] for r in refs if isinstance(r.get(k), (int, float))]
    if not vals: continue
    checked += 1
    ref = min(vals) if lower(k) else max(vals)
    worse = (v - ref) if lower(k) else (ref - v)
    if worse > tol(k):
        bad.append(f'{k}({v:.2f} vs {ref:.2f})'); print('REGRESS', k, round(v, 2), 'ref', round(ref, 2), 'tol', tol(k))
print(f'NONREG OK {checked}' if not bad else f'NONREG REGRESS {len(bad)}: ' + ' '.join(bad))
sys.exit(0 if not bad else 1)
