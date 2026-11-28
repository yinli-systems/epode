"""Metric registry: canonical name -> group, direction, nonreg tolerance.

Tolerances follow /opt/saga_loop/code/nonreg.py (copy in raw/podM/opt/saga_loop/code/nonreg.py) wherever that file defines
one. Metrics nonreg.py does not know (ev2 small-model metrics, BPB, MT-Bench on the Qwen3.8 judge) get the closest nonreg rule
and the choice is written in TOL_NOTE so the README can list it.
"""
import re

# lower-is-better metrics (nonreg.LOWER plus our extra names)
LOWER = {'signoff', 'endq', 'abrupt', 'template', 'rep4', 'loop', 'trunc', 'copy_prev', 'opener', 'stress_loop', 'stress_loop_mt',
         'stress_trunc', 'he_pass_only', 'loop_pct', 'ifeval_rep', 'fact_wrong', 'rep', 'repetition', 'rep_rate', 'cap_rate', 'bpb', 'refusal', 'over_refusal',
         'median_len', 'mean_len', 'loss', 'val_loss'}

AVG8_TASKS = ('hellaswag', 'arc_c', 'arc_e', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq', 'copa',
              'truthfulqa')


def nonreg_tol(k):
    """Exact copy of nonreg.tol() (2026-11-25)."""
    if k.startswith('fr_'): return 3.5
    if k.startswith('mcx_'): return 2.0
    if k.startswith('gx_'): return 1.5
    if k in LOWER: return 0.5 if not k.startswith('stress') else 1.0
    if k.startswith(('j_', 'j3_')): return 0.3
    if k in ('judge', 'judge3'): return 0.15
    if k.startswith(('humaneval', 'mbpp')): return 2.0
    if k.startswith('gsm8k') or k in ('minerva_math', 'math500'): return 1.5
    if k.startswith('sem_'): return 1.5
    if k in ('avg8', 'mmlu', 'cmmlu', 'ceval-valid'): return 0.3
    if k == 'mmlu_pro': return 0.5
    return 1.0


TOL_OVERRIDE = {  # metrics nonreg.py has no rule for, or where its key name differs
    'ceval': (0.3, 'nonreg key ceval-valid'),
    'mt_bench': (0.3, 'treated like j_mt_bench (nonreg j_* = 0.3); measured seed spread on DPO v3m is 2.77-3.31, so this is below noise'),
    'math': (1.5, 'Minerva MATH 4-shot, same as minerva_math'),
    'bpb': (0.005, 'not in nonreg; 0.005 bits/byte ~ run-to-run noise of the BPB harness'),
    'niah_mean': (5.0, 'nonreg skips niah; 5 points = 1 needle of 20'),
    'mdqa_mean': (5.0, 'nonreg skips mdqa; 5 points'),
    'loop_pct': (0.5, 'nonreg loop rule (percent of IFEval replies that loop)'),
    'trunc': (0.5, 'nonreg trunc rule (percent at length cap)'),
    'stop_rate': (1.0, 'nonreg default rule (1.0) for a higher-is-better rate; ev2 uses 300 prompts'),
    'p0_wildbench_mean': (0.3, 'judge 1-10 scale, like j_*'), 'p0_wildbench': (5.0, 'WildBench -100..100 reward scale'),
    'p0_multichallenge': (3.5, 'small local-judge set, like fr_*'), 'p0_arenahard': (3.5, 'small local-judge set'),
    'p0_alpacaeval_lc': (3.5, 'small local-judge set'), 'p0_simpleqa_correct': (1.0, 'nonreg default'),
    'p0_followbench_en': (3.5, 'small set'), 'p0_followbench_zh': (3.5, 'small set'),
    'he_pass_only': (2.0, 'count of bare-pass answers of 164 (nonreg LOWER uses 0.5; 2 answers is more realistic)'),
    'median_len': (None, 'not gated'),
    'judge_n_seeds': (None, 'bookkeeping'),
    'loop_n': (None, 'raw count; use loop_pct'),
}


def tol(k):
    if k in TOL_OVERRIDE: return TOL_OVERRIDE[k][0]
    if k.startswith('ev2_'):  # small-model ev2 suite: percent metrics; reuse nonreg rules on the stripped name
        return tol(k[4:])
    return nonreg_tol(k)


def higher_better(k):
    b = k[4:] if k.startswith('ev2_') else k
    if b in LOWER: return False
    if re.search(r'(^|_)(loop|rep|trunc|cap|refus|bpb|len|loss)($|_)', b): return False
    return True


GROUPS = [  # (group, regex on canonical name) - first match wins
    ('stop', r'(stop|trunc|cap_rate|natural)'),
    ('repeat', r'(loop|rep4|^rep|repet|copy_prev|stress|template|ifeval_rep)'),
    ('ifeval', r'(ifeval|^if_|ifheld|mif|_ife$|ife_|instr)'),
    ('multiturn', r'(^mtc|multiif)'),
    ('knowledge', r'simpleqa'),
    ('ifeval', r'followbench'),
    ('chat_judge', r'(mt_bench|judge|^j_|^j3_|chat_open|arena|wildbench|alpaca|multichallenge)'),
    ('code', r'(humaneval|mbpp|lcb|code|he_)'),
    ('math_chat', r'gsm8k_chat'),
    ('math', r'(gsm|math|aime|minerva)'),
    ('zh_knowledge', r'(cmmlu|ceval|c-eval)'),
    ('knowledge', r'(mmlu|gpqa|triviaqa|nq|knowledge|fact|superg)'),
    ('commonsense', r'(avg8|hellaswag|arc|piqa|wino|boolq|openbook|sciq|copa|truthful|bbh|sem_)'),
    ('longctx', r'(niah|mdqa|ruler|long)'),
    ('lm', r'(bpb|ppl|loss)'),
]


def group(k):
    b = k[4:] if k.startswith('ev2_') else k
    for g, rx in GROUPS:
        if re.search(rx, b): return g
    return 'other'


# metrics that are modelled (gated metrics; sub-scores such as per-type MTC or per-turn Multi-IF stay in the records only)
MODELLED = {'avg8', 'mmlu', 'mmlu_pro', 'cmmlu', 'ceval', 'gsm8k', 'gsm8k_chat', 'math', 'math500', 'humaneval', 'humaneval_plus',
            'mbpp', 'mbpp_plus', 'ifeval_ps', 'ifeval_il', 'mt_bench', 'judge', 'judge3', 'j_mt_bench', 'stop_rate', 'trunc', 'loop_pct',
            'rep4', 'template', 'stress_loop', 'niah_mean', 'mdqa_mean', 'he_pass_only', 'hellaswag', 'arc_c', 'arc_e', 'piqa',
            'winogrande', 'boolq', 'openbookqa', 'sciq', 'mtc', 'multiif', 'ifeval_stop', 'ifeval_loop', 'ifheld_held_out', 'sem_all',
            'p0_multichallenge', 'p0_wildbench_mean', 'p0_arenahard', 'p0_alpacaeval_lc', 'p0_simpleqa_correct', 'p0_followbench_en',
            'p0_followbench_zh', 'fact_correct', 'ifeval_rep'}
MODELLED_PREFIX = ('bpb',)


def modelled(k):
    return k in MODELLED or k.startswith(MODELLED_PREFIX)


# headline benchmarks shown in the CLI table (others are still modelled)
HEADLINE = ['avg8', 'mmlu', 'mmlu_pro', 'cmmlu', 'ceval', 'gsm8k', 'gsm8k_chat', 'math', 'humaneval', 'humaneval_plus', 'mbpp',
            'mbpp_plus', 'ifeval_ps', 'ifeval_il', 'mtc', 'multiif', 'mt_bench', 'judge', 'p0_wildbench_mean', 'stop_rate', 'trunc',
            'loop_pct', 'rep4', 'he_pass_only', 'bpb', 'niah_mean']
