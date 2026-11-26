"""Post-verification of the if_follow samples from distill_gen2_en.py (2026-11-26): every IFEval-style constraint of the prompt is
checked with the lm_eval IFEval instruction checkers (same logic as r14_if.py ok()); only samples that pass all of them are kept.
Run with /opt/vllm-venv/bin/python (the venv that has lm_eval). Other tasks in IN are copied through unchanged.
usage: verify_if.py IN OUT      prints VERIFY_IF total=.. kept=.. by_instruction={..}"""
import ast, json, sys
from collections import Counter
from lm_eval.tasks.ifeval import instructions_registry as IR
IN, OUT = sys.argv[1], sys.argv[2]
lit = lambda v: ast.literal_eval(v) if isinstance(v, str) else v   # prepared files store lists as Python reprs


def ok(r, t, fails):
    for iid, kw in zip(lit(r['instruction_id_list']), lit(r['kwargs'])):
        inst = IR.INSTRUCTION_DICT[iid](iid); inst.build_description(**{k: v for k, v in (kw or {}).items() if v is not None})
        a = inst.get_instruction_args()
        if a and 'prompt' in a: inst.build_description(prompt=r['prompt'])
        if not (t.strip() and inst.check_following(t)): fails[iid] += 1; return False
    return True


n = k = 0; fails = Counter()
with open(OUT, 'w') as fo:
    for l in open(IN):
        r = json.loads(l)
        if r.get('task') != 'if_follow': fo.write(l); continue
        n += 1
        if ok(r, r['response'], fails): fo.write(l); k += 1
print('VERIFY_IF', json.dumps(dict(total=n, kept=k, kept_pct=round(100 * k / max(1, n), 1), top_failures=dict(fails.most_common(12)))), flush=True)
