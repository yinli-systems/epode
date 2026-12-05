"""Sanity check of the pilot code path ON THE POD: a hand-written correct solution for code_a_0011 (quick L1) and a wrong one,
scored with exactly the lm-eval code_eval object the pilot tasks use. Expect pass@1 = 1.0 then 0.0."""
import json, os, sys
os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
sys.path.insert(0, '/opt/flag_eval/pilot_epodebench/lm_tasks/epodebench_pilot')
import utils_code
d = next(json.loads(l) for l in open('/opt/flag_eval/pilot_epodebench/data/code_L1.jsonl') if json.loads(l)['id'] == 'code_a_0011')
good = "    a = data.get('a', [])\n    return [i for i in range(1, len(a) - 1) if a[i] > a[i - 1] and a[i] > a[i + 1]]\n"
bad = "    return []\n"
ref = d['test'] + '\ncheck(solve)'
for name, body in (('good', good), ('bad', bad)):
    preds = utils_code.build_and_log([[body]], [d])
    print(name, utils_code.pass_at_k([ref], preds, k=[1]))
