#!/bin/bash
# deploy_cmmlu_cloze.sh: make CMMLU cloze 5-shot a standard
# unit of every step eval. Backs up task_sizes.json / make_units.py / summarize_step.py (.bak_20261204, the pushed new scripts are already in place
# as *.new), generates the 67 cmmlu_cloze tasks into lm_tasks/cmmlu_cloze, adds group + sizes (copied from cmmlu) to task_sizes.json.
set -eu; D=/opt/flag_eval; cd $D
for f in task_sizes.json make_units.py summarize_step.py; do [ -e $f.bak_20261204 ] || cp -p $f $f.bak_20261204; done
mv make_units.py.new make_units.py; mv summarize_step.py.new summarize_step.py
HF_HOME=/opt/hf_home /opt/omni-tide-20261102/.venv/bin/python make_cmmlu_cloze.py $D/lm_tasks/cmmlu_cloze
/opt/omni-tide-20261102/.venv/bin/python - <<'PY'
import json, glob, os
p = '/opt/flag_eval/task_sizes.json'; S = json.load(open(p)); g, s = S['groups'], S['sizes']
leaves = ['cmmlu_cloze_' + x[len('cmmlu_'):] for x in g['cmmlu']]
have = sorted(os.path.basename(f)[:-5] for f in glob.glob('/opt/flag_eval/lm_tasks/cmmlu_cloze/cmmlu_cloze_*.yaml'))
assert sorted(leaves) == have, (len(leaves), len(have))
g['cmmlu_cloze'] = leaves
for x, y in zip(g['cmmlu'], leaves): s[y] = s[x]
json.dump(S, open(p + '.tmp', 'w')); os.replace(p + '.tmp', p)
print('task_sizes: cmmlu_cloze', len(leaves), 'leaves', sum(s[y] for y in leaves), 'docs')
PY
echo DEPLOY_OK
