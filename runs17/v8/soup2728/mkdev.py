# Dev-split copies of lm-eval tasks, for choosing between model edits without looking at any reported test split:
#   arc_challenge_dev / arc_easy_dev / openbookqa_dev / sciq_dev : the validation splits (299 / 570 / 500 / 1,000), 0-shot
#   mmlu_dev_<subject> (57): MMLU validation (1,531 q), 5-shot from the dev split, as lm-eval's mmlu
# Each is lm-eval's own config with test_split set to the validation split, renamed, tags and groups dropped.
# HellaSwag, PIQA, WinoGrande and BoolQ are not copied: the scores we report for them already use their validation split.
# Positive control (CPU, before any score is used): per task, the new task's eval docs equal the original task's validation
# docs and differ from its test docs; doc_to_text / doc_to_choice / doc_to_target and the description are identical on
# the first 5 docs; for MMLU the few-shot docs are identical. Prints DEV_CTL_OK only if every check passes.
# usage: mkdev.py <out_dir>
import glob, os, sys
import yaml, lm_eval
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
T = os.path.join(os.path.dirname(lm_eval.__file__), 'tasks')
load = lambda p: yaml.safe_load(open(p))
dump = lambda c, p: yaml.safe_dump(c, open(p, 'w'), sort_keys=False, allow_unicode=True, width=10 ** 6)
pairs = []
for src, orig in ((f'{T}/arc/arc_easy.yaml', 'arc_easy'), (f'{T}/arc/arc_challenge.yaml', 'arc_challenge'),
                  (f'{T}/openbookqa/openbookqa.yaml', 'openbookqa'), (f'{T}/sciq/sciq.yaml', 'sciq')):
    c = load(src)
    if 'include' in c:
        base = load(os.path.join(os.path.dirname(src), c.pop('include'))); base.update(c); c = base
    assert c['task'] == orig and c.get('validation_split') and c.get('test_split'), src
    for k in ('tag', 'group'): c.pop(k, None)
    c['task'] = orig + '_dev'; c['test_split'] = c['validation_split']
    dump(c, f'{OUT}/{orig}_dev.yaml'); pairs.append((orig, orig + '_dev'))
M = f'{T}/mmlu/default'
tmpl = load(f'{M}/_default_template_yaml'); assert tmpl['test_split'] == 'test' and tmpl['fewshot_split'] == 'dev'
for p in sorted(glob.glob(f'{M}/mmlu_*.yaml')):
    c = load(p)
    if 'dataset_name' not in c: continue                                  # group files
    assert c.pop('include') == '_default_template_yaml', p
    for k in ('tag', 'group'): c.pop(k, None)
    full = dict(tmpl); full.update(c); orig = c['task']
    full['task'] = orig.replace('mmlu_', 'mmlu_dev_', 1); full['test_split'] = 'validation'
    full.pop('task_alias', None)
    dump(full, f'{OUT}/{full["task"]}.yaml'); pairs.append((orig, full['task']))
assert sum(n.startswith('mmlu_dev_') for _, n in pairs) == 57, len(pairs)

from lm_eval.tasks import TaskManager, get_task_dict
tm = TaskManager(include_path=OUT)
counts, bad = {}, []
for orig, new in pairs:
    d = get_task_dict([orig, new], tm)
    to, tn = d[orig], d[new]
    vd = to.validation_docs()                       # lm-eval's mmlu config names no validation split: read it from the dataset
    vo = list(vd) if vd is not None else list(to.dataset['validation'])
    en, te = list(tn.eval_docs), list(to.test_docs())
    ok = len(vo) == len(en) and vo[:50] == en[:50] and (len(te) != len(en) or te[:5] != en[:5])
    for doc in en[:5]:
        ok &= to.doc_to_text(doc) == tn.doc_to_text(doc) and to.doc_to_choice(doc) == tn.doc_to_choice(doc) \
              and to.doc_to_target(doc) == tn.doc_to_target(doc)
    ok &= (to.config.description or '') == (tn.config.description or '')
    if new.startswith('mmlu_dev_'):
        ok &= list(to.fewshot_docs())[:5] == list(tn.fewshot_docs())[:5]
    counts[new] = len(en)
    if not ok: bad.append(new)
mm = sum(v for k, v in counts.items() if k.startswith('mmlu_dev_'))
print('DEV_COUNTS', {k: v for k, v in counts.items() if not k.startswith('mmlu_dev_')}, 'mmlu_dev', mm, flush=True)
print('DEV_CTL_OK' if not bad else f'DEV_CTL_FAIL {bad}', flush=True)
