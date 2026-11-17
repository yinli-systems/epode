"""One summary row (JSON) from the per-queue lm-eval outputs of suite_small.sh. Metric choices as the 7B suite / bench26.
Sharded queues (<queue>_s<i>, fulleval_small.py --shard) are merged from their per-item samples: the micro mean of each
item's acc, which is lm-eval's own aggregate for MMLU (groups weighted by size) and for single tasks."""
import glob, json, os, re, sys
n, o = sys.argv[1:3]; r = {}
SHARD_TASK = {'mmlu': 'mmlu', 'pro': 'leaderboard_mmlu_pro'}
shards = {}
for k in sorted(os.listdir(o)):
    p = f'{o}/{k}/summary.json'
    m = re.match(r'^(\w+?)_s\d+$', k)
    if m and m.group(1) in SHARD_TASK:
        shards.setdefault(m.group(1), []).append(f'{o}/{k}'); continue
    if os.path.exists(p):
        for v in json.load(open(p)).values(): r.update(v)
for q, dirs in shards.items():
    if not all(os.path.exists(d + '/summary.json') for d in dirs): continue
    accs = [json.loads(l)['acc'] for d in dirs for f in glob.glob(d + '/*.samples.jsonl') for l in open(f)]
    r[SHARD_TASK[q]] = {'acc,none': sum(accs) / len(accs), 'n_items': len(accs), 'shards': len(dirs)}
A8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
pick = lambda t: r[t]['acc,none'] if t in ('winogrande', 'boolq') else r[t].get('acc_norm,none', r[t].get('acc,none'))
row = dict(name=n)
row.update({t: round(100 * pick(t), 2) for t in A8 if t in r})
if all(t in row for t in A8): row['avg8'] = round(sum(row[t] for t in A8) / 8, 2)
def first(t, *keys):
    for k in keys:
        if t in r and k in r[t]: return round(100 * r[t][k], 2)
for name, t, keys in (('mmlu_5shot', 'mmlu', ('acc,none',)), ('mmlu_pro_5shot', 'leaderboard_mmlu_pro', ('acc,none',)),
                      ('gsm8k_8shot_cot', 'gsm8k_cot', ('exact_match,strict-match',)),
                      ('humaneval', 'humaneval', ('pass@1,create_test',)), ('humaneval_plus', 'humaneval_plus', ('pass@1,create_test',)),
                      ('mbpp', 'mbpp', ('pass_at_1,none', 'pass@1,none')), ('mbpp_plus', 'mbpp_plus', ('pass_at_1,none', 'pass@1,none')),
                      ('bbh_3shot_cot', 'bbh_cot_fewshot', ('exact_match,get-answer',)),
                      ('math_4shot', 'minerva_math', ('math_verify,none', 'exact_match,none', 'exact_match,flexible-extract')),
                      ('ceval_5shot', 'ceval-valid', ('acc,none',)), ('cmmlu_5shot', 'cmmlu', ('acc,none',))):
    v = first(t, *keys)
    if v is not None: row[name] = v
print(json.dumps(row))
