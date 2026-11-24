import json, glob, os
rows = []
for d in sorted(glob.glob('/opt/saga_loop/cmp/*')):
    n = os.path.basename(d); r = {'model': n}
    for f in glob.glob(f'{d}/core/*/results_*.json'):
        x = json.load(open(f))['results']
        g = lambda t, k: round(100 * x[t][k], 1) if t in x and k in x[t] else None
        r.update(mmlu=g('mmlu', 'acc,none'), arc_c=g('arc_challenge', 'acc_norm,none'), hellaswag=g('hellaswag', 'acc_norm,none'), gsm8k=g('gsm8k_cot', 'exact_match,strict-match'), gsm8k_flex=g('gsm8k_cot', 'exact_match,flexible-extract'))
    for f in glob.glob(f'{d}/ifeval/*/results_*.json'):
        x = json.load(open(f))['results']['ifeval']; r.update(ifeval_ps=round(100 * x['prompt_level_strict_acc,none'], 1))
    if os.path.exists(f'{d}/niah.json'):
        s = json.load(open(f'{d}/niah.json'))['summary']; r.update({k: v for k, v in s.items() if k.endswith('mean') or '16k' in k or '31k' in k})
    if os.path.exists(f'{d}/rep.json'):
        p = json.load(open(f'{d}/rep.json')); r.update(loop=p['loop_pct'], copy_prev=p['copy_prev_pct'], template=p.get('template_conv_pct'))
    for j in ('judge2', 'judge3'):
        f = f'/opt/chat17/chat_eval/{j}_cmp_{n}.json'
        if os.path.exists(f): r[j] = json.load(open(f))['all']
    rows.append(r)
json.dump(rows, open('/opt/saga_loop/cmp/summary.json', 'w'), indent=1)
for r in rows: print(json.dumps(r, ensure_ascii=False))
