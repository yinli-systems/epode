import json, glob, os, sys
N = sys.argv[1]; O = f'/opt/saga_loop/eval/{N}'
def J(p):
    try: return json.load(open(p))
    except Exception: return None
r = {}
m = J(f'{O}/mc.json')
if m: r.update(avg8=m.get('avg8'), mmlu=(m['mmlu']['acc'] if isinstance(m.get('mmlu'), dict) else m.get('mmlu')),
               mmlu_pro=(m['leaderboard_mmlu_pro']['acc'] if isinstance(m.get('leaderboard_mmlu_pro'), dict) else m.get('leaderboard_mmlu_pro')))
g = J(f'{O}/genA/summary.json') or {}
for k, v in g.items():
    for t, mm in v.items():
        for mk, mv in mm.items():
            if 'stderr' not in mk and ('exact_match' in mk or 'pass@1' in mk or 'pass_at_1' in mk):
                r[f'{t}:{mk.split(",")[0]}:{mk.split(",")[1] if "," in mk else ""}'[:40]] = round(100 * mv, 2)
for f in glob.glob(f'{O}/ifeval/*/results_*.json'):
    x = J(f)['results']['ifeval']; r['if_ps'] = round(100 * x['prompt_level_strict_acc,none'], 1); r['if_il'] = round(100 * x['inst_level_loose_acc,none'], 1)
n = J(f'{O}/niah.json')
if n: r.update({k: v for k, v in n['summary'].items() if k.endswith('mean') or '32k' in k or '16k' in k})
p = J(f'{O}/rep_ft.json') or J(f'{O}/rep.json')
if p: r.update(signoff=p.get('signoff_pct'), endq=p.get('ends_question_pct'), abrupt=p.get('abrupt_pct'), template=p.get('template_conv_pct'), rep4=p['rep4_pct'], loop=p['loop_pct'], trunc=p['trunc_pct'], copy_prev=p['copy_prev_pct'], opener=p['top_opener_pct'])
s = J(f'/opt/chat17/chat_eval/judge2_{N}_ft.json') or J(f'/opt/chat17/chat_eval/judge2_{N}.json')
if s: r.update(judge=s['all'], judge_n=s['n'], **{'j_' + k: v['mean'] for k, v in s['suites'].items()})
s3 = J(f'/opt/chat17/chat_eval/judge3_{N}_ft.json') or J(f'/opt/chat17/chat_eval/judge3_{N}.json')
if s3: r.update(judge3=s3['all'], **{'j3_' + k: v['mean'] for k, v in s3['suites'].items()})
ls_ = J(f'{O}/loopstress.json')
if ls_:
    ch = [ls_[k] for k in ('empathy_zh', 'zh_chat', 'empathy_en') if k in ls_]
    r.update(stress_loop=round(sum(c['loop_pct'] * c['n'] for c in ch) / max(1, sum(c['n'] for c in ch)), 2), stress_loop_mt=ls_.get('mt_bench', {}).get('loop_pct'), stress_trunc=ls_['all']['trunc_pct'])
sm = J(f'{O}/sem.json')
if sm: r.update({'sem_' + k if not k.startswith('sem') else k: v for k, v in sm['summary'].items()})
for f in glob.glob(f'{O}/zhk/*/results_*.json'):
    x = J(f)['results']
    for t in ('cmmlu', 'ceval-valid'):
        if t in x: r[t] = round(100 * x[t].get('acc,none', x[t].get('acc_norm,none', 0)), 2)
m5 = J(f'{O}/math500.json')
if m5: r['math500'] = m5['math500']
json.dump(r, open(f'{O}/summary.json', 'w'), indent=1)
print(f'| {N} | ' + json.dumps(r, ensure_ascii=False))
