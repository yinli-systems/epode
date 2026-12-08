#!/usr/bin/env python3
"""Build records/pretrain.jsonl: pre-training / mid-training / CPT / soup records for Epode Saga 7B (+ Note / Verse /
Canto bases and the Saga 2B dense distill). Every number is read from a local file (reports, pulled pod copies,
meta_extract of records_20261128/saga_meta_20261128.tgz) or typed from a cited report line. Unknown -> null.
Run: python3 -I build_pretrain.py   (writes pretrain.jsonl next to this file)
"""
import glob, json, os, re

H = '$HOME/Desktop/Epode-Saga7B'
REP = f'{H}/v12/reports'
RAW = f'{H}/bench_gain_predictor/raw'
PX = f'{RAW}/podM_pretrain_extra'
META = f'{RAW}/meta_extract/opt/keyframe-v12-20261106'
OUT = f'{H}/bench_gain_predictor/records/pretrain.jsonl'
TPS = 1048576  # tokens per step per worker

# ----------------------------------------------------------------------------------------------- mix parsing
def parse_env(path, var='KF_MIX'):
    t = open(path).read()
    t = t.replace('\\\n', '')
    shell = {}
    for m in re.finditer(r'^(?:export\s+)?([A-Z_][A-Z0-9_]*)="([^"]*)"', t, re.M):
        v = m.group(2)
        v = re.sub(r'\$(\w+)', lambda mm: shell.get(mm.group(1), ''), v)
        shell[m.group(1)] = v
    s = shell.get(var)
    if s is None:
        return None
    return parse_mixstr(s)

def parse_mixstr(s):
    d = {}
    for kv in s.replace('\n', ',').split(','):
        kv = kv.strip()
        if '=' not in kv:
            continue
        k, v = kv.split('=', 1)
        try:
            d[k.strip()] = d.get(k.strip(), 0) + float(v)
        except ValueError:
            pass
    tot = sum(d.values())
    return {k: v / tot for k, v in d.items()} if tot else None

ZH = {'zh_edu', 'edu_zh', 'zhwiki20', 'zhexam20', 'zhclue20', 'bench_zh', 'bench_zh_cf', 'mcq_zh_m39'}

def base(n):
    return re.sub(r'(_v7|_v8|_f36)$', '', n)

def cat(n):
    b = base(n)
    if b.startswith('en500'):
        if 'code' in b: return 'code'
        if 'math' in b or 'multistep' in b: return 'math'
        if any(x in b for x in ('logic', 'multihop', 'sem_nli')): return 'reasoning'
        if 'if_follow' in b: return 'if'
        if 'mcq' in b: return 'format'
        return 'knowledge'
    if b in ('zhexam20', 'zhclue20', 'bench_zh', 'bench_zh_cf', 'mcq_zh_m39'): return 'format'
    if b in ('zh_edu', 'edu_zh', 'zhwiki20'): return 'knowledge'
    if (b.startswith(('code', 'crane_code', 'swallow_code', 'stack_edu', 'swe16', 'spec_')) or b in ('b18_lcb', 'bench_mbpp')
            or b == 'code_mbpp_orig_m39'):
        return 'code'
    if (b.startswith(('finemath', 'infimath', 'crane_math', 'swallow_math', 'nccmath', 'megamath', 'mega_math', 'mathsyn',
                      'tiny_math', 'math_reason', 'msol16', 'mathshort19', 'gsmmeta19', 'gsmx19', 'arith19', 'omr_',
                      'b17_gsm8k', 'b17c_gsm8k', 'b17_math', 'b17c_math', 'b17_aqua'))
            or b in ('gsm8k_m39', 'math_m39c', 'tgsm41', 'mc2m41', 'metam41', 'bench_gsm', 'aqua30', 'long30', 'rev30',
                     'rev29', 'dis30', 'dis36', 'var30')):
        return 'math'
    if b.startswith(('gen_reason', 'drill22', 'logic20', 'b17_logic', 'b17_cot')):
        return 'reasoning'
    if b in ('dialog20', 'talk20', 'tulu_sft', 'tulum41', 'flan'):
        return 'chat'
    if b.startswith(('rc_', 'race_m39', 'squad_m39', 'drop_m39', 'cbqa_m39', 'boolq_m39', 'b17_race', 'b17_squad', 'b17_drop',
                     'b17c_drop', 'b17_coqa')):
        return 'reading'
    if (b.startswith(('b17_', 'b17c_', 'b18_', 'tpl_', 'mcq_', 'fc_mmlu', 'sci_mmlu', 'bench_', 'obqa', 'cs15_mc'))
            or b in ('arcx23', 'phys23', 'mmlux23', 'yn30', 'moral30', 'med30', 'ground20', 'para20')):
        return 'format'
    if b.startswith(('dclm', 'cc_top', 'fwedu', 'nemohq', 'stem_crawl', 'life29', 'cs16_webf')):
        return 'web'
    if b.startswith(('wiki', 'sci_pdf', 'pes2o', 'pdf13', 'cosmo', 'faq13', 'tutorial13', 'table13', 'se16', 'textbook19',
                     'medtext19', 'tbr19', 'pg19', 'law29', 'synth_qa', 'dqa_nvagr', 'cs15_', 'sci15_sol')):
        return 'knowledge'
    return 'other'

def feats(mix, tokens=None, extra=None):
    if mix is None:
        f = {}
    else:
        agg = {}
        for k, v in mix.items():
            c = cat(k)
            agg[c] = agg.get(c, 0) + v
        f = {f'dom_{c}': round(agg.get(c, 0.0), 4) for c in ('web', 'knowledge', 'code', 'math', 'reasoning', 'chat', 'if', 'format', 'reading', 'other')}
        f['zh_share'] = round(sum(v for k, v in mix.items() if base(k) in ZH), 4)
        f['n_domains'] = len(mix)
        own = sum(v for k, v in mix.items() if base(k).startswith('en500'))
        f['distill_share'] = round(own, 4)
    if tokens is not None:
        f['tokens'] = tokens
    if extra:
        f.update(extra)
    return f or None

MIX = {}
def M(key, path, var='KF_MIX'):
    MIX[key] = (parse_env(path, var), path)
M('v1', f'{META}/mix7b65.env'); M('v3', f'{META}/mix7b65_v3.env'); M('v4', f'{META}/mix7b65_v4.env')
M('v5', f'{META}/mix7b65_v5.env'); M('v6', f'{META}/mix7b65_v6.env'); M('v7', f'{META}/mix7b65_v7.env')
M('v8', f'{META}/mix7b65_v8.env'); M('v9', f'{META}/mix7b65_v9.env'); M('v10d', f'{META}/mix7b65_v10d.env')
M('v11', f'{META}/runs7b/stable3cfg/mix7b65_v11.env'); M('v12', f'{META}/runs7b/stable3cfg/mix7b65_v12.env')
M('mid39', f'{META}/runs7b/mid39cfg/mix_mid39.env'); M('mid40', f'{META}/runs7b/mid40cfg/mix_mid40.env')
M('mid41', f'{META}/runs7b/mid41cfg/mix_mid41.env'); M('mid41B', f'{META}/runs7b/mid41B_cfg/mix_mid41B.env')
M('v13', f'{META}/v13_mix.env'); M('v13d', f'{META}/v13_mix.env', 'KF_DECAY_MIX')
M('v14', f'{META}/v14_1b_mix.env'); M('v14d', f'{META}/v14_1b_mix.env', 'KF_DECAY_MIX')
M('e06', f'{META}/e06_mid16.env', 'MIX')
MIX['E1'] = (parse_mixstr(open(f'{PX}/k_mix3_E1.txt').read()), f'{PX}/k_mix3_E1.txt')
MIX['E2'] = (parse_mixstr(open(f'{PX}/k_mix3_E2.txt').read()), f'{PX}/k_mix3_E2.txt')
MIX['clean17'] = (parse_mixstr(open(f'{PX}/saga_upgrade_clean_mix.txt').read()), f'{PX}/saga_upgrade_clean_mix.txt')
for k, (m, p) in MIX.items():
    assert m, (k, p)

def msrc(k):
    return 'local:' + MIX[k][1].replace(H + '/', '')

def mixfeat(k, tokens=None, extra=None):
    f = feats(MIX[k][0], tokens, extra)
    if k == 'mid41':
        f['fmt_group_share'] = 0.035   # the 26 'answer-format' domains removed in arm B (mix_mid41B.env header)
    if k == 'mid41B':
        f['fmt_group_share'] = 0.0
    return f

# ----------------------------------------------------------------------------------------------- helpers
ROWS = []
def row(run_id, family, line, suite, stage, parent, scores, data=None, hp=None, notes='', source='', merge=None):
    sc = {k: v for k, v in scores.items() if v is not None}
    ROWS.append(dict(run_id=run_id, family=family, line=line, eval_suite=suite, stage=stage, parent=parent,
                     merge_parents=merge, scores=sc, data=data, hp=hp, notes=notes, source=source))

def avg8(s):
    ks = ['hellaswag', 'arc_c', 'arc_e', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
    if all(s.get(k) is not None for k in ks):
        return round(sum(s[k] for k in ks) / 8, 2)
    return None

def hp(lr=None, steps=None, tokens=None, seq_len=4096, rope=0, loss='lm', **kw):
    d = dict(lr=lr, steps=steps, tokens=tokens, seq_len=seq_len, rope_theta_change=rope, loss=loss)
    d.update(kw)
    return d

def tok2(steps):  # two DiLoCo workers
    return 2 * TPS * steps

def tok1(steps):
    return TPS * steps

R = lambda p, ln=None: f'local:{p.replace(H + "/", "")}' + (f':{ln}' if ln else '')

# map of lm-eval / fast-mc row dicts (score.json, full27, ev41 etc.) -> canonical
def canon(d):
    m = {'hellaswag': 'hellaswag', 'arc_challenge': 'arc_c', 'arc_easy': 'arc_e', 'piqa': 'piqa', 'winogrande': 'winogrande',
         'boolq': 'boolq', 'openbookqa': 'openbookqa', 'sciq': 'sciq', 'avg8': 'avg8', 'mmlu_5shot': 'mmlu', 'mmlu': 'mmlu',
         'mmlu_pro_5shot': 'mmlu_pro', 'mmlu_pro': 'mmlu_pro', 'gsm8k_8shot_cot': 'gsm8k', 'gsm8k_cot': 'gsm8k',
         'gsm8k_8shot': 'gsm8k', 'humaneval': 'humaneval', 'humaneval_plus': 'humaneval_plus', 'mbpp_3shot': 'mbpp',
         'mbpp': 'mbpp', 'mbpp_plus_3shot_basetests': 'mbpp_plus', 'mbpp_plus': 'mbpp_plus', 'copa': 'copa',
         'truthfulqa_mc2': 'truthfulqa_mc2', 'commonsense_qa': 'csqa', 'minerva_math': 'math', 'cmmlu': 'cmmlu',
         'ceval-valid': 'ceval', 'he_pass_only': 'he_pass_only', 'gsm8k_flex': 'gsm8k_flex',
         'served_gsm8k_8shot_cot': 'gsm8k_served'}
    return {m[k]: v for k, v in d.items() if k in m and isinstance(v, (int, float))}

def jl(path):
    return [json.loads(l) for l in open(path) if l.strip().startswith('{')]

# ================================================================================================ SAGA 7B PRETRAINING
FAM, LINE = 'saga7b', 'pretrain_saga'

# ---- (a) per-1000-step subset eval (eval18 watcher, 150 items / task, worker 1 checkpoint) ---------------------------
hist = json.load(open(f'{REP}/data/saga7b_history.json'))
val = hist['val']
mt = {  # metrics_7b.md lines 13-39 (steps 3000..7000)
    3000: dict(csqa=22.67, mmlu_cloze=None, mmlu=None, ceval=24.36, gsm8k=2.5, triviaqa=6.0, nq=4.0, humaneval=12.2, mbpp=8.33),
    4000: dict(csqa=22.0, mmlu_cloze=33.92, mmlu=38.01, ceval=28.85, gsm8k=7.5, triviaqa=8.0, nq=4.0, humaneval=12.2, humaneval_plus=12.5, mbpp=20.83, mbpp_plus=12.5),
    5000: dict(csqa=19.33, mmlu_cloze=32.75, mmlu=33.33, mmlu_pro=12.14, ceval=25.64, gsm8k=15.0, triviaqa=10.0, nq=4.0, humaneval=12.2, humaneval_plus=12.5, mbpp=20.83, mbpp_plus=14.58),
    6000: dict(csqa=20.0, mmlu_cloze=32.75, mmlu=36.26, mmlu_pro=15.71, ceval=27.56, gsm8k=15.0, triviaqa=16.0, nq=4.0, humaneval=12.2, humaneval_plus=10.0, mbpp=14.58, mbpp_plus=10.42),
    7000: dict(csqa=18.0, mmlu_cloze=30.41, mmlu=35.09, mmlu_pro=17.14, ceval=23.08, gsm8k=10.0, triviaqa=10.0, nq=6.0, humaneval=19.51, humaneval_plus=15.0, mbpp=31.25, mbpp_plus=25.0),
}
cleanbpb = {2512: 1.0214, 3000: 0.9826, 3500: 0.9553, 4000: 0.9314, 5000: 0.9102, 6000: 0.9020, 7000: 0.8977}  # metrics_7b.md:73
prev = None
for st in sorted(int(s) for s in hist['subset']):
    t = hist['subset'][str(st)]
    s = dict(hellaswag=t['hellaswag'], arc_c=t['arc_challenge'], arc_e=t['arc_easy'], piqa=t['piqa'],
             winogrande=t['winogrande'], boolq=t['boolq'], openbookqa=t['openbookqa'], sciq=t['sciq'])
    s['avg8'] = avg8(s)
    s.update(mt.get(st, {}))
    s['bpb_val'] = val['M'].get(str(st))
    s['bpb_clean18'] = cleanbpb.get(st)
    lr = 3e-3 if st <= 13500 else None
    note = 'eval18 per-1000-step watcher: 150 items per avg8 task (avg8 +-~1.5), small code/math subsets (HE 41, MBPP 48, GSM8K 40); worker-1 checkpoint; mmlu = 5-shot letters subset, mmlu_cloze = cloze subset; bpb_val = trainer val BPB worker 1 (560/1050 val docs in train reels: trend only); bpb_clean18 = /opt/data17/val_clean18 clean BPB.'
    if st == 14000:
        note += ' Interval contains the peak-LR cut 3e-3 -> 2.4e-3 at step 13500 (restart; outer momentum reset).'
        lr = '3e-3 -> 2.4e-3 at 13500'
    d = mixfeat('v1', tokens=tok2(1000) if prev else None)
    row(f'pre:saga_sub_s{st}', FAM, LINE, 'v12_subset150', 'pretrain', f'pre:saga_sub_s{prev}' if prev else None, s, d,
        hp(lr=lr, steps=1000 if prev else st, tokens=tok2(1000) if prev else None, workers=2, optimizer='NorMuon+AdamW, DiLoCo outer Nesterov lr0.7 mom0.9'),
        note, R(f'{REP}/data/saga7b_history.json') + ';' + R(f'{REP}/metrics_7b.md', '11-39') + ';' + msrc('v1'))
    prev = st

# ---- (b) full lm-eval suite (runs17/fulleval7b.py / t18ev fulleval7b.py, lm-eval 0.4.13, every item) -------------------
SUITE = 'v12_fulleval'
SRC145 = R(f'{REP}/step14500_review.md', '9-26')
full = {
    8000: dict(avg8=59.08, hellaswag=47.36, arc_c=40.61, arc_e=70.08, piqa=68.44, openbookqa=34.80, sciq=93.10, winogrande=55.09, boolq=63.12,
               csqa=21.70, mmlu=34.88, mmlu_pro=11.85, gsm8k=9.70, gsm8k_flex=10.84, math=8.14, math_exact=5.66, bbh=28.57,
               humaneval=16.46, humaneval_plus=14.02, mbpp=16.60, mbpp_plus=26.46, triviaqa=16.48, nq=6.48, drop_em=10.48,
               drop_f1=12.91, mmlu_pro_cot=9.55),
    9000: dict(avg8=58.81, hellaswag=47.79, arc_c=39.51, arc_e=68.43, piqa=68.50, openbookqa=35.60, sciq=92.70, winogrande=54.10, boolq=63.85,
               csqa=23.83, mmlu=36.4, mmlu_pro=11.31, math_algebra_exact=11.20),
    10000: dict(avg8=58.37, hellaswag=48.32, arc_c=40.10, arc_e=69.57, piqa=68.17, openbookqa=34.40, sciq=92.10, winogrande=54.93, boolq=59.39,
                csqa=23.01, mmlu_pro=11.89, gsm8k_flex=11.37, math_algebra_exact=11.96, gpqa=30.81, supergpqa=14.8),
    14500: dict(avg8=61.35, hellaswag=51.87, arc_c=45.73, arc_e=73.32, piqa=69.86, openbookqa=36.60, sciq=94.30, winogrande=56.75, boolq=62.39,
                csqa=24.65, mmlu=37.93, mmlu_pro=12.55, gsm8k=15.92, gsm8k_flex=17.06, math=12.08, math_exact=8.56,
                math_algebra_exact=11.96, bbh=30.02, gpqa=26.26, supergpqa=12.2, humaneval=20.12, humaneval_plus=15.85,
                mbpp=22.20, triviaqa=21.51, nq=7.76),
}
FULLSRC = {8000: R(f'{REP}/metrics_7b.md', '50-64'), 9000: SRC145, 10000: SRC145, 14500: SRC145}
pv = None
for st in (8000, 9000, 10000, 14500):
    s = dict(full[st])
    s['bpb_val'] = val['N'].get(str(st))
    lr = 3e-3 if st <= 10000 else '3e-3 -> 2.4e-3 at 13500'
    nt = 'Worker-0 checkpoint (not the two-worker mean). MATH: math = math_verify, math_exact = exact (256-token cap); BBH at 14500 every 5th item; TriviaQA at 14500 every 4th item; GSM8K strict (gsm8k) / flexible (gsm8k_flex).'
    if st == 14500:
        nt += ' Interval 10000->14500 includes LR cut 3e-3 -> 2.4e-3 at 13500. MC letter prior: training MMLU-format set had B 48% keys (fixed by mix v3 at 14500).'
    dt = tok2(st - pv) if pv else None
    row(f'pre:saga_s{st}', FAM, LINE, SUITE, 'pretrain', f'pre:saga_s{pv}' if pv else None, s, mixfeat('v1', dt),
        hp(lr=lr, steps=(st - pv) if pv else st, tokens=dt, workers=2), nt, FULLSRC[st] + ';' + msrc('v1'))
    pv = st

row('pre:saga_wavg_8k9k10k', FAM, LINE, SUITE, 'merge', None, dict(avg8=61.35), None, None,
    'Uniform weight average of pretraining steps 8000/9000/10000 (LR 3e-3); vs 58.37 for step 10000 alone (+2.98): LR noise.',
    R(f'{REP}/lr_change_13500.md', 6), merge=[['pre:saga_s8000', 1 / 3], ['pre:saga_s9000', 1 / 3], ['pre:saga_s10000', 1 / 3]])
row('pre:saga_wavg_13517_14000_14500', FAM, LINE, SUITE, 'merge', None, dict(avg8=62.50), None, None,
    'Weight average of steps 13517/14000/14500 (after LR cut to 2.4e-3): +1.15 over step 14500 single (at 3e-3 the same test gave +3.0).',
    R(f'{REP}/step14500_review.md', 28), merge=[['pre:saga_s13517', 1 / 3], ['pre:saga_s14000', 1 / 3], ['pre:saga_s14500', 1 / 3]])

mm = hist['workers_15500']['mean']
s = dict(hellaswag=mm['hellaswag'], arc_c=mm['arc_challenge'], arc_e=mm['arc_easy'], piqa=mm['piqa'], winogrande=mm['winogrande'],
         boolq=mm['boolq'], openbookqa=mm['openbookqa'], sciq=mm['sciq'], avg8=mm['avg8'], bpb_val=val['N']['15500'])
row('pre:saga_s15500', FAM, LINE, SUITE, 'pretrain', 'pre:saga_s14500', s, mixfeat('v3', tok2(1000)),
    hp(lr='2.4e-3 linear anneal toward 6e-4@76800 (matrix); scalars 2.4e-3->3e-4', steps=1000, tokens=tok2(1000), workers=2),
    'Two-worker MEAN model (xw20.py) from here on (single workers: 61.67 / 61.84). Interval 14500-15500 on mix v3 (letter-balanced MCQ fc_mmlu_bal / sci_mmlu_bal, audit-dropped domains); mix v4 starts at 15500. Parent s14500 is worker 0 only.',
    R(f'{REP}/mean_model_15500.md', '10-20') + ';' + msrc('v3'))
row('pre:saga_s16500', FAM, LINE, SUITE, 'pretrain', 'pre:saga_s15500', dict(avg8=62.02), mixfeat('v4', tok2(1000)),
    hp(lr='~2.3e-3 (anneal)', steps=1000, tokens=tok2(1000), workers=2),
    'Two-worker mean, avg8 only. Loss/val BPB rose 16000-17000 (outer Nesterov momentum gain rebuilding to 7.0 after restarts; val BPB 0.8098@16000 -> 0.8240@16500).',
    R(f'{REP}/loss_rise_17000.md', 35))
s = dict(avg8=64.81, hellaswag=55.61, arc_c=48.29, arc_e=76.39, piqa=72.47, winogrande=61.33, boolq=69.79, openbookqa=38.8, sciq=95.8,
         csqa=47.17, mmlu=45.03, mmlu_pro=19.83, gsm8k=36.24, humaneval=23.78, humaneval_plus=18.90, mbpp=31.6, mbpp_plus=43.92)
row('pre:saga_avg3_15500_16500', FAM, LINE, SUITE, 'merge', None, s, None, None,
    'Uniform average of the 15500/16000/16500 two-worker mean models; +2.4 avg8 over single checkpoints (weights noisy, not under-trained). The run was RESTARTED from this average at 16500 (outer momentum 0.5, matrix LR 1.8e-3).',
    R(f'{REP}/eval_step18500.md', '7-23') + ';' + R(f'{REP}/loss_rise_17000.md', 35),
    merge=[['pre:saga_s15500', 1 / 3], ['pre:saga_s16000', 1 / 3], ['pre:saga_s16500', 1 / 3]])

# avg8 trend (two-worker mean): results/data/trend7b_v2.json. 'all' = every item (same lm-eval avg8), 'half' = half the items
tr = json.load(open(f'{REP}/data/trend7b_v2.json'))
step_of = lambda tok: int(round((tok / (TPS / 1e9) + 2512) / 2 / 500.0)) * 500
mixat = lambda st: ('v4' if st < 18500 else 'v5' if st < 20000 else 'v6' if st < 26000 else 'v7' if st < 27000 else 'v8' if st < 30000 else 'v9')
lrat = lambda st: ('1.8e-3 restart branch (outer mom 0.5)' if st < 26000 else '1.0e-3 from the step-26000 restart (mix v7), annealing to 8.78e-4 at 35500' if st <= 35500 else None)
full_steps = {18500, 20000}
trend_rows = []
for tok, a, kind in tr['avg8']:
    st = step_of(tok)
    trend_rows.append((st, a, kind))
prev_all = 'pre:saga_avg3_15500_16500'
prev_half = None
for st, a, kind in trend_rows:
    if st in full_steps or st < 16500:
        continue
    pass
# full rows at 18500 / 20000 (with all metrics) and avg8-only rows for the other 'all' points
s18 = dict(avg8=65.00, hellaswag=57.17, arc_c=47.53, arc_e=76.81, piqa=71.82, winogrande=61.17, boolq=70.21, openbookqa=38.8, sciq=96.5,
           csqa=49.22, mmlu=46.72, mmlu_pro=19.82, gsm8k=40.64, humaneval=28.66, humaneval_plus=22.56, mbpp=33.0, mbpp_plus=45.77,
           math=22.78, math_exact=21.50)
s20 = dict(avg8=65.70, hellaswag=59.13, arc_c=48.12, arc_e=76.89, piqa=73.45, winogrande=63.14, boolq=68.96, openbookqa=39.2, sciq=96.7,
           csqa=58.23, mmlu=48.16, mmlu_pro=24.30, gsm8k=47.16, humaneval=25.61, humaneval_plus=21.34, mbpp=31.8, mbpp_plus=47.35,
           math=23.12, bpb_val=0.7805)
row('pre:saga_s18500', FAM, LINE, SUITE, 'pretrain', 'pre:saga_avg3_15500_16500', s18, mixfeat('v4', tok2(2000)),
    hp(lr='1.8e-3 (matrix, restart from avg3 at 16500, outer momentum 0.5; sync landing delay 12)', steps=2000, tokens=tok2(2000), workers=2),
    'Two-worker mean at 18500 (baseline before mix v5). 2000 steps on mix v4 after the restart from the 3-ckpt average; math/code up most vs parent average.',
    R(f'{REP}/eval_step18500.md', '7-27') + ';' + msrc('v4'))
row('pre:saga_s20000', FAM, LINE, SUITE, 'pretrain', 'pre:saga_s18500', s20, mixfeat('v5', tok2(1500)),
    hp(lr='1.8e-3 (anneal)', steps=1500, tokens=tok2(1500), workers=2),
    'Mix v5 effect (1500 steps): targeted format/reasoning/frontier/commonsense/knowledge/dialogue groups 0.98% -> 3.34% of the stable mix; drill22 added. CSQA +9, MMLU-Pro +4.5, GSM8K +6.5, HS/PIQA/Wino up; code flat (no new code data).',
    R(f'{REP}/eval_step20000.md', '7-32') + ';' + R(f'{REP}/mix_v5_proposal.md', '8-18,73-77') + ';' + msrc('v5'))
s = dict(avg8=66.25, hellaswag=59.46, arc_c=49.06, arc_e=78.37, piqa=74.10, winogrande=63.77, boolq=69.11, openbookqa=39.0, sciq=97.1,
         csqa=57.99, mmlu=49.05, mmlu_pro=25.09, gsm8k=50.72, humaneval=29.88, humaneval_plus=25.00, mbpp=35.2, mbpp_plus=50.26, math=27.66)
row('pre:saga_avg3_19000_20000', FAM, LINE, SUITE, 'merge', None, s, None, None,
    'Mean of the two-worker means of steps 19000/19500/20000 (three-step average); best model on every metric at that time.',
    R(f'{REP}/eval_step20000.md', '9-24'),
    merge=[['pre:saga_s19000', 1 / 3], ['pre:saga_s19500', 1 / 3], ['pre:saga_s20000', 1 / 3]])
pa = 'pre:saga_s20000'; pst = 20000
for st, a, kind in trend_rows:
    if kind != 'all' or st <= 20000:
        continue
    mk = mixat(st - 1)
    # mixes changed inside some intervals: note them
    chg = [n for n, s0 in (('v7', 26000), ('v8', 27000), ('v9', 30000)) if pst < s0 <= st - 0]
    nt = f'Two-worker mean, avg8 only (all items) from the trend data. Interval {pst}-{st}; mix in effect at the end: {mk}' + (f'; mix switch(es) inside the interval: {", ".join(chg)}' if chg else '') + '.'
    if st == 25000:
        nt += ' Interval 20000-25000 on mix v6 (OBQA/ARC/PIQA/MMLU-aux format sets +0.06%).'
    if st == 35500:
        nt += ' Last stable-phase step (decay v10d starts here).'
    dt = tok2(st - pst)
    row(f'pre:saga_s{st}' if st != 35500 else 'pre:saga_s35500_trend', FAM, LINE, SUITE, 'pretrain', pa, dict(avg8=a), mixfeat(mk if not chg else mk, dt),
        hp(lr=lrat(st - 1), steps=st - pst, tokens=dt, workers=2), nt,
        R(f'{REP}/data/trend7b_v2.json') + ';' + msrc(mk))
    pa = f'pre:saga_s{st}' if st != 35500 else 'pre:saga_s35500_trend'; pst = st
# half-item avg8 points as their own suite
ph = None; phs = None
for st, a, kind in trend_rows:
    if kind != 'half':
        continue
    mk = mixat(st - 1) if st >= 16500 else 'v3'
    dt = tok2(st - phs) if phs else None
    row(f'pre:saga_half_s{st}', FAM, LINE, 'v12_avg8_half', 'pretrain', ph, dict(avg8=a), mixfeat(mk, dt),
        hp(lr=None, steps=(st - phs) if phs else None, tokens=dt, workers=2),
        'avg8 on HALF the items (avg8_watch4; two-worker mean, tasks split between pods). Step 15000 and 16000 precede the restart at 16500 from the 3-ckpt average.' if st <= 16000 else 'avg8 on half the items, two-worker mean.',
        R(f'{REP}/data/trend7b_v2.json'))
    ph = f'pre:saga_half_s{st}'; phs = st

# pretraining soups and decay (eval pod, lm-eval)
row('pre:saga_v_eq3', FAM, LINE, SUITE, 'merge', None, dict(avg8=68.32), None, None,
    'Pretraining soup v_eq3 = soup6 + 27,000 + ... (runs17/v8/deep_eval.sh); avg8 only here; token position step ~28000.',
    R(f'{REP}/data/trend7b_v2.json') + ';' + R(f'{H}/v12/runs17/v8/deep_eval.sh', 2), merge=None)
row('pre:saga_v_a', FAM, LINE, SUITE, 'merge', None, dict(avg8=68.77), None, None,
    'Pretraining soup v_a = soup6 1/3 + steps 27k..30k 1/6 each (olmo_va.sh header); avg8 only.',
    R(f'{REP}/data/trend7b_v2.json') + ';' + R(f'{H}/v12/runs17/v8/olmo_va.sh', 2),
    merge=[['pre:saga_soup6', 1 / 3], ['pre:saga_s27000', 1 / 6], ['pre:saga_s28000', 1 / 6], ['pre:saga_s29000', 1 / 6], ['pre:saga_s30000', 1 / 6]])
row('pre:saga_va9_t', FAM, LINE, SUITE, 'merge', None,
    dict(avg8=69.00, mmlu=51.79, mmlu_pro=29.87, gsm8k=60.88, humaneval=30.49, mbpp=39.0, winogrande=67.4, boolq=74.46, sciq=97.1),
    None, None, '"Saga-Pretrain": v_a 2/3 + avg_31000 1/6 + avg_32000 1/6 (step-32,000 average). WinoGrande/BoolQ/SciQ from its full eval (radar json).',
    R(f'{H}/glrebuild/README_main_1123f.md', '380-389') + ';' + R(f'{REP}/data/radar7b_ours_va9t.json') + ';' + R(f'{H}/v12/runs17/v8/soup_va9.sh', 3),
    merge=[['pre:saga_v_a', 2 / 3], ['pre:saga_s31000', 1 / 6], ['pre:saga_s32000', 1 / 6]])

DSRC = R(f'{REP}/decay_v10d_result.md', '22-32')
dec_hp = lambda n: hp(lr='8.78e-4 linear -> 8.78e-5 over 35500-39000', steps=n, tokens=tok2(n), workers=2)
row('pre:saga_s35500', FAM, LINE, SUITE, 'pretrain', 'pre:saga_s35500_trend',
    dict(avg8=68.56, mmlu=49.51, mmlu_pro=25.94, gsm8k=58.15, humaneval=24.39, bpb_val=0.7514), None, None,
    'Same checkpoint as pre:saga_s35500_trend (two-worker mean, start of decay), full eval on the eval pod; bpb_val = worker 0.', DSRC)
row('pre:saga_s38500', FAM, LINE, SUITE, 'pretrain', 'pre:saga_s35500', dict(avg8=67.93, mmlu=51.42, mmlu_pro=28.48, gsm8k=56.79, humaneval=28.05, bpb_val=0.7273),
    mixfeat('v10d', tok2(3000)), dec_hp(3000),
    'Decay v10d (rebuilt from audited v9 stable shares; FineWeb-Edu 7.5%->15.5%, reading/benchmark-layout/Chinese/verified-code sets added). Single checkpoints lose avg8 in decay, gain MMLU/Pro.',
    DSRC + ';' + R(f'{REP}/decay_v10d_result.md', '9-16') + ';' + msrc('v10d'))
row('pre:saga_s39000', FAM, LINE, SUITE, 'pretrain', 'pre:saga_s38500', dict(avg8=68.12, mmlu=51.10, mmlu_pro=28.32, gsm8k=59.29, humaneval=27.44, bpb_val=0.7240),
    mixfeat('v10d', tok2(500)), dec_hp(500), 'End of decay (LR 8.78e-5); bpb_val = worker 1.', DSRC + ';' + msrc('v10d'))
row('pre:saga_va9_35', FAM, LINE, SUITE, 'merge', None, dict(avg8=69.43, mmlu=52.18, mmlu_pro=30.04, gsm8k=59.51, humaneval=31.10), None, None,
    'Pre-decay average va9_35 = v_a 1/2 + avg_31000..avg_35500 1/12 each.', DSRC + ';' + R(f'{H}/v12/runs17/v8/soup_3135.sh', 4),
    merge=[['pre:saga_v_a', 0.5]] + [[f'pre:saga_s{x}', 1 / 12] for x in (31000, 32000, 33000, 34000, 35000, 35500)])
row('pre:saga_vx35', FAM, LINE, SUITE, 'merge', None, dict(avg8=69.77, mmlu=51.96, mmlu_pro=29.95, gsm8k=61.11, humaneval=30.49), None, None,
    'vx35 = va9_35 1/2 + v_3536 1/2 (v_3536 = avg_35000/35500/36000/36500 1/4 each: two stable + two early-decay steps).', DSRC + ';' + R(f'{H}/v12/runs17/v8/soup_vx.sh', 3),
    merge=[['pre:saga_va9_35', 0.5], ['pre:saga_v_3536', 0.5]])
row('pre:saga_vx385', FAM, LINE, SUITE, 'merge', None, dict(avg8=69.66, mmlu=52.15, mmlu_pro=30.09, gsm8k=61.71, humaneval=31.71, bpb_clean=0.7512), None, None,
    'vx385 = va9_35 1/2 + avg_38000 1/4 + avg_38500 1/4.', DSRC + ';' + R(f'{H}/v12/runs17/v8/soup_late.sh', 3),
    merge=[['pre:saga_va9_35', 0.5], ['pre:saga_s38000', 0.25], ['pre:saga_s38500', 0.25]])
row('pre:saga_v_3839', FAM, LINE, SUITE, 'merge', None, dict(avg8=68.22, mmlu=51.26, mmlu_pro=28.19, gsm8k=60.50, humaneval=26.22), None, None,
    'Equal mean of late-decay checkpoints 38000/38500/39000: barely better than one checkpoint (too similar).', DSRC,
    merge=[['pre:saga_s38000', 1 / 3], ['pre:saga_s38500', 1 / 3], ['pre:saga_s39000', 1 / 3]])
row('pre:saga_vx39', FAM, LINE, SUITE, 'merge', None, dict(avg8=69.75, mmlu=52.26, mmlu_pro=30.08, gsm8k=61.87, humaneval=30.49, bpb_clean=0.7510), None, None,
    '"Saga-Decay" vx39 = va9_35 1/2 + v_3839 1/2. Chosen decay model; start of mid39.', DSRC + ';' + R(f'{H}/v12/runs17/v8/soup_late.sh', 6),
    merge=[['pre:saga_va9_35', 0.5], ['pre:saga_v_3839', 0.5]])
row('pre:saga_vxx39', FAM, LINE, SUITE, 'merge', None, dict(avg8=69.54, mmlu=51.91, mmlu_pro=29.56, gsm8k=61.03, humaneval=29.27), None, None,
    'vxx39 = vx35 1/2 + v_3839 1/2.', DSRC + ';' + R(f'{H}/v12/runs17/v8/soup_late.sh', 7),
    merge=[['pre:saga_vx35', 0.5], ['pre:saga_v_3839', 0.5]])

# ---- mid39 (Mid-1) on pod M (same lm-eval protocol; vx39 rescored on M as control) -------------------------------------
T18 = f'{PX}/mid39_eval_summary.jsonl'
mid = {r['name']: canon(r) for r in jl(T18)}
row('pre:saga_vx39@M', FAM, LINE, SUITE, 'base', None, {**canon({'name': 'vx39', 'hellaswag': 68.06, 'arc_challenge': 48.46, 'arc_easy': 78.54, 'piqa': 77.75, 'winogrande': 67.88, 'boolq': 76.67, 'openbookqa': 42.8, 'sciq': 97.3, 'avg8': 69.68, 'mmlu_5shot': 52.29, 'mmlu_pro_5shot': 30.11, 'gsm8k_8shot_cot': 61.87, 'humaneval': 30.49}), 'bpb_val': 0.7240},
    None, None, 'Same weights as pre:saga_vx39, re-scored on pod M (positive control; matches eval pod within 0.07). Reference for mid39 / lrB deltas.',
    R(f'{REP}/mid39_result.md', '18-23') + ';podM:/opt/t18ev/eval_mid39_3.out')
mid39hp = lambda n: hp(lr=3e-4, emb_lr=6e-5, steps=n, tokens=tok1(n), warmup=100, schedule='linear to 3e-5', workers=1, init='weights only, fresh optimizers')
m39src = R(f'{REP}/mid39_result.md', '21-27') + ';' + R(f'{PX}/t18ev_rows.txt' if os.path.exists(f'{PX}/t18ev_rows.txt') else T18) + ';' + msrc('mid39')
mid39_extra = dict(replay_share=0.7441, verified=None)
row('pre:saga_mid39_m1500', FAM, LINE, SUITE, 'midtrain', 'pre:saga_vx39@M', {**mid['m1500'], 'bpb_val': 0.7208},
    mixfeat('mid39', tok1(1500), mid39_extra), mid39hp(1500),
    'Mid-1 (mid39) last checkpoint: 25.6% verified mid39 sets (exam MCQ, benchmark templates, reading, math, code, STEM web QA 16%) + 74.4% v10d replay. Knowledge up (MMLU +1.8, Pro +2.0, HS +1.8, BoolQ +2.9), GSM8K -8 (terser math write-ups -> shorter chains), Wino -4.3.',
    m39src)
row('pre:saga_mid39_ms3', FAM, LINE, SUITE, 'merge', None, mid['ms3'], None, None, 'Mean of mid39 steps 1000/1250/1500 (within-run average changes little).', m39src,
    merge=[['pre:saga_mid39_m1000', 1 / 3], ['pre:saga_mid39_m1250', 1 / 3], ['pre:saga_mid39_m1500', 1 / 3]])
row('pre:saga_mid39_mx', FAM, LINE, SUITE, 'merge', None, mid['mx'], None, None, 'mx = vx39 1/2 + mid39 m1500 1/2.', m39src,
    merge=[['pre:saga_vx39@M', 0.5], ['pre:saga_mid39_m1500', 0.5]])
row('pre:saga_mxs', FAM, LINE, SUITE, 'merge', None, mid['mxs'], None, None,
    '"Saga v1" mxs = vx39 1/2 + ms3 1/2: first model >70 avg8; keeps ~half the knowledge gain and restores GSM8K/Wino.', m39src,
    merge=[['pre:saga_vx39@M', 0.5], ['pre:saga_mid39_ms3', 0.5]])

# mid39 low-LR arm B (lrB): 500-step pilot, LR x0.3
lrb = canon(json.load(open(f'{RAW}/podM/opt/t18ev/mid39_lrB_eval/step_0000500/score.json')))
lrb['bpb_val'] = 0.7197
row('pre:saga_mid39_lrB500', FAM, LINE, SUITE, 'midtrain', 'pre:saga_vx39@M', lrb, mixfeat('mid39', tok1(500), mid39_extra),
    hp(lr=9e-5, emb_lr=1.8e-5, steps=500, tokens=tok1(500), warmup=100, schedule='planned 1500 steps (decay 1400), stopped at 500', workers=1),
    'mid39 LR A/B: arm B = same data/seed/schedule as mid39 (arm A, LR 3e-4) but all LR peaks x0.3 (Muon 9e-5, emb 1.8e-5, flat 3e-5). Pilot stopped at step 500; no arm-A step-500 eval exists (compare with vx39 start / mid39 m1500). Later called the "failed pilot".',
    R(f'{RAW}/podM/opt/t18ev/mid39_lrB_eval/step_0000500/score.json') + ';' + R(f'{PX}/mid39_lrB_README.md', '1-20') + ';' + R(f'{PX}/mid39_lrB_log_head.jsonl'))
for nm, w in (('mxs50_lrB50', 0.5), ('mxs75_lrB25', 0.25)):
    sc = canon(json.load(open(f'{RAW}/podM/opt/t18ev/mid39_merge_mxs_lrB500/{nm}/score.json')))
    if nm == 'mxs75_lrB25':
        sc.update(race=35.41, math500=31.8, mbpp_plus=27.78)
    row(f'pre:saga_{nm}', FAM, LINE, SUITE, 'merge', None, sc, None, None,
        f'mxs {1 - w:g} + lrB step-500 {w:g}. mxs75_lrB25 extended: RACE 35.41 (mxs 36.46), minerva MATH-500 31.8 (mxs 31.2), MBPP+ 27.78 (mxs 30.69; lm-eval mbpp_plus task).',
        R(f'{RAW}/podM/opt/t18ev/mid39_merge_mxs_lrB500/{nm}/score.json') + ';' + R(f'{RAW}/podM/opt/t18ev/mid39_merge_mxs_lrB500/extended_report.json'),
        merge=[['pre:saga_mxs', 1 - w], ['pre:saga_mid39_lrB500', w]])
for nm in ('routeguard25', 'routeguard50', 'mxs_extrap15'):
    sc = canon(json.load(open(f'{RAW}/podM/opt/t18ev/saga_upgrade_20261117/candidates/{nm}/score.json')))
    if nm.startswith('routeguard'):
        a = int(nm[-2:]) / 100
        mp = [['pre:saga_mxs', 1 - a], ['pre:saga_mid39_lrB500', a]]
        nt = f'routeguard{nm[-2:]}: {a:g} of the failed lrB pilot delta blended into mxs on 286 tensors, 44 MoE router+bias tensors frozen at mxs. avg8 + GSM8K only.'
    else:
        mp = [['pre:saga_mxs', 1.15], ['pre:saga_mid39_mx', -0.15]]
        nt = 'mxs_extrap15: 15% extrapolation from mx through mxs (mxs + 0.15 (mxs - mx)), all tensors. avg8 + GSM8K only.'
    row(f'pre:saga_{nm}', FAM, LINE, SUITE, 'merge', None, sc, None, None, nt + ' "pilot" identified as lrB by the weight-audit description (inferred).',
        R(f'{RAW}/podM/opt/t18ev/saga_upgrade_20261117/candidates/{nm}/score.json') + ';' + R(f'{PX}/saga_upgrade_candidate_manifest.json') + ';' + R(f'{PX}/saga_upgrade_RESULTS.md', '108-122'),
        merge=mp)
for st in (100, 200):
    sc = canon(json.load(open(f'{RAW}/podM/opt/t18ev/saga_upgrade_20261117/clean_eval/step{st}/score.json')))
    row(f'pre:saga_clean17_s{st}', FAM, LINE, SUITE, 'cpt', 'pre:saga_mxs', sc, mixfeat('clean17', tok1(st)),
        hp(lr=2e-5, emb_lr=4e-6, router_bias_lr=0, steps=st, tokens=tok1(st), warmup=20, schedule='160-step decay, 200 total', workers=1),
        'Clean-data low-LR CPT from mxs: 17 non-benchmark-named sources (wiki 15.5%, FineWeb-Edu 26%, textbook 9%, pes2o 7%, math 10.5%, code 10.5%, life/law 8%, zh 5%, ...). Both checkpoints lose avg8 (-0.23/-0.27) and GSM8K (-1.1/-1.9) vs mxs (70.03 / 62.09). avg8 + GSM8K only.',
        R(f'{RAW}/podM/opt/t18ev/saga_upgrade_20261117/clean_eval/step{st}/score.json') + ';' + R(f'{PX}/saga_upgrade_RESULTS.md', '124-140') + ';' + msrc('clean17'))

# ---- stable3 CPT + early anneal, mid40 (Mid-Math) on pod M --------------------------------------------------------------
S3 = {r['name']: canon(r) for r in jl(f'{PX}/stable3_eval_summary.jsonl')}
s3src = R(f'{PX}/stable3_eval_summary.jsonl') + ';' + R(f'{REP}/stable3_anneal_result.md', '20-29')
s3val = {500: 0.7219, 1000: 0.7263, 2000: 0.7399, 3000: 0.7450, 4000: 0.7436, 6000: 0.7372, 8000: 0.7372, 9000: 0.7319, 10000: 0.7272, 11000: 0.7233}
row('pre:saga_mxs@S3', FAM, LINE, SUITE, 'base', None, S3['mxs'], None, None,
    'mxs re-scored on M before stable3 (control, 70.00 vs 70.03). Reference for stable3 / anneal deltas.', s3src)
s3 = [(1000, 'v11'), (2000, 'v11'), (2150, 'v11'), (4000, 'v11'), (6000, 'v12'), (8000, 'v12'), (11000, 'v12')]
pp, ps = 'pre:saga_mxs@S3', 0
for st, mk in s3:
    sc = dict(S3[f's{st}']); sc['bpb_val'] = s3val.get(st)
    if st <= 4000:
        lr = '6e-4 peak (fresh-ish continuation from mxs), anneal start 2000'
    elif st <= 8000:
        lr = '4e-4 from the step-4000 restart (anneal end 2.67e-4)'
    else:
        lr = '3.70e-4 linear -> 3.7e-5 (early anneal 8000-11000)'
    nt = {1000: 'stable3 CPT from mxs, mix v11 (v10d shares, code27_kod dropped, web up). Single ckpt below mxs on all MC.',
          2000: 'Val BPB rising after the peak (0.7399@2000); HE up (35.98) but GSM8K 53.45, BoolQ 72.97.',
          2150: 'Checkpoint at step 2150 (restart point).',
          4000: 'End of LR 6e-4 / mix v11 segment; MMLU-Pro 27.84 lowest.',
          6000: 'Mix v12 = v11 x 0.85 + Nemotron-CC-v2.1 HQ (nemohq40) 0.15, LR 4e-4 (step-4000 restart). BoolQ 71.1 swing.',
          8000: 'End of stable3 segment; state reused as start of mid41 (Mid-2) and armB.',
          11000: 'End of early anneal (mix v12 unchanged): knowledge MC up (MMLU 53.34, Pro 30.46, HS 70.22) but GSM8K 53.68 (shorter CoT; word-problem solutions only ~0.07% of mix).'}[st]
    if st == 6000:
        nt += ' Interval 4000-6000 entirely on v12.'
    if st == 4000:
        nt += ' Interval 2150-4000 on v11.'
    dt = tok1(st - ps)
    row(f'pre:saga_s3_s{st}', FAM, LINE, SUITE, 'cpt', pp, sc, mixfeat(mk, dt), hp(lr=lr, steps=st - ps, tokens=dt, workers=1), nt, s3src + ';' + msrc(mk))
    pp, ps = f'pre:saga_s3_s{st}', st
for nm, mp, nt in (
        ('a4000', [['pre:saga_s3_s2000', 1 / 3], ['pre:saga_s3_s3000', 1 / 3], ['pre:saga_s3_s4000', 1 / 3]], 'Equal mean of the last three 1000-step checkpoints (2000/3000/4000).'),
        ('a6000', [['pre:saga_s3_s4000', 1 / 3], ['pre:saga_s3_s5000', 1 / 3], ['pre:saga_s3_s6000', 1 / 3]], 'Mean of 4000/5000/6000.'),
        ('a8000', [['pre:saga_s3_s6000', 1 / 3], ['pre:saga_s3_s7000', 1 / 3], ['pre:saga_s3_s8000', 1 / 3]], 'Mean of 6000/7000/8000.'),
        ('an11', [['pre:saga_s3_s9000', 1 / 3], ['pre:saga_s3_s10000', 1 / 3], ['pre:saga_s3_s11000', 1 / 3]], 'Anneal mean 9000/10000/11000: +0.58 avg8, +3.05 HE over s11000.'),
        ('xm6000', [['pre:saga_mxs', 0.5], ['pre:saga_s3_a6000', 0.5]], 'mxs 1/2 + a6000 1/2.'),
        ('xm6000b', [['pre:saga_mxs', 2 / 3], ['pre:saga_s3_a6000', 1 / 3]], 'mxs 2/3 + a6000 1/3: best GSM8K 62.55.'),
        ('xa11', [['pre:saga_mxs', 0.5], ['pre:saga_s3_an11', 0.5]], '"Saga-Anneal" xa11 = mxs 1/2 + an11 1/2: avg8 70.05, Pro 31.72.'),
        ('xa11b', [['pre:saga_mxs', 2 / 3], ['pre:saga_s3_an11', 1 / 3]], 'mxs 2/3 + an11 1/3.'),
        ('xba11', [['pre:saga_s3_xm6000b', 0.5], ['pre:saga_s3_an11', 0.5]], '"Saga-Anneal-b" xm6000b 1/2 + an11 1/2: MMLU 54.00, HE 34.15.')):
    row(f'pre:saga_s3_{nm}', FAM, LINE, SUITE, 'merge', None, S3[nm], None, None, nt, s3src + ';' + R(f'{H}/v12/runs17/stable3/anneal_eval.sh', '5-8'), merge=mp)
# mid40 (Mid-Math): from xa11, 1500 steps, mid39 sets + gsmmeta19 (29.4%) + mix v12 replay (70.6%)
m40 = jl(f'{PX}/stable3_eval_summary.jsonl')
m40_1500 = [canon(r) for r in m40 if r['name'] == 'm1500' and abs(r['avg8'] - 68.44) < 1e-6][0]
m40_1500['bpb_val'] = 0.7198
row('pre:saga_mid40_m1500', FAM, LINE, SUITE, 'midtrain', 'pre:saga_s3_xa11', m40_1500, mixfeat('mid40', tok1(1500), dict(replay_share=0.7064)),
    hp(lr=3e-4, emb_lr=6e-5, flat_lr=1e-4, router_bias_lr=3e-3, steps=1500, tokens=tok1(1500), warmup=100, schedule='linear to 0.1x', workers=1, init='weights only, fresh optimizer'),
    'Mid-Math (mid40) from xa11: mid39 recipe + MetaMathQA GSM rephrasings (gsmmeta19, explanatory chains) raised: verified word-problem solutions ~5.2% of mix. GSM8K comes back (63.53 vs 58.23) but avg8 68.44 (Wino/PIQA/ARC-E down).',
    s3src + ';' + R(f'{H}/v12/runs17/mid40/mix_mid40.py', '1-20') + ';' + R(f'{H}/v12/runs17/mid40/launch_mid40.sh', '1-5') + ';' + msrc('mid40'))
for nm, mp, nt in (('mm40', [['pre:saga_mid40_m1000', 1 / 3], ['pre:saga_mid40_m1250', 1 / 3], ['pre:saga_mid40_m1500', 1 / 3]], 'Mean of mid40 1000/1250/1500 ("Mid-Math"): GSM8K 65.05.'),
                   ('xm40', [['pre:saga_s3_xa11', 0.5], ['pre:saga_mid40_mm40', 0.5]], 'xa11 1/2 + mm40 1/2.'),
                   ('xm40b', [['pre:saga_s3_xa11', 2 / 3], ['pre:saga_mid40_mm40', 1 / 3]], 'xa11 2/3 + mm40 1/3.'),
                   ('xbm40', [['pre:saga_s3_xba11', 0.5], ['pre:saga_mid40_mm40', 0.5]], '"Mid-Math merge" xba11 1/2 + mm40 1/2.')):
    row(f'pre:saga_mid40_{nm}', FAM, LINE, SUITE, 'merge', None, S3[nm], None, None, nt, s3src + ';' + R(f'{H}/v12/runs17/mid40/eval_mid40.sh', '3-5'), merge=mp)

# ---- mid41 (Mid-2) periodic lm-eval (ev41, eval pod / PRO 6000) -----------------------------------------------------------
EV41 = f'{REP}/evals_1121/ev41'
def ev41(n):
    d = f'{EV41}/res_{n}'; s = {}
    a = json.load(open(f'{d}/avg8/summary.json'))['hellaswag']
    for t, v in a.items():
        k = 'acc,none' if t in ('winogrande', 'boolq') else 'acc_norm,none'
        s[{'arc_challenge': 'arc_c', 'arc_easy': 'arc_e'}.get(t, t)] = round(100 * v[k], 2)
    s['avg8'] = avg8(s)
    m = json.load(open(f'{d}/mmlu/summary.json'))['mmlu']
    tot = sum(v['sample_len'] for v in m.values())
    s['mmlu'] = round(100 * sum(v['acc,none'] * v['sample_len'] for v in m.values()) / tot, 2)
    s['mmlu_pro'] = round(100 * json.load(open(f'{d}/pro/summary.json'))['leaderboard_mmlu_pro']['leaderboard_mmlu_pro']['acc,none'], 2)
    g = json.load(open(f'{d}/gen/summary.json'))
    gg = g['gsm8k_cot']['gsm8k_cot']
    s['gsm8k'] = round(100 * gg['exact_match,strict-match'], 2); s['gsm8k_flex'] = round(100 * gg['exact_match,flexible-extract'], 2)
    h = g['humaneval']['humaneval']
    s['humaneval'] = round(100 * [v for k, v in h.items() if k.startswith('pass@1') and 'stderr' not in k][0], 2)
    return s
evsrc = lambda n: R(f'{EV41}/res_{n}') + ';' + R(f'{EV41}/eval41_score.sh', '1-30')
avgbpb = {}
for f in glob.glob(f'{RAW}/podM/opt/evals17/avg7b/bpb_*.json'):
    d = json.load(open(f)); n = os.path.basename(f)[4:-5]
    avgbpb[n] = {'bpb': d['bpb_clean2']['mean'], **{f'bpb_{k}': v for k, v in d['bpb_clean2'].items() if k != 'mean'},
                 'bpb_clean_alt': d['bpb_clean']['mean']}
row('pre:saga_mxs@ev41', FAM, LINE, SUITE, 'base', None, ev41('ctl_mxs'), None, None,
    'mxs re-scored on the ev41 eval pod (control: 69.97 / 53.20 / 30.90 / 62.17 / 30.49 vs 70.03 / 53.24 / 30.93 / 62.09 / 30.49).', evsrc('ctl_mxs'))
m41hp = lambda n: hp(lr='3.70e-4 linear -> 3.7e-5 over steps 8000-27000 (continuous from stable3 LR at 8000)', steps=n, tokens=tok1(n) if n else None, workers=1, init='full stable3 training state at step 8000')
m41val = {8500: 0.7373, 14000: 0.7311, 24000: 0.7182, 27000: 0.7144}
m41note = 'Mid-2 (mid41), Dolmino-style: ~40% filtered web, 13% FineWeb-Edu, 10% reference text, 16% maths (TinyGSM-MIND, MathCoder2, MetaMath, FineMath), 9% code, 3.5% answer-format data; 19000 steps planned from stable3 step 8000.'
pp, ps = 'pre:saga_s3_s8000', 8000
for st in (14000, 15000, 17000, 18000, 19000):
    sc = ev41(f'm41s{st}'); sc.update({k: v for k, v in avgbpb.get(f'm41s{st}', {}).items()}); sc['bpb_val'] = m41val.get(st)
    row(f'pre:saga_m41s{st}', FAM, LINE, SUITE, 'midtrain', pp, sc, mixfeat('mid41', tok1(st - ps)), m41hp(st - ps),
        m41note + ' Single checkpoint.' + (' Same weights as armA15000.' if st == 15000 else ''), evsrc(f'm41s{st}') + ';' + msrc('mid41'))
    pp, ps = f'pre:saga_m41s{st}', st
for st in (14000, 15000, 17000, 18000, 19000):
    sc = ev41(f'm41a{st}'); sc.update(avgbpb.get(f'm41a{st}', {}))
    row(f'pre:saga_m41a{st}', FAM, LINE, SUITE, 'merge', None, sc, None, None,
        f'Within-run mean of Mid-2 checkpoints {st - 2000}/{st - 1000}/{st}.', evsrc(f'm41a{st}') + ';' + R(f'{H}/v12/runs17/abl42/m_avg7b.sh', 5),
        merge=[[f'pre:saga_m41s{st - 2000}', 1 / 3], [f'pre:saga_m41s{st - 1000}', 1 / 3], [f'pre:saga_m41s{st}', 1 / 3]])
for nm, mp, nt in (
        ('x14m', [['pre:saga_mxs', 0.5], ['pre:saga_m41a14000', 0.5]], '"Saga v2-preview" x14m = mxs 1/2 + m41a14000 1/2. Cross-stage merge beats Mid-2 average alone (70.06).'),
        ('x14a', [['pre:saga_s3_xa11', 0.5], ['pre:saga_m41a14000', 0.5]], '"Saga v2-preview-b" x14a = xa11 1/2 + m41a14000 1/2.'),
        ('x15m', [['pre:saga_mxs', 0.5], ['pre:saga_m41a15000', 0.5]], 'mxs 1/2 + m41a15000 1/2.'),
        ('x15a', [['pre:saga_s3_xa11', 0.5], ['pre:saga_m41a15000', 0.5]], 'xa11 1/2 + m41a15000 1/2.'),
        ('x15m37', [['pre:saga_mxs', 0.3], ['pre:saga_m41a15000', 0.7]], 'mxs 3/10 + m41a15000 7/10.'),
        ('x17m37', [['pre:saga_mxs', 0.3], ['pre:saga_m41a17000', 0.7]], 'mxs 3/10 + m41a17000 7/10.'),
        ('x18m37', [['pre:saga_mxs', 0.3], ['pre:saga_m41a18000', 0.7]], 'mxs 3/10 + m41a18000 7/10.'),
        ('x18m', [['pre:saga_mxs', 0.5], ['pre:saga_m41a18000', 0.5]], 'x18m: 1/2 + 1/2 merge; ingredients inferred from the naming convention (m = mxs-based, like x15m) - recipe line not found locally.'),
        ('x18q', [['pre:saga_m41_x14m', 0.5], ['pre:saga_m41a18000', 0.5]], 'x18q = x14m 1/2 + m41a18000 1/2 (q recipe).'),
        ('x19q', [['pre:saga_m41_x14m', 0.5], ['pre:saga_m41a19000', 0.5]], 'x19q = x14m 1/2 + m41a19000 1/2.')):
    sc = ev41(nm); sc.update(avgbpb.get(nm, {}))
    if nm == 'x14m':
        sc.update(humaneval_plus=26.83, mbpp=42.2, mbpp_plus=57.41)
    row(f'pre:saga_m41_{nm}', FAM, LINE, SUITE, 'merge', None, sc, None, None, nt,
        evsrc(nm) + (';' + R(f'{REP}/data/bench26_7b_x14m.json') if nm == 'x14m' else '') + ';' + R(f'{H}/v12/runs17/mid41/score19.sh', 2), merge=mp)
f22 = {r['name']: r for r in jl(f'{PX}/kf_eval41_full22.jsonl')}
sc = canon(f22['x21q'])
row('pre:saga_m41_x21q', FAM, LINE, SUITE, 'merge', None, sc, None, None,
    'x21q = x14m 1/2 + m41a21000 1/2; lm-eval row (score22.sh queue) - later 21k/23k rows use the fast scorer (suite t18ev_fastmc).',
    R(f'{PX}/kf_eval41_full22.jsonl') + ';' + R(f'{H}/v12/runs17/mid41/score_full22.sh', '1-3'),
    merge=[['pre:saga_m41_x14m', 0.5], ['pre:saga_m41a21000', 0.5]])

# ---- fast_mc suite (fast_mc.py MC + fulleval7b genA): final27 / full22 / avg7b / armB ----------------------------------
FS = 't18ev_fastmc'
fsrc = R(f'{PX}/final27_full27.jsonl') + ';' + R(f'{PX}/final27_run.log')
for nm in ('m41s21000', 'm41s23000', 'm41a21000', 'm41a23000', 'x23q'):
    sc = canon(f22[nm]); sc.update(avgbpb.get(nm, {}))
    if nm.startswith('m41s'):
        st = int(nm[4:]); m41val_ = m41val.get(st)
        row(f'pre:saga_fm_{nm}', FAM, LINE, FS, 'midtrain', None, sc, mixfeat('mid41'), m41hp(None),
            m41note + f' Single checkpoint at {st}; fast scorer (no same-suite parent at an earlier step).', R(f'{PX}/kf_eval41_full22.jsonl') + ';' + msrc('mid41'))
    elif nm.startswith('m41a'):
        st = int(nm[4:])
        row(f'pre:saga_fm_{nm}', FAM, LINE, FS, 'merge', None, sc, None, None, f'Within-run mean of Mid-2 {st - 2000}/{st - 1000}/{st}.',
            R(f'{PX}/kf_eval41_full22.jsonl'), merge=[[f'pre:saga_m41s{st - 2000}', 1 / 3], [f'pre:saga_m41s{st - 1000}', 1 / 3], [f'pre:saga_m41s{st}', 1 / 3]])
    else:
        row('pre:saga_fm_x23q', FAM, LINE, FS, 'merge', None, sc, None, None, 'x23q = x14m 1/2 + m41a23000 1/2.',
            R(f'{PX}/kf_eval41_full22.jsonl') + ';' + R(f'{H}/v12/runs17/mid41/score_full22.sh', 60),
            merge=[['pre:saga_fm_x14m', 0.5], ['pre:saga_fm_m41a23000', 0.5]])
x14 = json.load(open(f'{RAW}/podM/opt/evals17/avg7b/x14m/mc.json'))
def fmc(d):
    s = dict(hellaswag=d['hellaswag']['acc_norm'], arc_c=d['arc_challenge']['acc_norm'], arc_e=d['arc_easy']['acc_norm'], piqa=d['piqa']['acc_norm'],
             winogrande=d['winogrande']['acc'], boolq=d['boolq']['acc'], openbookqa=d['openbookqa']['acc_norm'], sciq=d['sciq']['acc_norm'],
             avg8=d['avg8'], mmlu=d['mmlu']['acc'], mmlu_pro=d['leaderboard_mmlu_pro']['acc'])
    if 'copa' in d: s['copa'] = d['copa']['acc']
    return s
avgrep = {}
for l in open(f'{PX}/avg7b_report.txt'):
    if l.startswith('AVG7B_ROW'):
        r = json.loads(l.split(' ', 1)[1]); avgrep[r['name']] = r
sc = fmc(x14); sc.update(gsm8k=avgrep['x14m']['gsm8k_8shot_cot'], humaneval=avgrep['x14m']['humaneval']); sc.update(avgbpb['x14m'])
row('pre:saga_fm_x14m', FAM, LINE, FS, 'merge', None, sc, None, None,
    'x14m (Saga v2-preview) in the fast scorer: control vs its lm-eval row avg8 -0.05, MMLU 0.0, Pro +0.01. Reference for every x*q soup.',
    R(f'{RAW}/podM/opt/evals17/avg7b/x14m/mc.json') + ';' + R(f'{PX}/avg7b_report.txt') + ';' + R(f'{PX}/final27_run.log', 4),
    merge=[['pre:saga_mxs', 0.5], ['pre:saga_m41a14000', 0.5]])
f27 = {r['name']: r for r in jl(f'{PX}/final27_full27.jsonl')}
for nm in ('m41s24000', 'm41s25000', 'm41s26000', 'm41s27000'):
    st = int(nm[4:]); sc = canon(f27[nm]); sc.update(avgbpb.get(nm, {})); sc['bpb_val'] = m41val.get(st)
    row(f'pre:saga_fm_{nm}', FAM, LINE, FS, 'midtrain', None if st == 24000 else f'pre:saga_fm_m41s{st - 1000}', sc,
        mixfeat('mid41', None if st == 24000 else tok1(1000)), m41hp(None if st == 24000 else 1000),
        m41note + ' Single checkpoint (end-of-decay region; LR ~3.7e-5 at 27000).', fsrc + ';' + msrc('mid41'))
sc = canon(f27['m41a27000']); sc.update(avgbpb.get('m41a27000', {}))
row('pre:saga_fm_m41a27000', FAM, LINE, FS, 'merge', None, sc, None, None, 'Mean of Mid-2 25000/26000/27000.', fsrc,
    merge=[['pre:saga_fm_m41s25000', 1 / 3], ['pre:saga_fm_m41s26000', 1 / 3], ['pre:saga_fm_m41s27000', 1 / 3]])
soups = {'x24q': [['pre:saga_fm_x14m', 0.5], ['pre:saga_fm_m41s24000', 0.5]], 'x25q': [['pre:saga_fm_x14m', 0.5], ['pre:saga_fm_m41s25000', 0.5]],
         'x26q': [['pre:saga_fm_x14m', 0.5], ['pre:saga_fm_m41s26000', 0.5]], 'x27q': [['pre:saga_fm_x14m', 0.5], ['pre:saga_fm_m41a27000', 0.5]],
         'x2426': [['pre:saga_fm_x14m', 0.5], ['pre:saga_fm_m41s24000', 0.25], ['pre:saga_fm_m41s26000', 0.25]],
         'xq21_27': [['pre:saga_fm_x14m', 0.5], ['pre:saga_fm_m41a21000', 0.25], ['pre:saga_fm_m41a27000', 0.25]],
         'xq_late': [['pre:saga_fm_x14m', 0.5], ['pre:saga_fm_m41a23000', 0.25], ['pre:saga_fm_m41a27000', 0.25]],
         'xt3': [['pre:saga_fm_x14m', 1 / 3], ['pre:saga_fm_m41a21000', 1 / 3], ['pre:saga_fm_m41a27000', 1 / 3]]}
for nm, mp in soups.items():
    sc = canon(f27[nm]); sc.update(avgbpb.get(nm, {}))
    nt = {'x24q': '"Saga v2" FINAL BASE x24q = x14m 1/2 + Mid-2 step 24000 1/2 (md5 8290dd99). Its single ingredient m41s24000 scores avg8 69.5 / MMLU 54.1: ~+1.4 avg8 / +1.3 MMLU soup bonus.',
          'x2426': 'x14m 1/2 + s24000 1/4 + s26000 1/4 (= merge of x24q and x26q).'}.get(nm, 'Cross-stage soup from the end of Mid-2.')
    row(f'pre:saga_fm_{nm}', FAM, LINE, FS, 'merge', None, sc, None, None, nt, fsrc + ';' + R(f'{H}/v12/runs17/mid41/final_soups_M.sh', '17-20'), merge=mp)
for nm, a in (('x27q25', 0.25), ('x27q75', 0.75)):
    sc = fmc(json.load(open(f'{RAW}/podM/opt/evals17/avg7b/{nm}/mc.json')))
    sc.update(gsm8k=avgrep[nm]['gsm8k_8shot_cot'], humaneval=avgrep[nm]['humaneval']); sc.update(avgbpb[nm])
    row(f'pre:saga_fm_{nm}', FAM, LINE, FS, 'merge', None, sc, None, None,
        f'Merge-ratio test: x14m {a:g} + m41a27000 {1 - a:g} (x27q is 1/2). x27q25 was the candidate picked by held-out BPB.',
        R(f'{RAW}/podM/opt/evals17/avg7b/{nm}/mc.json') + ';' + R(f'{PX}/avg7b_report.txt') + ';' + R(f'{H}/v12/runs17/abl42/m_avg7b.sh', '8-9,24'),
        merge=[['pre:saga_fm_x14m', a], ['pre:saga_fm_m41a27000', 1 - a]])
# BPB-only rows for Mid-2 singles / within averages / x18q / x19q not otherwise in this suite
for nm in ('m41s15000', 'm41s17000', 'm41s18000', 'm41s19000', 'm41a15000', 'm41a17000', 'm41a18000', 'm41a19000', 'x18q', 'x19q'):
    pass  # these carry their bpb inside the v12_fulleval rows above (same eval18 --bpb-only tool)
# armA vs armB (format-data ablation)
AB = f'{RAW}/podM/opt/evals17/armB'
gen = {'armA15000': dict(gsm8k=65.73, math=29.26, humaneval=32.93, humaneval_plus=26.83, mbpp=40.40, mbpp_plus=56.35, bpb_val=0.7289),
       'armB15000': dict(gsm8k=66.94, math=27.28, humaneval=31.10, humaneval_plus=25.61, mbpp=39.40, mbpp_plus=56.35, bpb_val=0.7276)}
mmlu_rob = {'armA15000': dict(mmlu_shuffled=53.48, mmlu_cloze=41.67, mmlu_cloze_norm=44.22, mmlu_pos_mean=54.70, mmlu_tpl_mean=50.59),
            'armB15000': dict(mmlu_shuffled=51.12, mmlu_cloze=41.16, mmlu_cloze_norm=43.07, mmlu_pos_mean=51.72, mmlu_tpl_mean=49.42)}
for arm in ('armA15000', 'armB15000'):
    sc = fmc(json.load(open(f'{AB}/{arm}/mc.json')))
    ex = json.load(open(f'{AB}/{arm}/mc_extra.json'))
    sc.update(siqa=ex['social_iqa']['acc'], csqa=ex['commonsense_qa']['acc'], ceval=ex['ceval-valid']['acc'], race=ex['race']['acc'],
              logiqa=ex['logiqa']['acc'], medmcqa=ex['medmcqa']['acc'], mathqa=ex['mathqa']['acc'], agieval_sat_math=ex['agieval_sat_math']['acc'],
              agieval_aqua_rat=ex['agieval_aqua_rat']['acc'], agieval_lsat_ar=ex['agieval_lsat_ar']['acc'], agieval_logiqa_en=ex['agieval_logiqa_en']['acc'])
    sc.update(gen[arm]); sc.update(mmlu_rob[arm])
    mk = 'mid41' if arm == 'armA15000' else 'mid41B'
    row(f'pre:saga_{arm}', FAM, LINE, FS, 'midtrain', 'pre:saga_s3_s8000', sc, mixfeat(mk, tok1(7000)), m41hp(7000),
        ('Arm A = Mid-2 itself at step 15000 (3.5% answer-format data: 26 templated benchmark-format / MC-letter sets).' if arm == 'armA15000' else
         'Arm B = same 7000 steps (8000->15000, 7.3B tok), same start/seed/LR/data order, the 26 answer-format sets removed (others x1/0.965). One seed per arm.')
        + ' bpb_val = held-out BPB (mean 7 domains) from the README table; gen metrics from the README table (fulleval7b); MMLU robustness variants from README (fmtrob). Parent s3_s8000 is scored in v12_fulleval (different suite): compare arms with each other.',
        R(f'{AB}/{arm}/mc.json') + ';' + R(f'{AB}/{arm}/mc_extra.json') + ';' + R(f'{H}/glrebuild/README_main_1123f.md', '271-345') + ';' + msrc(mk))

# ---- saga_loop base eval (ev_base.sh: fast_mc 32768 + runs17/fulleval7b, no EOS hook): x24q ref, E1/E2 CPT, RoPE/K1 --------
SL = 'saga_loop_base'
def slsum(n):
    return canon(json.load(open(f'{RAW}/podM/opt/saga_loop/eval/{n}/summary.json')))
enlog = {}
for l in open(f'{PX}/saga_loop_en_cpt.log'):
    m = re.search(r'ENCPT EVAL (\S+) (\{.*\})', l)
    if m:
        enlog[m.group(1)] = json.loads(m.group(2))
ref = slsum('base_x24q_ref')
row('pre:saga_x24q@loop', FAM, 'saga_loop', SL, 'base', None, ref, None, None,
    'x24q (Saga v2 final base) in the saga_loop base protocol (fast_mc budget 32768 + runs17/fulleval7b, no EPODE_EOS hook); all 11 claimed scores reproduced. Native rope_theta 1e5, seq 4096.',
    R(f'{RAW}/podM/opt/saga_loop/eval/base_x24q_ref/summary.json') + ';' + R(f'{H}/audit/saga_podM_audit.md', '42-44'))
EN = dict(E1=(0.5, 211e6), E2=(0.7, 294e6))
for E, (share, dtk) in EN.items():
    sc = slsum(f'base_encpt_{E}_final')
    if 'he_pass_only' in enlog.get(f'encpt_{E}_final', {}):
        sc['he_pass_only'] = enlog[f'encpt_{E}_final']['he_pass_only']
    row(f'pre:saga_encpt_{E}', FAM, 'saga_loop', SL, 'cpt', 'pre:saga_x24q@loop', sc,
        mixfeat(E, int(0.420e9), dict(teacher='N1/N2 Nemotron-3-Nano-30B NVFP4 (math, multistep, NLI, code, IF; sci MCQ, multihop, logic w/ thinking) + K Qwen3.6-35B-A3B NVFP4 (knowledge texts)', replay_share=round(1 - share, 3))),
        hp(lr=3e-5, emb_lr=2.25e-5, flat_lr=9e-6, router_bias_lr=3e-4, steps=400, tokens=int(0.420e9), workers=1, init='x24q, fresh optimizers', micro=16, accum=16),
        f'English 500M-token teacher-distillation CPT ({E}: {int(share * 100)}% distilled ({dtk / 1e6:.0f}M tok of 519M clean) / {int(round((1 - share) * 100))}% Mid-2 replay). GSM8K up (+3.4/+4.3), MMLU-Pro up (+0.9/+0.8), MMLU down (-1.17/-1.48), HumanEval collapses (34.76 -> 21.34 / 26.22; he_pass_only = HumanEval answers that are a bare pass stub). FAILS nonreg.',
        R(f'{RAW}/podM/opt/saga_loop/eval/base_encpt_{E}_final/summary.json') + ';' + R(f'{PX}/saga_loop_en_cpt.log') + ';' + R(f'{PX}/k_mix3_{E}.txt') + ';' + R(f'{RAW}/podM/opt/saga_loop/logs/nonreg_encpt_{E}_final.log'))
    for sfx, w in (('soup', 0.5), ('soup30', 0.3)):
        sc = slsum(f'base_encpt_{E}_{sfx}')
        if 'he_pass_only' in enlog.get(f'encpt_{E}_{sfx}', {}):
            sc['he_pass_only'] = enlog[f'encpt_{E}_{sfx}']['he_pass_only']
        row(f'pre:saga_encpt_{E}_{sfx}', FAM, 'saga_loop', SL, 'merge', None, sc, None, None,
            f'{E} final {w:g} + x24q {1 - w:g}. Soup restores HumanEval (and avg8) but MMLU stays -0.3 below x24q -> fails nonreg (MMLU tol 0.3).',
            R(f'{RAW}/podM/opt/saga_loop/eval/base_encpt_{E}_{sfx}/summary.json') + ';' + R(f'{RAW}/podM/opt/saga_loop/logs/nonreg_encpt_{E}_{sfx}.log'),
            merge=[[f'pre:saga_encpt_{E}', w], ['pre:saga_x24q@loop', 1 - w]])
MEM = 'memory:<MEMORY>'
for rid, sc, nt, h_ in (
        ('rope_thetag4e6_notrain', dict(mmlu=52.45, gsm8k=56.3), 'x24q with global-layer RoPE theta 1e5 -> 4e6, NO training. HumanEval unchanged (value not recorded).', hp(steps=0, tokens=0, rope=1, rope_theta_global=4e6)),
        ('rope_yarn32_notrain', dict(mmlu=52.49), 'x24q with YaRN x32, no training.', hp(steps=0, tokens=0, rope=1, rope_scaling='yarn x32')),
        ('rope_yarn8_notrain', dict(mmlu=53.29), 'x24q with YaRN x8 (32k), no training.', hp(steps=0, tokens=0, rope=1, rope_scaling='yarn x8'))):
    row(f'pre:saga_{rid}', FAM, 'saga_k', SL, 'rope', 'pre:saga_x24q@loop', sc, None, h_,
        nt + ' Measured on pod K (fast_mc / fulleval7b, same harness); source is the project memory note, raw logs not on pod M.', MEM)
row('pre:saga_k1_know_s2000', FAM, 'saga_k', SL, 'cpt', 'pre:saga_x24q@loop', dict(humaneval=1.8),
    feats(None, extra=dict(zh_share=0.40, other_lang_share=0.06)),
    hp(lr=1.5e-5, steps=2000, tokens=None, seq_len=16384, rope=1, rope_theta_global=4e6, workers=1),
    'Old K1 knowledge CPT (lc_train 16k, theta_g 4e6, pack_k2_16k / kmix: ~40% zh knowledge, ~45% en knowledge, multilingual ~6%, NuminaMath + FineMath, KodCode 480k, books, replay). HumanEval collapsed to 1.8 within 2000 steps (bare `pass` answers); GSM8K/MMLU losses attributed mostly to the theta change. Abandoned. Only HE recorded.',
    MEM + ';' + R(f'{H}/HANDOFF.md', '20-24') + ';' + R(f'{H}/audit/saga_podM_audit.md', 26))

# ---- epode v13-protocol rows for Saga merges (ev1120) -----------------------------------------------------------------------
V13 = 'epode_v13'
E11 = f'{REP}/evals_1121/ev1120/out'
def v13(nm, gnm=None):
    d = json.load(open(f'{E11}/{nm}.json'))['mc']
    s = dict(hellaswag=d['hellaswag'], arc_c=d['arc_challenge'], arc_e=d['arc_easy'], piqa=d['piqa'], winogrande=d['winogrande'], boolq=d['boolq'],
             openbookqa=d['openbookqa'], sciq=d['sciq'], avg8=d['avg8'], mmlu=d['mmlu'], mmlu_cloze=d['mmlu_cf'], ceval=d['ceval'], ceval_cloze=d['ceval_cf'])
    if gnm and os.path.exists(f'{E11}/{gnm}.json'):
        g = json.load(open(f'{E11}/{gnm}.json'))
        s.update(gsm8k=g['gsm8k'], mbpp=g['mbpp'], humaneval=g['humaneval_raw'], humaneval_raw=g['humaneval_raw'], humaneval_rstrip=g['humaneval_rstrip'])
    return s
v13src = lambda n: R(f'{E11}/{n}.json') + ';' + R(f'{E11}/summary.log')
row('pre:saga_v13_mxs', FAM, LINE, V13, 'merge', None, v13('saga_mxs_fa4', 'saga_mxs_gen_fa4'), None, None,
    'mxs in the Epode small-model protocol v13 (subset items: MMLU 2000, GSM8K 400, MBPP 200; FA4 attention). Reference for v13-protocol Saga rows.',
    v13src('saga_mxs_fa4'), merge=[['pre:saga_vx39', 0.5], ['pre:saga_mid39_ms3', 0.5]])
row('pre:saga_v13_xa11', FAM, LINE, V13, 'merge', None, v13('saga_xa11_fa4', 'saga_xa11_gen_fa4'), None, None, 'xa11 (mxs 1/2 + an11 1/2), v13 protocol.',
    v13src('saga_xa11_fa4'), merge=[['pre:saga_v13_mxs', 0.5], ['pre:saga_s3_an11', 0.5]])
for nm, gn in (('m41s14000', None), ('m41s15000', 'm41s15000_v13gen')):
    row(f'pre:saga_v13_{nm}', FAM, LINE, V13, 'midtrain', None, v13(f'{nm}_v13', gn), mixfeat('mid41'), m41hp(None),
        m41note + ' v13 protocol; m41s14000 has no gen row (OOM / missing).', v13src(f'{nm}_v13') + ';' + msrc('mid41'))
for nm in ('m41a14000', 'm41a15000'):
    st = int(nm[4:])
    row(f'pre:saga_v13_{nm}', FAM, LINE, V13, 'merge', None, v13(f'{nm}_v13', f'{nm}_v13gen'), None, None, f'Mean of Mid-2 {st - 2000}/{st - 1000}/{st}, v13 protocol.',
        v13src(f'{nm}_v13'), merge=[[f'pre:saga_m41s{st - 2000}', 1 / 3], [f'pre:saga_m41s{st - 1000}', 1 / 3], [f'pre:saga_m41s{st}', 1 / 3]])
for nm, mp, nt in (('x14m', [['pre:saga_v13_mxs', 0.5], ['pre:saga_v13_m41a14000', 0.5]], 'x14m = mxs 1/2 + m41a14000 1/2.'),
                   ('x14a', [['pre:saga_v13_xa11', 0.5], ['pre:saga_v13_m41a14000', 0.5]], 'x14a = xa11 1/2 + m41a14000 1/2.'),
                   ('x14b', None, 'x14b: 1/2 + 1/2 merge built with x14a/x14m (merge14.log); ingredients not documented locally (likely xba11-based, unverified).'),
                   ('x15m', [['pre:saga_v13_mxs', 0.5], ['pre:saga_v13_m41a15000', 0.5]], 'mxs 1/2 + m41a15000 1/2.'),
                   ('x15a', [['pre:saga_v13_xa11', 0.5], ['pre:saga_v13_m41a15000', 0.5]], 'xa11 1/2 + m41a15000 1/2.')):
    row(f'pre:saga_v13_{nm}', FAM, LINE, V13, 'merge', None, v13(f'{nm}_v13', f'{nm}_v13gen'), None, None, nt + ' v13 protocol.',
        v13src(f'{nm}_v13') + ';' + R(f'{REP}/evals_1121/ev1120/merge15.sh'), merge=mp)

# ---- Saga 2B dense distill (KD from Chat v5), scored with the chat-v2 eval ------------------------------------------------------
d2 = jl(f'{PX}/dense2b_rows.jsonl')[0]
kd = json.loads(open(f'{PX}/dense2b_kd_log_head.jsonl').readline())['args']
row('pre:saga2b_dense_kd_s500', 'saga2b', 'saga_chat', 'saga_chat_rows', 'cpt', 'sagachat:chat5_x24q',
    {k: d2[k] for k in ('avg8', 'mmlu', 'mmlu_pro', 'gsm8k', 'humaneval', 'humaneval_plus')},
    feats(None, extra=dict(dom_web=round(0.625 * 0.52, 4), dom_knowledge=round(0.625 * 0.18, 4), dom_code=round(0.625 * 0.15 + 0.125, 4),
                           dom_math=round(0.625 * 0.15, 4), dom_chat=0.25, teacher='Chat v5 (chat5_x24q step 111) + Coder v4 (coder4_x24q step 86)',
                           distill_share=1.0, rows=None)),
    hp(lr=kd['lr'], emb_lr=kd['emb_lr'], steps=500, tokens=None, warmup=kd['warmup'], loss='kd_kl (beta 0.5) + per-layer local reconstruction, ce_w 0', workers=1,
       planned_steps=kd['steps'], init='2.13B dense init from Chat v5 MoE (expert selection by kept energy, refit; f9216)'),
    'Saga 2B dense (1.85B params) knowledge distillation from Chat v5, step 500 of 4000 (in progress). Data: kdpack 736M-token text (dclm 30 / fwedu 22 / wiki 18 / stack-edu 15 / finemath 15; = 62.5% of each batch), pack_v5 chat 25%, pack_coder4 12.5% (shares approximate the micro-batch split). Teacher row is in the saga_chat records (Chat v5 avg8 70.95, MMLU 54.20, GSM8K 72.25, HE 31.1).',
    R(f'{PX}/dense2b_rows.jsonl') + ';' + R(f'{PX}/dense2b_kd_log_head.jsonl') + ';' + R(f'{H}/records_20261128/README.md', '136-139'))

# ================================================================================================ SMALL MODELS (protocol v13)
# ---- Note 0.5B: v13 pretraining (two workers, ~2.1M tok/step), decay 16000-20000; v14 mid-training stages ----------------
NF, NL = 'note0.5b', 'pretrain_v13'
def small(path):
    d = json.load(open(path)); m = d['mc']
    s = dict(hellaswag=m['hellaswag'], arc_c=m['arc_challenge'], arc_e=m['arc_easy'], piqa=m['piqa'], winogrande=m['winogrande'], boolq=m['boolq'],
             openbookqa=m['openbookqa'], sciq=m['sciq'], avg8=m['avg8'], mmlu=m['mmlu'], mmlu_cloze=m['mmlu_cf'], ceval=m['ceval'], ceval_cloze=m['ceval_cf'])
    for k, v in d.get('bpb', {}).items():
        s[f'bpb_{k}'] = v
    if d.get('bpb'):
        s['bpb'] = round(sum(d['bpb'].values()) / len(d['bpb']), 4)
    s['gsm8k'] = d.get('gsm8k'); s['mbpp'] = d.get('mbpp')
    return s, d
pv = None
for st in sorted(int(re.search(r'(\d+)', os.path.basename(f)).group(1)) for f in glob.glob(f'{REP}/v13_eval/step_*.json')):
    s, d = small(f'{REP}/v13_eval/step_{st}.json')
    s['humaneval'] = d.get('humaneval'); s['humaneval_raw'] = d.get('humaneval')
    if st == 20000:
        s['humaneval_rstrip'] = 4.27
    mk = 'v13' if st <= 16000 else 'v13d'
    dt = 2 * TPS * (st - pv) if pv else None
    row(f'pre:note_v13_s{st}', NF, NL, V13, 'pretrain', f'pre:note_v13_s{pv}' if pv else None, s, mixfeat(mk, dt),
        hp(lr=None, steps=(st - pv) if pv else st, tokens=dt, workers=2, optimizer='NorMuon cautious wd', schedule='WSD: stable to 16000, linear decay to 0 at 20000'),
        'Epode Note 0.5B base (v13, 491M total / 169M active MoE, 14 layers, 46 experts top-4). Protocol v13 subsets (MMLU 2000, GSM8K 400, HE 164 original prompts, MBPP 200); bpb = mean of 7 held-out domains (300 docs). '
        + ('Decay mix drops edu_zh/code_doc/infimath/megamath, dclm 16%->5%, wiki 10%->16%: wiki_zh/math_web/code_doc BPB rose.' if st > 16000 else 'Stable mix: knowledge 66 / code 17 / math 17.'),
        R(f'{REP}/v13_eval/step_{st}.json') + ';' + R(f'{REP}/v13_experiment_log.md', '34-96') + ';' + msrc(mk))
    pv = st
for st, f, prv in ((750, 'v14_mid_eval/step_750.json', 'pre:note_v13_s20000'), (1500, 'v14_mid_eval/step_1500.json', 'pre:note_mid1_s750')):
    s, d = small(f'{REP}/{f}')
    s['humaneval_rstrip'] = d.get('humaneval')
    if st == 1500:
        s['humaneval_raw'] = 12.20; s['humaneval'] = 12.20
    row(f'pre:note_mid1_s{st}', NF, NL, V13, 'midtrain', prv, s, feats(None, extra=dict(replay_share=0.40)),
        hp(steps=750, tokens=None, workers=2),
        'Note mid-training stage 1 (v14 mid, ~1.6B tokens per 750 steps): eval-template question data + 40% replay. MMLU letter +10 but cloze +2: mostly answer format. HumanEval original-prompt = humaneval / humaneval_raw, stripped = humaneval_rstrip (tokenizer boundary artefact).',
        R(f'{REP}/{f}') + ';' + R(f'{REP}/v14_plan.md', '65-71') + ';' + R(f'{REP}/timeline.md', 142))
for st, f, prv in ((500, 'v14_mid2_eval/step_500.json', 'pre:note_mid1_s1500'), (1000, 'v14_mid2_eval/step_1000.json', 'pre:note_mid2_s500')):
    s, d = small(f'{REP}/{f}')
    s['humaneval'] = d.get('humaneval_raw'); s['humaneval_raw'] = d.get('humaneval_raw'); s['humaneval_rstrip'] = d.get('humaneval_rstrip')
    row(f'pre:note_mid2_s{st}', NF, NL, V13, 'midtrain', prv, s, None, hp(steps=500, tokens=None, workers=2),
        'Note mid-training stage 2 (OpenScience questions etc.; mix not recorded locally). Step 1000 = released Epode Note 0.5B (avg8 59.04). OpenScience questions did not move MMLU.',
        R(f'{REP}/{f}') + ';' + R(f'{REP}/v14_plan.md', '79-85'))

# ---- Verse 1B: v14 1B pretraining (two workers), mid15 -------------------------------------------------------------------------
VF, VL = 'verse1.1b', 'pretrain_v14'
pv = None
for st in sorted(int(re.search(r'(\d+)', os.path.basename(f)).group(1)) for f in glob.glob(f'{REP}/v14_1b_eval/step_*.json')):
    s, d = small(f'{REP}/v14_1b_eval/step_{st}.json')
    s['humaneval'] = d.get('humaneval_raw'); s['humaneval_raw'] = d.get('humaneval_raw'); s['humaneval_rstrip'] = d.get('humaneval_rstrip')
    row(f'pre:verse_s{st}', VF, VL, V13, 'pretrain', f'pre:verse_s{pv}' if pv else None, s, mixfeat('v14'),
        hp(steps=(st - pv) if pv else st, tokens=None, workers=2, schedule='WSD, decay from 19200 to 24000 (~50B tokens total)'),
        'Epode Verse 1B (v14 config A, 1.12B total / 0.31B active). Stable mix: knowledge text 58%, question form 6%, code 13.5%, math 13.5%, Chinese 6%, reasoning 1%.',
        R(f'{REP}/v14_1b_eval/step_{st}.json') + ';' + R(f'{REP}/PROGRESS_20261108.md', '101-106') + ';' + msrc('v14'))
    pv = st
row('pre:verse_s24000', VF, VL, V13, 'pretrain', 'pre:verse_s16000', dict(avg8=61.53, mmlu=41.10, mmlu_cloze=34.90, humaneval_raw=15.85, humaneval=15.85),
    mixfeat('v14d'), hp(steps=8000, tokens=None, workers=2, schedule='stable to 19200 then decay (question form/instructions 30% in decay mix)'),
    'End of Verse pretraining (SDPA run of the same evaluator; model-card run 61.62). Interval 16000-19200 stable mix, 19200-24000 decay mix (data = decay mix).',
    R(f'{REP}/family_evidence_1120.md', 55) + ';' + R(f'{REP}/timeline.md', 147) + ';' + msrc('v14d'))
row('pre:verse_avg_23k24k', VF, VL, V13, 'merge', None, dict(avg8=62.14), None, None, 'Average of steps 23000 + 24000 (end of decay): +0.61 over step 24000.',
    R(f'{REP}/family_evidence_1120.md', 84), merge=[['pre:verse_s23000', 0.5], ['pre:verse_s24000', 0.5]])
row('pre:verse_mid15_s2000', VF, VL, V13, 'midtrain', 'pre:verse_s24000', dict(avg8=63.28, mmlu=43.25, mmlu_cloze=35.45, humaneval_raw=16.46, humaneval=16.46),
    None, hp(lr=3e-4, steps=2000, tokens=int(4.2e9), warmup=100, schedule='linear to 0', workers=2),
    'Verse mid15 (released Epode Verse 1B; FA4 run 63.18): 2000 steps = 8% of pretraining; top-half general web was the HellaSwag lever; an MBPP answer template leaked into docstring completion (HE 2.4 at step 500, fixed by cutting the set 2.5% -> 0.6% at the step-750 restart). Exact mix not recorded locally.',
    R(f'{REP}/family_evidence_1120.md', 56) + ';' + R(f'{REP}/mid39_data.md', 117) + ';' + R(f'{REP}/family_evidence_1120.md', '104-106'))
row('pre:verse_mid15_avg_1750_2000', VF, VL, V13, 'merge', None, dict(avg8=63.06), None, None,
    'Average of mid15 steps 1750 + 2000: -0.22 vs step 2000 (LR already 0: averaging hurt).', R(f'{REP}/family_evidence_1120.md', 85),
    merge=[['pre:verse_mid15_s1750', 0.5], ['pre:verse_mid15_s2000', 0.5]])

# ---- Canto 3.3B: E06 mid16 (two-pod) and soups --------------------------------------------------------------------------------
CF, CL = 'canto3.3b', 'pretrain_e06'
CD = f'{REP}/e06_mid16_eval'
def canto(n):
    s, d = small(f'{CD}/{n}.json')
    s['humaneval'] = d['humaneval_raw']; s['humaneval_raw'] = d['humaneval_raw']; s['humaneval_rstrip'] = d['humaneval_rstrip']
    return s
row('pre:canto_e06_base', CF, CL, V13, 'base', None, canto('baseline'), None, None,
    'E06 3.3B MoE (Keyframe 3B, 3.30B total / 0.87B active; final.pt is an SFT checkpoint of the 108.6B-token base). Protocol v13 KV decoder.',
    R(f'{CD}/baseline.json') + ';' + R(f'{CD}/README.md', '8'))
pv = 'pre:canto_e06_base'; ps = 0
for st in (500, 1000, 1500, 2000):
    row(f'pre:canto_mid16_s{st}', CF, CL, V13, 'midtrain', pv, canto(f'step{st}'), mixfeat('e06'), hp(steps=st - ps, tokens=None, workers=2),
        'Canto mid16 (e06mid16x2, two DiLoCo pods), mix v16: web 19%, knowledge 31%, commonsense 13%, MMLU-format QA 13%, verified math 10%, code 13% (code_he docstring layout raised to .045 at a step-500 resume after HE raw -11.6), zh/instr 5%.'
        + (' Resume from step 500 with code15_mbpp .008->.005, code_he .03->.045, msol16o_gsm .01->.015.' if st == 1000 else ''),
        R(f'{CD}/step{st}.json') + ';' + R(f'{CD}/README.md', '6-16') + ';' + msrc('e06'))
    pv, ps = f'pre:canto_mid16_s{st}', st
row('pre:canto_soup_1000_2000', CF, CL, V13, 'merge', None, canto('soup_1000_2000'), None, None,
    'Released Epode Canto 3.3B: uniform fp32 average of mid16 steps 1000 + 2000 (+2.60 avg8, +5.5 GSM8K, +13 MBPP over E06).',
    R(f'{CD}/soup_1000_2000.json'), merge=[['pre:canto_mid16_s1000', 0.5], ['pre:canto_mid16_s2000', 0.5]])
row('pre:canto_soup_1000_1500_2000', CF, CL, V13, 'merge', None, canto('soup_1000_1500_2000'), None, None, 'Average of 1000/1500/2000.',
    R(f'{CD}/soup_1000_1500_2000.json'), merge=[['pre:canto_mid16_s1000', 1 / 3], ['pre:canto_mid16_s1500', 1 / 3], ['pre:canto_mid16_s2000', 1 / 3]])

# ---- v12 500M multimodal run (stopped at ~5800) ----------------------------------------------------------------------------------
v12 = json.load(open(f'{REP}/eval_v12_steps.json'))
pv = None
for st in (3000, 4500, 5500):
    e = v12[f'step_{st}']; m = e['mc']['mc']
    s = dict(hellaswag=m['hellaswag'], arc_c=m['arc_challenge'], arc_e=m['arc_easy'], piqa=m['piqa'], winogrande=m['winogrande'], boolq=m['boolq'],
             openbookqa=m['openbookqa'], sciq=m['sciq'], avg8=m['avg8'], mmlu=m['mmlu'], mmlu_cloze=m['mmlu_cf'], ceval=m['ceval'], ceval_cloze=m['ceval_cf'])
    b = e['mc']['bpb']; s.update({f'bpb_{k}': v for k, v in b.items()}); s['bpb'] = round(sum(b.values()) / len(b), 4)
    if 'code' in e:
        s.update(humaneval=e['code']['humaneval'], mbpp=e['code']['mbpp'], gsm8k=e['gsm']['gsm8k'], math500=e['math']['math500'])
    s.update(mmau=e['mmau']['mmau']['matched'], mmmu=e['mmmu']['mmmu']['matched'])
    row(f'pre:v12mm_s{st}', 'other', 'pretrain_v12mm', 'v12mm_eval', 'pretrain', f'pre:v12mm_s{pv}' if pv else None, s, None,
        hp(steps=(st - pv) if pv else st, tokens=None, workers=2),
        'Keyframe v12 500M native multimodal MoE (pods A+B); stopped at ~5800 because held-out BPB got worse 4500 -> 5500 while train loss fell. Mix not recorded locally.',
        R(f'{REP}/eval_v12_steps.json') + ';' + R(f'{REP}/timeline.md', 136))
    pv = st

# ------------------------------------------------------------------------------------------------ write
ids = [r['run_id'] for r in ROWS]
idset = set(ids)
def fix(ref):
    if ref and ref not in idset and ref.startswith('pre:saga_') and 'pre:saga_fm_' + ref[9:] in idset:
        return 'pre:saga_fm_' + ref[9:]
    return ref
for r in ROWS:
    r['parent'] = fix(r['parent'])
    if r['merge_parents']:
        r['merge_parents'] = [[fix(a), round(w, 6)] for a, w in r['merge_parents']]
dup = {i for i in ids if ids.count(i) > 1}
assert not dup, dup
with open(OUT, 'w') as f:
    for r in ROWS:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(len(ROWS), 'rows ->', OUT)
