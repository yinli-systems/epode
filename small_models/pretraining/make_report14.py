#!/usr/bin/env python3
"""Static SVG charts for the progress report (no plotting library; GitHub renders the SVGs inline).

Inputs : results/data/train_500m.json (500M train loss + held-out BPB, all four stages), reports/v13_eval/*.json,
         reports/v14_mid_eval/*.json, reports/v14_mid2_eval/*.json, results/data/baselines14.json, results/data/train_1b.json
Outputs: results/charts/*.svg
Colors : categorical slots 1-3 in fixed order (blue, orange, aqua); references in gray; text in text tokens.
usage: make_report14.py
"""
import glob, json, math, os

OUT = 'reports/charts'
C1, C2, C3, GRAY = '#2a78d6', '#eb6834', '#1baf7a', '#9a9994'
INK, INK2, MUTED, GRID, AXIS, BAND, SURF = '#0b0b0b', '#52514e', '#7a7974', '#e6e5e1', '#bdbcb7', '#f3f2ef', '#fcfcfb'
FONT = 'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,PingFang SC,Noto Sans SC,sans-serif"'


def esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def nice_ticks(lo, hi, n=5):
    step = (hi - lo) / n
    m = 10 ** math.floor(math.log10(step))
    f = next(f for f in (1, 2, 2.5, 5, 10) if f * m >= step) * m
    v, out = math.ceil(lo / f) * f, []
    while v <= hi + 1e-9:
        out.append(round(v, 6)); v += f
    return out


def fmt(v):
    return f'{v:g}' if abs(v) >= 1 or v == 0 else f'{v:.2f}'.rstrip('0')


class Panel:
    """One plot area inside an SVG: x/y scales, grid, axes, stage bands, lines, points, labels."""
    def __init__(self, svg, x, y, w, h, xr, yr, title='', xlabel='', ylabel=''):
        self.s, self.x, self.y, self.w, self.h, self.xr, self.yr = svg, x, y, w, h, xr, yr
        self.title, self.xlabel, self.ylabel = title, xlabel, ylabel

    def X(self, v):
        return self.x + (v - self.xr[0]) / (self.xr[1] - self.xr[0]) * self.w

    def Y(self, v):
        return self.y + self.h - (v - self.yr[0]) / (self.yr[1] - self.yr[0]) * self.h

    def frame(self, xt=None, yt=None):
        a = self.s.append
        if self.title:
            a(f'<text x="{self.x}" y="{self.y - 10}" font-size="13" font-weight="600" fill="{INK}">{esc(self.title)}</text>')
        for t in (yt or nice_ticks(*self.yr)):
            if self.yr[0] <= t <= self.yr[1]:
                yy = self.Y(t)
                a(f'<line x1="{self.x}" x2="{self.x + self.w}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
                a(f'<text x="{self.x - 6}" y="{yy + 4:.1f}" font-size="11" fill="{MUTED}" text-anchor="end">{fmt(t)}</text>')
        for t in (xt or nice_ticks(*self.xr)):
            if self.xr[0] <= t <= self.xr[1]:
                xx = self.X(t)
                a(f'<text x="{xx:.1f}" y="{self.y + self.h + 16}" font-size="11" fill="{MUTED}" text-anchor="middle">{fmt(t)}</text>')
        a(f'<line x1="{self.x}" x2="{self.x + self.w}" y1="{self.y + self.h}" y2="{self.y + self.h}" stroke="{AXIS}" stroke-width="1"/>')
        if self.xlabel:
            a(f'<text x="{self.x + self.w / 2}" y="{self.y + self.h + 32}" font-size="11" fill="{INK2}" text-anchor="middle">{esc(self.xlabel)}</text>')
        if self.ylabel:
            a(f'<text x="{self.x - 38}" y="{self.y + self.h / 2}" font-size="11" fill="{INK2}" text-anchor="middle" '
              f'transform="rotate(-90 {self.x - 38} {self.y + self.h / 2})">{esc(self.ylabel)}</text>')

    def bands(self, stages):
        for i, (name, lo, hi) in enumerate(stages):
            if i % 2:
                self.s.append(f'<rect x="{self.X(lo):.1f}" y="{self.y}" width="{self.X(hi) - self.X(lo):.1f}" height="{self.h}" fill="{BAND}"/>')
            self.s.append(f'<text x="{(self.X(lo) + self.X(hi)) / 2:.1f}" y="{self.y + 12}" font-size="10" fill="{MUTED}" text-anchor="middle">{esc(name)}</text>')

    def line(self, pts, color, width=2, dash=None):
        pts = [(a, b) for a, b in pts if b is not None and self.yr[0] <= b <= self.yr[1] and self.xr[0] <= a <= self.xr[1]]
        if len(pts) < 2:
            return
        d = ' '.join(f'{"M" if i == 0 else "L"}{self.X(a):.1f},{self.Y(b):.1f}' for i, (a, b) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ''
        self.s.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{da}/>')

    def points(self, pts, color, r=3.5):
        for a, b in pts:
            if b is not None and self.yr[0] <= b <= self.yr[1]:
                self.s.append(f'<circle cx="{self.X(a):.1f}" cy="{self.Y(b):.1f}" r="{r}" fill="{color}" stroke="{SURF}" stroke-width="2"/>')

    def hline(self, v, color, label, below=False, dash='5 4'):
        if self.yr[0] <= v <= self.yr[1]:
            yy = self.Y(v)
            self.s.append(f'<line x1="{self.x}" x2="{self.x + self.w}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{color}" stroke-width="1.5" stroke-dasharray="{dash}"/>')
            self.s.append(f'<text x="{self.x + 4}" y="{yy + (12 if below else -4):.1f}" font-size="10" fill="{INK2}">{esc(label)}</text>')

    def label(self, a, b, text, dx=6, dy=4, anchor='start', weight='400'):
        self.s.append(f'<text x="{self.X(a) + dx:.1f}" y="{self.Y(b) + dy:.1f}" font-size="11" fill="{INK}" font-weight="{weight}" text-anchor="{anchor}">{esc(text)}</text>')


def legend(svg, x, y, items):
    for i, (color, text, dash) in enumerate(items):
        xx = x + i * 170
        da = f' stroke-dasharray="{dash}"' if dash else ''
        svg.append(f'<line x1="{xx}" x2="{xx + 22}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="2.5"{da}/>')
        svg.append(f'<text x="{xx + 28}" y="{y + 4}" font-size="11" fill="{INK2}">{esc(text)}</text>')


def write(name, w, h, body, title, subtitle=''):
    head = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" {FONT}>',
            f'<rect width="{w}" height="{h}" fill="{SURF}"/>',
            f'<text x="24" y="28" font-size="16" font-weight="650" fill="{INK}">{esc(title)}</text>']
    if subtitle:
        head.append(f'<text x="24" y="47" font-size="12" fill="{INK2}">{esc(subtitle)}</text>')
    open(f'{OUT}/{name}', 'w').write('\n'.join(head + body + ['</svg>']))
    print('wrote', name)


def smooth(pts, k=5):
    out = []
    for i in range(len(pts)):
        win = pts[max(0, i - k + 1):i + 1]
        out.append((pts[i][0], sum(b for _, b in win) / len(win)))
    return out


def stages_500m(B):
    return [('v13 stable', 0, B['decay']), ('v13 decay', B['decay'], B['mid1']), ('mid 1', B['mid1'], B['mid2']), ('mid 2', B['mid2'], B['end'])]


def chart_500m_loss(D):
    B = D['bounds']; body = []
    lo = min(r[3] for w in ('w0', 'w1') for r in D['train'][w])
    p = Panel(body, 70, 80, 860, 330, (0, B['end']), (math.floor(lo * 10) / 10 - .05, 3.4), xlabel='training tokens (B, both workers)', ylabel='train loss (nats)')
    p.frame(); p.bands(stages_500m(B))
    for wk, col in (('w0', C1), ('w1', C2)):
        pts = [(r[0], r[3]) for r in D['train'][wk]]
        p.line(smooth(pts), col, 1.6)
    legend(body, 70, 452, [(C1, 'worker 0 (pod B)', None), (C2, 'worker 1 (pod A)', None)])
    write('500m_train_loss.svg', 960, 475, body, '500M MoE: training loss, all four stages',
          'v13 pretraining (stable + decay, 41.9B tokens) then two mid-training recipes; 5-point moving average of the 50-step log')


def chart_500m_bpb(D):
    B = D['bounds']; ev = D['evals']; doms = sorted(ev[0]['bpb']); body = []
    cols, pw, ph = 4, 205, 150
    for i, dom in enumerate(doms):
        vals = [e['bpb'][dom] for e in ev]
        lo, hi = min(vals), max(vals); pad = (hi - lo) * .12 or .05
        x0, y0 = 60 + (i % cols) * (pw + 45), 90 + (i // cols) * (ph + 70)
        p = Panel(body, x0, y0, pw, ph, (0, B['end']), (lo - pad, hi + pad), title=dom)
        p.frame(xt=[0, 20, 40], yt=nice_ticks(lo - pad, hi + pad, 3))
        for name, a, b in stages_500m(B)[1::2]:
            body.append(f'<rect x="{p.X(a):.1f}" y="{p.y}" width="{p.X(b) - p.X(a):.1f}" height="{p.h}" fill="{BAND}"/>')
        pts = [(e['tok'], e['bpb'][dom]) for e in ev]
        p.line(pts, C1); p.points(pts, C1, 3)
        p.label(pts[-1][0], pts[-1][1], f'{pts[-1][1]:.3f}', dx=-4, dy=-8, anchor='end', weight='600')
    body.append(f'<text x="60" y="{90 + 2 * (ph + 70) - 20}" font-size="11" fill="{INK2}">x: training tokens (B). Shaded: v13 decay and mid 2. Lower is better.</text>')
    write('500m_val_bpb.svg', 1000, 90 + 2 * (ph + 70), body, '500M MoE: held-out bits per byte by domain',
          '300 held-out documents per domain, first 6000 characters each, every evaluation from 4.2B to 47.2B tokens')


def evals_500m():
    rows = []
    for d, stage, tok0, per in (('reports/v13_eval', 'v13', 0, 2.097e-3), ('reports/v14_mid_eval', 'mid1', 41.94, 2.097e-3),
                                ('reports/v14_mid2_eval', 'mid2', 45.09, 2.097e-3)):
        for f in glob.glob(f'{d}/step_*.json'):
            s = int(os.path.basename(f)[5:-5]); r = json.load(open(f))
            rows.append(dict(stage=stage, step=s, tok=tok0 + s * per, **r['mc'], gsm8k=r.get('gsm8k'), mbpp=r.get('mbpp'),
                             he=r.get('humaneval_raw', r.get('humaneval'))))
    return sorted(rows, key=lambda r: r['tok'])


REF = [('SmolLM2-360M', 'HuggingFaceTB__SmolLM2-360M'), ('Qwen2.5-0.5B', 'Qwen__Qwen2.5-0.5B'), ('LFM2-350M', 'LiquidAI__LFM2-350M')]


def chart_500m_scores(D, base):
    B = D['bounds']; rows = evals_500m(); body = []
    specs = [('avg8', 'avg8 (ARC-C/E, BoolQ, HellaSwag, OBQA, PIQA, SciQ, WinoGrande)', (44, 64)), ('mmlu', 'MMLU (0-shot letter, 2,000 questions)', (20, 56)),
             ('gsm8k', 'GSM8K (400 problems)', (0, 55)), ('he', 'HumanEval pass@1 (raw prompt)', (0, 32))]
    for i, (key, title, yr) in enumerate(specs):
        x0, y0 = 70 + (i % 2) * 470, 95 + (i // 2) * 270
        p = Panel(body, x0, y0, 400, 190, (0, B['end']), yr, title=title)
        p.frame(xt=[0, 10, 20, 30, 40])
        for name, a, b in stages_500m(B)[1::2]:
            body.append(f'<rect x="{p.X(a):.1f}" y="{p.y}" width="{p.X(b) - p.X(a):.1f}" height="{p.h}" fill="{BAND}"/>')
        ref_key = {'he': 'humaneval_raw'}.get(key, key)
        refs = []
        for label, k in REF[:2]:
            bk = base.get(k, {})
            v = bk.get(ref_key) if key != 'he' else max([x for x in (bk.get('humaneval_raw'), bk.get('humaneval_rstrip'), bk.get('humaneval')) if x is not None], default=None)
            if v is not None:
                refs.append((v, label))
        refs.sort(reverse=True)
        for i, ((v, label), dash) in enumerate(zip(refs, ('5 4', '2 3'))):
            p.hline(v, GRAY, f'{label} {v:.1f}', below=(i == 1 and abs(refs[0][0] - v) < (p.yr[1] - p.yr[0]) * .08), dash=dash)
        pts = [(r['tok'], r.get(key)) for r in rows if r.get(key) is not None]
        p.line(pts, C1); p.points(pts, C1, 3)
        if pts:
            p.label(pts[-1][0], pts[-1][1], f'{pts[-1][1]:.1f}', dx=-8, dy=16, anchor='end', weight='650')
    body.append(f'<text x="70" y="{95 + 2 * 270 - 30}" font-size="11" fill="{INK2}">x: training tokens (B). Shaded: v13 decay and mid 2. '
                'Gray dashed: public models scored with the same prompts and items.</text>')
    write('500m_scores.svg', 960, 95 + 2 * 270 - 10, body, '500M MoE: benchmark scores through training',
          'Same items, prompts and scoring for every checkpoint and every reference model')


def chart_baselines(base, ours, max_params, fname, title):
    """avg8 and MMLU bars for every public model at or under max_params total parameters, plus ours; one order (avg8)."""
    rows = [(v['avg8'], v['mmlu'], k.split('__')[-1], v.get('params') or 0, False) for k, v in base.items()
            if v.get('avg8') is not None and '@' not in k and 0 < (v.get('params') or 0) <= max_params]
    rows += [(a8, mm, name, 0, True) for name, a8, mm in ours]
    rows.sort(key=lambda r: -r[0])
    body, bh = [], 21
    cols = [(0, 'avg8', 300, 44, 68), (1, 'MMLU', 650, 20, 58)]
    for ci, label, x0, lo, hi in cols:
        w = 250
        X = lambda v, x0=x0, lo=lo, hi=hi: x0 + (max(v, lo) - lo) / (hi - lo) * w
        body.append(f'<text x="{x0}" y="70" font-size="13" font-weight="600" fill="{INK}">{label}</text>')
        for t in range(lo, hi + 1, 4 if label == 'avg8' else 6):
            body.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="80" y2="{80 + len(rows) * bh}" stroke="{GRID}"/>')
            body.append(f'<text x="{X(t):.1f}" y="{94 + len(rows) * bh}" font-size="10" fill="{MUTED}" text-anchor="middle">{t}</text>')
        for i, r in enumerate(rows):
            v, y, mine = r[ci], 80 + i * bh, r[4]
            body.append(f'<rect x="{x0}" y="{y + 4}" width="{X(v) - x0:.1f}" height="{bh - 8}" rx="3" fill="{C2 if mine else C1}"/>')
            body.append(f'<text x="{X(v) + 5:.1f}" y="{y + bh - 6}" font-size="10" fill="{INK2}">{v:.1f}</text>')
    for i, r in enumerate(rows):
        pl = f'  ({r[3] / 1e9:.2f}B)' if r[3] else ''
        body.append(f'<text x="{290}" y="{80 + i * bh + bh - 6}" font-size="11" fill="{INK}" text-anchor="end" font-weight="{650 if r[4] else 400}">{esc(r[2] + pl)}</text>')
    legend(body, 300, 118 + len(rows) * bh, [(C1, 'public base model', None), (C2, 'Keyframe (ours)', None)])
    write(fname, 960, 140 + len(rows) * bh, body, title,
          'Scored by our harness with identical items and prompts; total parameters (incl. embeddings) in parentheses; sorted by avg8')


def chart_1b(T, D500):
    body = []
    per = 1.0486e-3                                   # B tokens per step per worker (256 rows x 4096)
    w0 = [(r[0] * per * 2, r[1]) for r in T['w0'] if r[0] >= 20]
    w1 = [(r[0] * per * 2, r[1]) for r in T['w1'] if r[0] >= 20]
    xmax = max(w0[-1][0], w1[-1][0]) * 1.03
    ref = [(r[0], r[3]) for r in D500['train']['w0'] if r[1] == 'v13' and r[0] <= xmax]
    p = Panel(body, 70, 80, 560, 300, (0, xmax), (2.0, 4.5), title='training loss vs tokens', xlabel='training tokens (B, both workers)', ylabel='train loss (nats)')
    p.frame()
    p.line(smooth(ref, 3), GRAY, 1.8, '5 4'); p.line(smooth(w0, 3), C1, 1.8); p.line(smooth(w1, 3), C2, 1.8)
    legend(body, 70, 425, [(C1, '1B worker 0', None), (C2, '1B worker 1', None), (GRAY, '500M v13 (same tokenizer)', '5 4')])
    steps0 = [(r[0], r[2] / 1e3) for r in T['w0'] if r[2] and r[2] > 2e5]
    steps1 = [(r[0], r[2] / 1e3) for r in T['w1'] if r[2] and r[2] > 2e5]
    q = Panel(body, 700, 80, 300, 120, (0, max(r[0] for r in T['w0']) * 1.03), (290, 340), title='throughput per GPU (K tok/s)')
    q.frame(yt=[300, 320, 340]); q.line(steps0, C1, 1.4); q.line(steps1, C2, 1.4)
    cv0 = [(r[0], r[3]) for r in T['w0'] if r[3] is not None]
    cv1 = [(r[0], r[3]) for r in T['w1'] if r[3] is not None]
    r_ = Panel(body, 700, 260, 300, 120, (0, max(r[0] for r in T['w0']) * 1.03), (0, 0.8), title='expert load imbalance (router CV, max layer)', xlabel='step')
    r_.frame(yt=[0, .2, .4, .6, .8]); r_.line(cv0, C1, 1.4); r_.line(cv1, C2, 1.4)
    write('1b_training.svg', 1040, 445, body, '1B MoE (in progress): loss, throughput, expert balance',
          f'config A: d1280, 16 layers, 48 experts top-4, 1.12B total / 311M active; two DiLoCo workers; latest step {T["w0"][-1][0]}')


LABELED = {'SmolLM2-360M', 'LFM2-350M', 'Qwen3-0.6B', 'h2o-danube3-500m', 'Qwen2.5-0.5B', 'pythia-410m', 'SmolLM2-135M',
           'OLMoE-1B-7B-0125', 'Qwen3-1.7B', 'Baguettotron', 'granite-3.0-1b-a400m', 'TinyLlama_v1.1', 'OLMo-2-0425-1B'}
SHORT = lambda k: k.split('__')[-1].replace('-Base', '').replace('-base', '').replace('-Pretrain', '')


def budget_rows(base, ours_scores, extra=()):
    """(name, compute FLOPs = 6 * active params * tokens, tokens, active, avg8, mmlu, moe, ours) for every model with a stated budget."""
    B = json.load(open('results/data/train_budget.json'))
    rows = []
    for k, m in B['models'].items():
        if k in base and base[k].get('avg8') is not None and (base[k].get('params') or 0) <= 1.2e9:
            rows.append((SHORT(k), 6 * m['active'] * m['tokens'], m['tokens'], m['active'], base[k]['avg8'], base[k]['mmlu'], m['moe'], False))
    for name, m in B['ours'].items():
        a8, mm = ours_scores[name]
        rows.append((name, 6 * m['active'] * m['tokens'], m['tokens'], m['active'], a8, mm, True, True))
    for name, tok, act, a8, mm in extra:          # 1B checkpoints evaluated so far
        rows.append((name, 6 * act * tok, tok, act, a8, mm, True, True))
    return rows


def chart_budget(rows):
    """avg8 and MMLU against training compute, log x. Two panels, one axis each; ours in orange, MoE as diamonds."""
    body = []
    lx = lambda v: math.log10(v)
    xr = (19.3, 23.3)
    for i, (key, title, yr) in enumerate((('avg8', 'avg8 vs training compute', (44, 70)), ('mmlu', 'MMLU vs training compute', (20, 64)))):
        p = Panel(body, 80 + i * 520, 95, 440, 400, xr, yr, title=title, xlabel='training compute, FLOPs (6 x active params x tokens, log scale)',
                  ylabel=key)
        p.frame(xt=[20, 21, 22, 23])
        labels = []
        for name, flops, tok, act, a8, mm, moe, mine in rows:
            v = a8 if key == 'avg8' else mm
            X, Y = p.X(lx(flops)), p.Y(v)
            col = C2 if mine else C1
            if moe:
                body.append(f'<path d="M{X:.1f},{Y - 6:.1f} L{X + 6:.1f},{Y:.1f} L{X:.1f},{Y + 6:.1f} L{X - 6:.1f},{Y:.1f} Z" fill="{col}" stroke="{SURF}" stroke-width="2"/>')
            else:
                body.append(f'<circle cx="{X:.1f}" cy="{Y:.1f}" r="5" fill="{col}" stroke="{SURF}" stroke-width="2"/>')
            if mine or name in LABELED:
                labels.append([Y, X, f'{name} {v:.1f}', mine])
        labels.sort()                      # nudge labels apart vertically, keep them right of their point
        placed = []
        for lab in labels:
            y = lab[0]
            for py, px in placed:
                if abs(px - lab[1]) < 170 and abs(py - y) < 12:
                    y = py + 12
            placed.append((y, lab[1]))
            anchor, dx = ('end', -9) if lab[1] > p.x + p.w - 120 else ('start', 9)
            body.append(f'<text x="{lab[1] + dx:.1f}" y="{y + 4:.1f}" font-size="10" fill="{INK if lab[3] else INK2}" '
                        f'font-weight="{650 if lab[3] else 400}" text-anchor="{anchor}">{esc(lab[2])}</text>')
    body = [b.replace('>20<', '>1e20<').replace('>21<', '>1e21<').replace('>22<', '>1e22<').replace('>23<', '>1e23<') if 'text-anchor="middle"' in b else b for b in body]
    legend(body, 80, 545, [(C2, 'Keyframe (ours)', None), (C1, 'public base model', None)])
    body.append(f'<text x="420" y="549" font-size="11" fill="{INK2}">circle: dense; diamond: MoE (compute uses active parameters)</text>')
    write('budget_vs_score.svg', 1060, 570, body, 'Capability per training budget',
          'Every model scored by our harness on identical items; budgets as stated by the authors; models without a stated token count are left out')


def evals_1b():
    out = []
    for f in glob.glob('reports/v14_1b_eval/step_*.json'):
        s = int(os.path.basename(f)[5:-5]); r = json.load(open(f))
        out.append(dict(step=s, tok=s * 2.0972e-3, **r['mc'], gsm8k=r.get('gsm8k'), mbpp=r.get('mbpp'), he=r.get('humaneval_raw')))
    return sorted(out, key=lambda r: r['tok'])


def chart_1b_scores(base):
    """1B scores against tokens, with the 500M (v13 pretraining) at the same token counts and Pythia-1B at a matched checkpoint."""
    e1, e5 = evals_1b(), [r for r in evals_500m() if r['stage'] == 'v13']
    py = base.get('EleutherAI__pythia-1b@step14000', {})
    refs = [('LFM2-1.2B (10T tok)', 'LiquidAI__LFM2-1.2B'), ('MiniCPM5-1B', 'openbmb__MiniCPM5-1B'),
            ('Pythia-1B final (300B)', 'EleutherAI__pythia-1b')]
    specs = [('avg8', 'avg8', (44, 68)), ('mmlu', 'MMLU (0-shot letter, 2,000 questions)', (20, 58)), ('gsm8k', 'GSM8K', (0, 55)), ('he', 'HumanEval pass@1 (raw prompt)', (0, 25))]
    body, xmax = [], 52
    for i, (key, title, yr) in enumerate(specs):
        p = Panel(body, 70 + (i % 2) * 470, 95 + (i // 2) * 270, 400, 190, (0, xmax), yr, title=title)
        p.frame(xt=[0, 10, 20, 30, 40, 50])
        for j, (label, k) in enumerate(refs):
            bk = base.get(k, {})
            v = max([x for x in (bk.get('humaneval_raw'), bk.get('humaneval_rstrip'), bk.get('humaneval')) if x is not None], default=None) if key == 'he' else bk.get(key)
            if v is not None and yr[0] <= v <= yr[1]:
                yy = p.Y(v)
                body.append(f'<line x1="{p.x}" x2="{p.x + p.w}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{GRAY}" stroke-width="1.2" stroke-dasharray="{("5 4", "2 3", "8 3")[j]}"/>')
                body.append(f'<text x="{p.x + p.w - 4}" y="{yy - 4:.1f}" font-size="10" fill="{INK2}" text-anchor="end">{esc(label)} {v:.1f}</text>')
        p5 = [(r['tok'], r.get(key)) for r in e5 if r.get(key) is not None and r['tok'] <= xmax]
        p.line(p5, C2, 1.6); p.points(p5, C2, 2.5)
        p1 = [(r['tok'], r.get(key)) for r in e1 if r.get(key) is not None]
        p.line(p1, C1, 2.2); p.points(p1, C1, 3.5)
        if p1:
            p.label(p1[-1][0], p1[-1][1], f'{p1[-1][1]:.1f}', dx=8, dy=4, weight='650')
        pv = py.get('humaneval_raw' if key == 'he' else key)
        if pv is not None:
            X, Y = p.X(29.36), p.Y(pv)
            body.append(f'<rect x="{X - 5:.1f}" y="{Y - 5:.1f}" width="10" height="10" fill="{GRAY}" stroke="{SURF}" stroke-width="2"/>')
    legend(body, 70, 95 + 2 * 270 - 32, [(C1, 'Keyframe 1B (in progress)', None), (C2, 'Keyframe 500M v13 pretraining', None)])
    body.append(f'<rect x="490" y="{95 + 2 * 270 - 37}" width="10" height="10" fill="{GRAY}"/>')
    body.append(f'<text x="506" y="{95 + 2 * 270 - 28}" font-size="11" fill="{INK2}">Pythia-1B at step 14000 (29.4B tokens)</text>')
    body.append(f'<text x="70" y="{95 + 2 * 270 - 10}" font-size="11" fill="{INK2}">Dashed: public 1B-class models, fully trained, scored with the same harness.</text>')
    write('1b_scores.svg', 960, 95 + 2 * 270 + 5, body, '1B MoE: benchmark scores against training tokens',
          'Same items and prompts for every model; x = training tokens (B), both DiLoCo workers combined')


def main():
    os.makedirs(OUT, exist_ok=True)
    D = json.load(open('results/data/train_500m.json'))
    base = json.load(open('results/data/baselines14.json'))
    T = json.load(open('results/data/train_1b.json'))
    chart_500m_loss(D); chart_500m_bpb(D); chart_500m_scores(D, base)
    rows = evals_500m()
    v13_end = next(r['avg8'] for r in rows if r['stage'] == 'v13' and r['step'] == 20000)
    final = [r for r in rows if r['stage'] == 'mid2'][-1]['avg8']
    mm_v13 = next(r['mmlu'] for r in rows if r['stage'] == 'v13' and r['step'] == 20000)
    mm_fin = [r for r in rows if r['stage'] == 'mid2'][-1]['mmlu']
    chart_baselines(base, [('Keyframe 500M, final (ours)', final, mm_fin), ('Keyframe 500M, pretrain only (ours)', v13_end, mm_v13)],
                    0.55e9, 'baselines_500m.svg', '500M class: our 500M MoE against public models up to 0.55B parameters')
    e1 = evals_1b()
    best = max(e1, key=lambda r: r['avg8']); last = e1[-1]
    ours1 = [(f'Keyframe 1B, step {best["step"]} (ours)', best['avg8'], best['mmlu'])]
    if last['step'] != best['step']:
        ours1.append((f'Keyframe 1B, step {last["step"]} (ours)', last['avg8'], last['mmlu']))
    chart_baselines(base, ours1, 1.2e9, 'baselines_1b.svg', '1B class: our 1B MoE (in progress) against public models up to 1.2B parameters')
    chart_1b(T, D)
    chart_1b_scores(base)
    mm_end = next(r['mmlu'] for r in rows if r['stage'] == 'v13' and r['step'] == 20000)
    mm_final = [r for r in rows if r['stage'] == 'mid2'][-1]['mmlu']
    ev1b = sorted(glob.glob('reports/v14_1b_eval/step_*.json'), key=lambda f: int(os.path.basename(f)[5:-5]))
    extra = []
    if ev1b:
        f = ev1b[-1]; st = int(os.path.basename(f)[5:-5]); d = json.load(open(f))
        extra.append((f'Keyframe 1B step {st} (in progress)', st * 2.0972e6, 0.311e9, d['mc']['avg8'], d['mc']['mmlu']))
    brows = budget_rows(base, {'Keyframe 500M (final)': (final, mm_final), 'Keyframe 500M (pretrain only)': (v13_end, mm_end)}, extra)
    chart_budget(brows)
    ours = next(r for r in brows if r[0] == 'Keyframe 500M (final)')
    with open('results/data/budget_table.md', 'w') as f:
        f.write('| Model | Active params | Tokens | Compute (FLOPs) | x our compute | avg8 | MMLU |\n|---|---:|---:|---:|---:|---:|---:|\n')
        for name, fl, tok, act, a8, mm, moe, mine in sorted(brows, key=lambda r: r[1]):
            tk = f'{tok / 1e12:g}T' if tok >= 1e12 else f'{tok / 1e9:.1f}B'
            nm = f'**{name}**' if mine else name + (' (MoE)' if moe else '')
            f.write(f'| {nm} | {act / 1e6:.0f}M | {tk} | {fl:.2e} | {fl / ours[1]:.0f}x | {a8:.2f} | {mm:.2f} |\n')
    print(open('results/data/budget_table.md').read())


if __name__ == '__main__':
    main()
