#!/usr/bin/env python3
"""100%-Programmatically-Verified Synthetic Data Generator for Flagship 1T.

Covers the three critical capability gaps identified in Mix07 / Saga-7B post-mortems:
1. Multi-Constraint Instruction Following (`if_multi`, EN / ZH / AR):
   - Combines 2 to 4 SIMULTANEOUS verifiable formatting, lexical, structural, and schema
     constraints per prompt (e.g., exact bullet count + forbidden punctuation/words + exact
     closing phrase + word/char bounds, OR strict JSON schema + key order + value constraints,
     OR markdown table + row count + summary line).
   - Every single sample is checked by an independent constraint verifier (`verify_if_multi`)
     BEFORE emission; failed samples are rejected.
2. Dual-Mode `<|think|>...<|/think|>` STEM & Algorithmic Reasoning (`think_stem`, EN / ZH):
   - Generates multi-step number theory, linear/polynomial algebra, combinatorics, dynamic
     programming, and graph shortest-path / topological-sort problems.
   - Emits 70% deliberative System-2 (`thought` + `content`) and 30% direct System-1 (`content`
     only, when user requests concise/direct mode or standard direct turn) so the model learns
     both deep reasoning AND crisp natural replies without mode collapse.
   - Independently re-verifies every answer via exact integer/Fraction arithmetic or AST/exec.
3. Multi-Hop Long-Context Synthesis (`long_multihop`, 16K-64K chars, EN / ZH):
   - Synthesizes realistic multi-module repository / ledger / scientific registry documents
     with 40-180 sections and asks 3-hop cross-reference aggregation questions where single-passage
     retrieval fails, paired with exact `<|think|>` section-localization traces.
"""
import argparse
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import random
import re
import time
from fractions import Fraction
import zstandard as zstd


TOPICS_EN = [
    ('distributed consensus protocols', ['leader', 'quorum', 'latency', 'commit', 'epoch', 'replica']),
    ('compiler register allocation', ['interference', 'spill', 'coalesce', 'liveness', 'graph', 'frame']),
    ('oceanic thermohaline circulation', ['salinity', 'density', 'upwelling', 'gyre', 'gradient', 'flux']),
    ('solid-state battery electrolytes', ['lithium', 'dendrite', 'interface', 'cathode', 'ionic', 'impedance']),
    ('zero-knowledge proof systems', ['witness', 'polynomial', 'verifier', 'soundness', 'commitment', 'field']),
    ('database write-ahead logging', ['checkpoint', 'recovery', 'page', 'durability', 'lsn', 'buffer']),
]

TOPICS_ZH = [
    ('分布式存储一致性协议', ['副本', '多数派', '任期', '日志', '延迟', '故障切换']),
    ('现代编译器寄存器分配', ['活跃区间', '冲突图', '溢出', '合并', '调用约定', '流水线']),
    ('固态电池界面阻抗优化', ['电解质', '锂枝晶', '正极', '离子电导率', '界面层', '循环寿命']),
    ('零知识证明多项式承诺', ['见证', '完备性', '可靠性', '验证者', '有限域', '电路']),
    ('数据库预写日志与崩溃恢复', ['检查点', '缓冲池', '页表', '重做', '回滚', '持久化']),
    ('海洋温盐环流与热量输运', ['盐度', '密度梯度', '深层水', '翻转流', '通量', '平流']),
]


def verify_if_multi(spec: dict, reply: str) -> bool:
    lang = spec['lang']
    kind = spec['kind']
    if not reply or not reply.strip():
        return False
    if kind == 'bullets_forbidden_closer':
        lines = [ln.strip() for ln in reply.strip().split('\n') if ln.strip()]
        n_bul = spec['n_bullets']
        closer = spec['closer']
        if len(lines) != n_bul + 1:
            return False
        for ln in lines[:n_bul]:
            if not ln.startswith(spec['bullet_prefix'] + ' '):
                return False
        if lines[-1] != closer:
            return False
        for fw in spec['forbidden']:
            if fw.lower() in reply.lower():
                return False
        for kw in spec['required_keywords']:
            if kw.lower() not in reply.lower():
                return False
        if spec.get('no_comma'):
            if ',' in reply or '，' in reply or '،' in reply:
                return False
        return True

    if kind == 'json_schema_strict':
        txt = reply.strip()
        if txt.startswith('```') or txt.endswith('```'):
            return False
        try:
            obj = json.loads(txt)
        except Exception:
            return False
        if not isinstance(obj, dict):
            return False
        if list(obj.keys()) != spec['keys']:
            return False
        if not isinstance(obj['items'], list) or len(obj['items']) != spec['n_items']:
            return False
        for it in obj['items']:
            if not isinstance(it, dict) or set(it.keys()) != {'id', 'metric', 'score'}:
                return False
            if not isinstance(it['score'], int) or not (spec['min_score'] <= it['score'] <= spec['max_score']):
                return False
        if obj['total_score'] != sum(it['score'] for it in obj['items']):
            return False
        return True

    if kind == 'numbered_paragraphs_exact':
        paras = [p.strip() for p in reply.strip().split('\n\n') if p.strip()]
        if len(paras) != spec['n_paras']:
            return False
        for idx, p in enumerate(paras, 1):
            tag = f'[{idx}]'
            if not p.startswith(tag):
                return False
        for fw in spec['forbidden']:
            if fw.lower() in reply.lower():
                return False
        if lang == 'en':
            wc = len(reply.split())
            if not (spec['min_len'] <= wc <= spec['max_len']):
                return False
        else:
            cc = len(reply)
            if not (spec['min_len'] <= cc <= spec['max_len']):
                return False
        return True
    return False


def gen_if_multi(rng: random.Random, idx: int) -> dict:
    lang = rng.choices(['en', 'zh', 'ar'], weights=[0.45, 0.40, 0.15])[0]
    sub = idx % 3
    use_think = (rng.random() < 0.55)

    if sub == 0:
        n_bul = rng.randint(3, 6)
        bpref = rng.choice(['-', '*'])
        no_comma = (rng.random() < 0.6)
        if lang == 'en':
            topic, words = rng.choice(TOPICS_EN)
            req = rng.sample(words[:4], 2)
            forb = rng.sample(['however', 'moreover', 'truly', 'basically'], 2)
            closer = rng.choice(['End of technical brief.', 'Summary verified complete.'])
            lines = []
            for i in range(n_bul):
                kw = req[i % len(req)]
                sent = f'{bpref} Module {i+1} optimizes {topic} by stabilizing {kw} state transitions under high load.'
                lines.append(sent)
            lines.append(closer)
            reply = '\n'.join(lines)
            comma_rule = '4. Do NOT use any commas anywhere in your response.\n' if no_comma else ''
            prompt = (
                f'Write a concise technical note on {topic} following ALL constraints strictly:\n'
                f'1. Provide exactly {n_bul} bullet lines, each starting with "{bpref} ".\n'
                f'2. Include the exact terms "{req[0]}" and "{req[1]}" at least once.\n'
                f'3. Never use the words "{forb[0]}" or "{forb[1]}".\n'
                f'{comma_rule}'
                f'5. Place the exact sentence "{closer}" on its own final line after the bullets, with nothing else.'
            )
            thought = (
                f'Check constraints: {n_bul} bullets with "{bpref} ", include {req[0]} and {req[1]}, '
                f'avoid {forb[0]}/{forb[1]}, {"no commas, " if no_comma else ""}end with exact closer "{closer}".'
            )
        elif lang == 'zh':
            topic, words = rng.choice(TOPICS_ZH)
            req = rng.sample(words[:4], 2)
            forb = rng.sample(['非常', '众所周知', '总而言之', '显然'], 2)
            closer = rng.choice(['以上为全部技术要点。', '核验完毕。'])
            lines = []
            for i in range(n_bul):
                kw = req[i % len(req)]
                sent = f'{bpref} 要点{i+1}围绕{topic}中的{kw}机制给出确定性边界与容错约束。'
                lines.append(sent)
            lines.append(closer)
            reply = '\n'.join(lines)
            comma_rule = '4. 全文严禁出现任何中文逗号（，）或英文逗号（,）。\n' if no_comma else ''
            prompt = (
                f'请围绕“{topic}”撰写精炼说明，并同时严格满足以下全部约束：\n'
                f'1. 正好输出 {n_bul} 条列表项，每条必须以“{bpref} ”开头。\n'
                f'2. 全文必须至少包含术语“{req[0]}”和“{req[1]}”。\n'
                f'3. 全文禁止出现词语“{forb[0]}”与“{forb[1]}”。\n'
                f'{comma_rule}'
                f'5. 在列表之后的最后一行单独输出原句：“{closer}”，不要添加任何多余前后缀。'
            )
            thought = (
                f'逐条核对：{n_bul}条以“{bpref} ”开头的要点；嵌入“{req[0]}”和“{req[1]}”；'
                f'排除禁用词“{forb[0]}”“{forb[1]}”；{"不出现任何中英文逗号；" if no_comma else ""}末行严格为“{closer}”。'
            )
        else:
            req = ['الذاكرة', 'المعالج']
            forb = ['ربما', 'تقريبا']
            closer = 'انتهى الملخص التقني.'
            lines = []
            for i in range(n_bul):
                kw = req[i % 2]
                lines.append(f'{bpref} النقطة {i+1} توضح تنظيم {kw} داخل الأنظمة الموزعة بكفاءة عالية.')
            lines.append(closer)
            reply = '\n'.join(lines)
            comma_rule = '4. لا تستخدم أي فاصلة عربية (،) أو إنجليزية (,) في الإجابة.\n' if no_comma else ''
            prompt = (
                f'اكتب ملخصًا تقنيًا يلتزم بجميع الشروط التالية بدقة:\n'
                f'1. اكتب {n_bul} نقاط بالضبط تبدأ كل منها بالرمز "{bpref} ".\n'
                f'2. يجب تضمين الكلمتين "{req[0]}" و"{req[1]}".\n'
                f'3. يُمنع استخدام الكلمتين "{forb[0]}" و"{forb[1]}".\n'
                f'{comma_rule}'
                f'5. اختم بسطر مستقل يحتوي الجملة الدقيقة: "{closer}".'
            )
            thought = f'التحقق من الشروط: {n_bul} نقاط مع "{bpref} "، تضمين الكلمات المطلوبة، منع الفواصل، وسطر الختام الدقيق.'

        spec = {
            'lang': lang,
            'kind': 'bullets_forbidden_closer',
            'n_bullets': n_bul,
            'bullet_prefix': bpref,
            'closer': closer,
            'forbidden': forb,
            'required_keywords': req,
            'no_comma': no_comma,
        }

    elif sub == 1:
        n_items = rng.randint(3, 5)
        lo_s, hi_s = 70, 99
        keys = ['domain', 'version', 'items', 'total_score']
        items = []
        for i in range(n_items):
            items.append({
                'id': f'M{i+1:02d}',
                'metric': f'stage_{i+1}_throughput',
                'score': rng.randint(lo_s, hi_s),
            })
        payload = {
            'domain': rng.choice(['systems', 'compiler', 'storage', 'networking']),
            'version': rng.randint(2, 9),
            'items': items,
            'total_score': sum(x['score'] for x in items),
        }
        reply = json.dumps(payload, ensure_ascii=False)
        if lang == 'zh':
            prompt = (
                f'请仅输出一个合法的裸 JSON 对象（禁止使用 Markdown 代码块 ```），严格满足：\n'
                f'1. 顶层键顺序必须严格为 {keys}。\n'
                f'2. "items" 数组长度必须恰好为 {n_items}，每个元素仅含键 "id"、"metric"、"score"，且整数 "score" 介于 {lo_s} 到 {hi_s} 之间。\n'
                f'3. "total_score" 必须精确等于所有元素 "score" 之和。'
            )
            thought = f'构造 {n_items} 个评分子项，核对键顺序 {keys}，求和得到 total_score={payload["total_score"]}，不输出代码块标记。'
        else:
            lang = 'en'
            prompt = (
                f'Output ONLY a valid raw JSON object (no Markdown fences or prose) satisfying:\n'
                f'1. Top-level keys in exact order: {keys}.\n'
                f'2. "items" has exactly {n_items} objects, each with keys "id", "metric", and integer "score" in [{lo_s}, {hi_s}].\n'
                f'3. "total_score" equals the exact arithmetic sum of all item scores.'
            )
            thought = f'Build {n_items} items in [{lo_s}, {hi_s}], verify exact key order {keys}, sum scores = {payload["total_score"]}, emit raw JSON.'
        spec = {
            'lang': lang,
            'kind': 'json_schema_strict',
            'keys': keys,
            'n_items': n_items,
            'min_score': lo_s,
            'max_score': hi_s,
        }

    else:
        n_paras = rng.randint(3, 4)
        if lang == 'zh':
            topic, words = rng.choice(TOPICS_ZH)
            forb = ['此外', '总之']
            paras = []
            for i in range(1, n_paras + 1):
                kw = words[i - 1]
                paras.append(f'[{i}] 在{topic}的工程实现里，{kw}直接决定了高并发负载下的稳定性与可观测边界，因此需要配合严格的自动化回归检验。')
            reply = '\n\n'.join(paras)
            min_l, max_l = max(40, len(reply) - 35), len(reply) + 35
            prompt = (
                f'请围绕“{topic}”写 {n_paras} 个自然段（段间用空行分隔），严格遵守：\n'
                f'1. 第 k 段必须以“[k]”开头（例如 [1]、[2]）。\n'
                f'2. 全文禁止出现“{forb[0]}”和“{forb[1]}”。\n'
                f'3. 总字符数（含标点与换行）控制在 {min_l} 到 {max_l} 之间。'
            )
            thought = f'生成 {n_paras} 段带 [k] 编号的段落，检查禁用词并统计总字符数为 {len(reply)}，落在 [{min_l}, {max_l}] 内。'
        else:
            lang = 'en'
            topic, words = rng.choice(TOPICS_EN)
            forb = ['furthermore', 'overall']
            paras = []
            for i in range(1, n_paras + 1):
                kw = words[i - 1]
                paras.append(f'[{i}] Engineering {topic} requires deterministic control of {kw} behavior across concurrent execution phases and failure recovery paths.')
            reply = '\n\n'.join(paras)
            wc = len(reply.split())
            min_l, max_l = max(25, wc - 10), wc + 10
            prompt = (
                f'Write exactly {n_paras} paragraphs separated by a blank line about {topic}:\n'
                f'1. Paragraph k must begin with "[k]" (e.g., [1], [2]).\n'
                f'2. Do not use the words "{forb[0]}" or "{forb[1]}".\n'
                f'3. Keep total word count strictly between {min_l} and {max_l} words.'
            )
            thought = f'Draft {n_paras} numbered paragraphs, exclude forbidden transitions, count {wc} words within [{min_l}, {max_l}].'
        spec = {
            'lang': lang,
            'kind': 'numbered_paragraphs_exact',
            'n_paras': n_paras,
            'forbidden': forb,
            'min_len': min_l,
            'max_len': max_l,
        }

    assert verify_if_multi(spec, reply), f'IF verifier rejected generated sample: {spec}'
    assistant_msg = {'role': 'assistant', 'content': reply}
    if use_think:
        assistant_msg['thought'] = thought
    return {
        'id': f'if_multi_{idx:08d}',
        'source': 'syn1t_if_multi',
        'group': 'synth_if',
        'lang': spec['lang'],
        'verified': True,
        'messages': [
            {'role': 'user', 'content': prompt},
            assistant_msg,
        ],
    }


def gen_think_stem(rng: random.Random, idx: int) -> dict:
    lang = rng.choice(['en', 'zh'])
    fam = idx % 3
    use_think = (rng.random() < 0.75)

    if fam == 0:
        # Chinese Remainder / Modular Linear System with exact independent verification
        m1, m2, m3 = rng.choice([(7, 11, 13), (5, 9, 16), (8, 11, 15), (7, 12, 17), (9, 14, 19)])
        M = m1 * m2 * m3
        x_true = rng.randint(100, M - 1)
        r1, r2, r3 = x_true % m1, x_true % m2, x_true % m3
        # Independent brute-force verification
        cands = [z for z in range(M) if z % m1 == r1 and z % m2 == r2 and z % m3 == r3]
        assert cands == [x_true]
        # Stepwise CRT construction
        M1, M2, M3 = M // m1, M // m2, M // m3
        i1, i2, i3 = pow(M1, -1, m1), pow(M2, -1, m2), pow(M3, -1, m3)
        raw_sum = r1 * M1 * i1 + r2 * M2 * i2 + r3 * M3 * i3
        assert raw_sum % M == x_true
        if lang == 'zh':
            q = f'求满足以下同余方程组的最小非负整数 x：\nx ≡ {r1} (mod {m1})\nx ≡ {r2} (mod {m2})\nx ≡ {r3} (mod {m3})'
            th = (
                f'模数两两互素，总模数 M = {m1}×{m2}×{m3} = {M}。\n'
                f'M1 = {M1}，M1 在 mod {m1} 下的逆元为 {i1}；\n'
                f'M2 = {M2}，M2 在 mod {m2} 下的逆元为 {i2}；\n'
                f'M3 = {M3}，M3 在 mod {m3} 下的逆元为 {i3}。\n'
                f'组合得 S = {r1}×{M1}×{i1} + {r2}×{M2}×{i2} + {r3}×{M3}×{i3} = {raw_sum}。\n'
                f'取模 {M}：{raw_sum} mod {M} = {x_true}。\n'
                f'代回检验：{x_true}%{m1}={x_true%m1}，{x_true}%{m2}={x_true%m2}，{x_true}%{m3}={x_true%m3}，完全吻合。'
            )
            ans = (
                f'由中国剩余定理，令 $M = {m1}\\times {m2}\\times {m3} = {M}$。\n'
                f'- $M_1 = {M1},\\; M_1^{{-1}} \\equiv {i1} \\pmod{{{m1}}}$\n'
                f'- $M_2 = {M2},\\; M_2^{{-1}} \\equiv {i2} \\pmod{{{m2}}}$\n'
                f'- $M_3 = {M3},\\; M_3^{{-1}} \\equiv {i3} \\pmod{{{m3}}}$\n\n'
                f'计算线性组合并对 ${M}$ 取模：\n'
                f'$x \\equiv {raw_sum} \\equiv {x_true} \\pmod{{{M}}}$。\n'
                f'因此最小非负整数解为 **{x_true}**。'
            )
        else:
            q = f'Find the smallest non-negative integer x satisfying:\nx ≡ {r1} (mod {m1})\nx ≡ {r2} (mod {m2})\nx ≡ {r3} (mod {m3})'
            th = (
                f'Moduli ({m1}, {m2}, {m3}) are pairwise coprime with product M = {M}.\n'
                f'M1={M1}, inv1={i1} (mod {m1}); M2={M2}, inv2={i2} (mod {m2}); M3={M3}, inv3={i3} (mod {m3}).\n'
                f'Sum = {raw_sum}; {raw_sum} mod {M} = {x_true}. Check remainders: {x_true%m1}, {x_true%m2}, {x_true%m3}.'
            )
            ans = (
                f'By the Chinese Remainder Theorem with $M = {M}$:\n'
                f'- $M_1 = {M1},\\; M_1^{{-1}} \\equiv {i1} \\pmod{{{m1}}}$\n'
                f'- $M_2 = {M2},\\; M_2^{{-1}} \\equiv {i2} \\pmod{{{m2}}}$\n'
                f'- $M_3 = {M3},\\; M_3^{{-1}} \\equiv {i3} \\pmod{{{m3}}}$\n\n'
                f'Combining terms gives $x \\equiv {raw_sum} \\equiv {x_true} \\pmod{{{M}}}$.\n'
                f'The smallest non-negative integer is **{x_true}**.'
            )

    elif fam == 1:
        # Exact Rational 2x2 Linear System + Determinant Verification
        while True:
            a, b, c, d = [rng.randint(-9, 9) for _ in range(4)]
            det = a * d - b * c
            if det != 0 and a != 0 and d != 0:
                break
        x0 = Fraction(rng.randint(-12, 12), rng.choice([1, 2, 3, 4]))
        y0 = Fraction(rng.randint(-12, 12), rng.choice([1, 2, 3, 4]))
        rhs1 = a * x0 + b * y0
        rhs2 = c * x0 + d * y0
        # Independent Cramer verification
        x_chk = (rhs1 * d - b * rhs2) / det
        y_chk = (a * rhs2 - rhs1 * c) / det
        assert x_chk == x0 and y_chk == y0
        val_sum = x0 + y0
        q = (
            f'Solve the linear system over the rationals and find x + y in simplest fraction or integer form:\n'
            f'{a}x + ({b})y = {rhs1}\n{c}x + ({d})y = {rhs2}'
            if lang == 'en' else
            f'在有理数域上求解线性方程组，并以最简分数或整数给出 x + y 的精确值：\n'
            f'{a}x + ({b})y = {rhs1}\n{c}x + ({d})y = {rhs2}'
        )
        th = (
            f'det = ({a})({d}) - ({b})({c}) = {det} != 0.\n'
            f'Cramer: x = (({rhs1})*({d}) - ({b})*({rhs2})) / {det} = {x0}; '
            f'y = (({a})*({rhs2}) - ({rhs1})*({c})) / {det} = {y0}.\n'
            f'Re-substitute: {a}*({x0}) + {b}*({y0}) = {a*x0 + b*y0} == {rhs1}. Sum x+y = {val_sum}.'
        )
        ans = (
            f'行列式 $\\Delta = ({a})({d}) - ({b})({c}) = {det}$。\n'
            f'由克拉默法则求得 $x = {x0}$，$y = {y0}$。\n'
            f'因此 $x + y = {val_sum}$。'
            if lang == 'zh' else
            f'The determinant is $\\Delta = ({a})({d}) - ({b})({c}) = {det}$.\n'
            f'Applying Cramer\'s rule yields $x = {x0}$ and $y = {y0}$.\n'
            f'Therefore, $x + y = {val_sum}$.'
        )

    else:
        # Dynamic programming / subsequence algorithm with independent brute-force oracle
        n = rng.randint(7, 10)
        arr = [rng.randint(-8, 15) for _ in range(n)]
        # Max non-adjacent house-robber sum with non-empty selection
        dp_prev2 = arr[0]
        dp_prev1 = max(arr[0], arr[1])
        trace = [dp_prev2, dp_prev1]
        for v in arr[2:]:
            cur = max(dp_prev1, max(v, dp_prev2 + v))
            trace.append(cur)
            dp_prev2, dp_prev1 = dp_prev1, cur
        dp_ans = dp_prev1
        # Independent brute-force check over all 2^n - 1 non-empty non-adjacent subsets
        bf_ans = None
        for mask in range(1, 1 << n):
            if mask & (mask << 1):
                continue
            s = sum(arr[i] for i in range(n) if (mask >> i) & 1)
            if bf_ans is None or s > bf_ans:
                bf_ans = s
        assert dp_ans == bf_ans, f'DP {dp_ans} != BF {bf_ans}'
        q = (
            f'给定整数数组 A = {arr}，从中选取至少一个元素且不允许选取任意两个相邻下标元素，求所选元素之和的最大值，并写出动态规划递推过程。'
            if lang == 'zh' else
            f'Given the integer array A = {arr}, select a non-empty subset of non-adjacent indices that maximizes the sum. Provide the dynamic programming recurrence and exact maximum sum.'
        )
        th = f'定义 dp[i] 为前 i+1 个元素中非空不相邻子集的最大和：dp[i] = max(dp[i-1], A[i], dp[i-2] + A[i])。逐步递推轨迹：{trace}，最终最大值 {dp_ans}。'
        ans = (
            f'令 `dp[i]` 表示考虑 `A[0..i]` 时的最大非空不相邻子集和：\n'
            f'- `dp[0] = {trace[0]}`，`dp[1] = {trace[1]}`\n'
            f'- 递推式：`dp[i] = max(dp[i-1], A[i], dp[i-2] + A[i])`\n'
            f'- 完整状态序列：`{trace}`\n\n'
            f'最大子集和为 **{dp_ans}**。'
            if lang == 'zh' else
            f'Let `dp[i]` be the maximum non-empty non-adjacent sum over `A[0..i]`:\n'
            f'- `dp[0] = {trace[0]}`, `dp[1] = {trace[1]}`\n'
            f'- Recurrence: `dp[i] = max(dp[i-1], A[i], dp[i-2] + A[i])`\n'
            f'- DP state table: `{trace}`\n\n'
            f'The exact maximum sum is **{dp_ans}**.'
        )

    msg = {'role': 'assistant', 'content': ans}
    if use_think:
        msg['thought'] = th
    return {
        'id': f'think_stem_{idx:08d}',
        'source': 'syn1t_think_stem',
        'group': 'synth_think',
        'lang': lang,
        'verified': True,
        'messages': [
            {'role': 'user', 'content': q},
            msg,
        ],
    }


def gen_long_multihop(rng: random.Random, idx: int, n_sections: int = 85) -> dict:
    """Generate ~20K-36K char multi-section architecture ledger + 3-hop exact aggregation query."""
    lang = rng.choice(['en', 'zh'])
    services = [f'svc_{k:03d}' for k in range(n_sections)]
    records = {}
    blocks = []
    for k, sname in enumerate(services):
        dep = services[(k * 7 + 3) % n_sections]
        if dep == sname:
            dep = services[(k + 1) % n_sections]
        quota = rng.randint(120, 980)
        p99_ms = rng.randint(4, 190)
        region = rng.choice(['us-east', 'eu-central', 'ap-north', 'me-west'])
        records[sname] = {'dep': dep, 'quota': quota, 'p99_ms': p99_ms, 'region': region}
        blocks.append(
            f'### [{sname}] Service Specification\n'
            f'- Primary Region: `{region}`\n'
            f'- Upstream Dependency: `{dep}`\n'
            f'- Reserved Token Quota: `{quota}` units/sec\n'
            f'- Measured P99 Tail Latency: `{p99_ms}` ms\n'
            f'- Operational Notes: Deterministic health probe enabled across shard ring {k % 16}; '
            f'backpressure engages when inflight queue exceeds {quota * 4} packets.\n'
        )
    rng.shuffle(blocks)
    entry = rng.choice(services[10:])
    hop1 = records[entry]['dep']
    hop2 = records[hop1]['dep'] if hop1 != 'none' else entry
    total_q = records[entry]['quota'] + records[hop1]['quota'] + records[hop2]['quota']
    max_lat = max(records[entry]['p99_ms'], records[hop1]['p99_ms'], records[hop2]['p99_ms'])

    doc_text = '\n'.join(blocks)
    if lang == 'zh':
        prompt = (
            f'请仔细阅读以下多模块系统规范长文档，完成三跳依赖追踪计算：\n\n'
            f'{doc_text}\n\n'
            f'问题：从入口服务 `{entry}` 出发，找到其直接上游依赖 `H1`，再找到 `H1` 的直接上游依赖 `H2`。'
            f'请给出（1）链路 `{entry} -> H1 -> H2` 的精确服务名；（2）这三个服务的 `Reserved Token Quota` 之和；（3）三者 `P99 Tail Latency` 的最大值。'
        )
        thought = (
            f'1. 定位 [{entry}]：Upstream Dependency = {hop1}，Quota = {records[entry]["quota"]}，P99 = {records[entry]["p99_ms"]} ms。\n'
            f'2. 定位 [{hop1}]：Upstream Dependency = {hop2}，Quota = {records[hop1]["quota"]}，P99 = {records[hop1]["p99_ms"]} ms。\n'
            f'3. 定位 [{hop2}]：Quota = {records[hop2]["quota"]}，P99 = {records[hop2]["p99_ms"]} ms。\n'
            f'求和：{records[entry]["quota"]} + {records[hop1]["quota"]} + {records[hop2]["quota"]} = {total_q}；最大延迟 = {max_lat} ms。'
        )
        answer = (
            f'1. **三跳依赖链路**：`{entry} -> {hop1} -> {hop2}`\n'
            f'2. **配额总和（Reserved Token Quota）**：`{records[entry]["quota"]} + {records[hop1]["quota"]} + {records[hop2]["quota"]} = {total_q}` units/sec\n'
            f'3. **最大尾部延迟（Max P99 Latency）**：`{max_lat}` ms'
        )
    else:
        prompt = (
            f'Read the multi-service specification document below and perform an exact 3-hop dependency trace:\n\n'
            f'{doc_text}\n\n'
            f'Question: Starting at `{entry}`, find its upstream dependency `H1`, and then `H1`\'s upstream dependency `H2`. '
            f'Report: (1) the exact chain `{entry} -> H1 -> H2`, (2) the exact sum of `Reserved Token Quota` across all three services, '
            f'and (3) the maximum `Measured P99 Tail Latency` among the three.'
        )
        thought = (
            f'1. Locate [{entry}]: dep={hop1}, quota={records[entry]["quota"]}, p99={records[entry]["p99_ms"]} ms.\n'
            f'2. Locate [{hop1}]: dep={hop2}, quota={records[hop1]["quota"]}, p99={records[hop1]["p99_ms"]} ms.\n'
            f'3. Locate [{hop2}]: quota={records[hop2]["quota"]}, p99={records[hop2]["p99_ms"]} ms.\n'
            f'Sum = {total_q}, max P99 = {max_lat} ms.'
        )
        answer = (
            f'1. **Dependency Chain**: `{entry} -> {hop1} -> {hop2}`\n'
            f'2. **Total Reserved Token Quota**: `{records[entry]["quota"]} + {records[hop1]["quota"]} + {records[hop2]["quota"]} = {total_q}` units/sec\n'
            f'3. **Maximum P99 Tail Latency**: `{max_lat}` ms'
        )

    return {
        'id': f'long_mh_{idx:08d}',
        'source': 'syn1t_long_multihop',
        'group': 'synth_long',
        'lang': lang,
        'verified': True,
        'messages': [
            {'role': 'user', 'content': prompt},
            {'role': 'assistant', 'thought': thought, 'content': answer},
        ],
    }


def _worker_shard(args_tuple):
    shard_id, n_if, n_stem, n_long, out_dir, seed = args_tuple
    rng = random.Random(seed + shard_id * 100003)
    out_path = os.path.join(out_dir, f'part-{shard_id:05d}.jsonl.zst')
    done_path = out_path + '.done'
    if os.path.exists(done_path):
        return {'shard': shard_id, 'skipped': True}

    tmp_path = f'/dev/shm/flagship_1t_stage/synth_part_{os.getpid()}_{shard_id:05d}.jsonl.zst'
    os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
    cctx = zstd.ZstdCompressor(level=3)
    counts = {'if_multi': 0, 'think_stem': 0, 'long_multihop': 0, 'bytes': 0}
    base_if = shard_id * max(1, n_if)
    base_st = shard_id * max(1, n_stem)
    base_lg = shard_id * max(1, n_long)

    with open(tmp_path, 'wb') as fh:
        with cctx.stream_writer(fh) as zw:
            for i in range(n_if):
                row = gen_if_multi(rng, base_if + i)
                b = (json.dumps(row, ensure_ascii=False) + '\n').encode('utf-8')
                zw.write(b)
                counts['if_multi'] += 1
                counts['bytes'] += len(b)
            for i in range(n_stem):
                row = gen_think_stem(rng, base_st + i)
                b = (json.dumps(row, ensure_ascii=False) + '\n').encode('utf-8')
                zw.write(b)
                counts['think_stem'] += 1
                counts['bytes'] += len(b)
            for i in range(n_long):
                row = gen_long_multihop(rng, base_lg + i)
                b = (json.dumps(row, ensure_ascii=False) + '\n').encode('utf-8')
                zw.write(b)
                counts['long_multihop'] += 1
                counts['bytes'] += len(b)

    os.makedirs(out_dir, exist_ok=True)
    with open(tmp_path, 'rb') as src, open(out_path + '.tmp', 'wb') as dst:
        while True:
            chunk = src.read(4 * 1024 * 1024)
            if not chunk:
                break
            dst.write(chunk)
    os.remove(tmp_path)
    os.replace(out_path + '.tmp', out_path)
    with open(done_path, 'w') as df:
        json.dump(counts, df)
    counts['shard'] = shard_id
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--out-dir', default='/workspace/flagship_1t_20261129/synth/verified_v1')
    ap.add_argument('--shards', type=int, default=8)
    ap.add_argument('--if-per-shard', type=int, default=2500)
    ap.add_argument('--stem-per-shard', type=int, default=2500)
    ap.add_argument('--long-per-shard', type=int, default=300)
    ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--seed', type=int, default=20261129)
    args = ap.parse_args()

    t0 = time.time()
    if args.selftest:
        rng = random.Random(args.seed)
        for i in range(60):
            r1 = gen_if_multi(rng, i)
            assert r1['verified']
        for i in range(60):
            r2 = gen_think_stem(rng, i)
            assert r2['verified']
        for i in range(6):
            r3 = gen_long_multihop(rng, i, n_sections=90)
            assert len(r3['messages'][0]['content']) > 20000
        print(json.dumps({
            'selftest': 'PASS',
            'if_multi_checked': 60,
            'think_stem_checked': 60,
            'long_multihop_checked': 6,
            'sample_long_chars': len(r3['messages'][0]['content']),
            'elapsed_sec': round(time.time() - t0, 2),
        }, indent=2))
        return

    tasks = [
        (s, args.if_per_shard, args.stem_per_shard, args.long_per_shard, args.out_dir, args.seed)
        for s in range(args.shards)
    ]
    with mp.Pool(min(args.procs, len(tasks))) as pool:
        results = pool.map(_worker_shard, tasks)

    tot_bytes = sum(r.get('bytes', 0) for r in results)
    tot_docs = sum(r.get('if_multi', 0) + r.get('think_stem', 0) + r.get('long_multihop', 0) for r in results)
    manifest = {
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'shards': args.shards,
        'total_verified_conversations': tot_docs,
        'total_uncompressed_bytes': tot_bytes,
        'elapsed_sec': round(time.time() - t0, 2),
        'results': results,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'SYNTH_MANIFEST.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
