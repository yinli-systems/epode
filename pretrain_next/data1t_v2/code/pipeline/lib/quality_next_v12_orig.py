"""Per-document repetition filter for build_reels_next.py (CPU, no cross-document state).

Why: the Epode bases repeated themselves 70-87% of the time before post-training, and post-training fixed short answers
but not long ones (Canto WildBench repetition 27.8%). The v12 builder dropped only exact duplicates and test-set 13-grams.
These are the Gopher repetition rules (Rae et al. 2021, table A1), the de-facto standard in FineWeb / DCLM pipelines,
plus a Chinese-friendly character n-gram rule (Gopher's word rules see a Chinese paragraph as one "word").

repetition_reject(text, mode='prose') -> '' (keep) or the name of the first rule that fired.
Calibrated on the v12 held-out sets (2026-11-28; 300 docs per domain), see README_zh.md section 3.2. Plain Gopher
defaults dropped 7-10% of already-filtered wiki / edu text, mostly good articles where names recur (5-gram rule); with
lines >= 5 words and n-gram rules for n >= 8 at 2x the Gopher thresholds every synthetic loop is still caught while the
drop rate is wiki_en 3.0%, edu_en 1.0%, wiki_zh 0%, code_doc 0.7%, math 1.7%, math_web 1.3%.
The n-gram rules count only real words (LaTeX commands, numbers and one-letter tokens removed): with every token
counted, 53-57% of the maths documents were dropped for "x = 2 x" style repeats. mode='math' keeps the line / paragraph
rules at 2x their thresholds (forums quote the question) plus a loop detector (top 2-gram > 0.30); code domains are not
filtered at all by the builder (duplicate lines are normal in source code).
"""
import collections
import re

WORD = re.compile(r'[㐀-鿿]|[^\W_]+', re.UNICODE)     # same word unit as the 13-gram decontamination index
# (rule, threshold) - Gopher defaults
DUP_LINE_FRAC = 0.30          # fraction of lines that are duplicates of an earlier line
DUP_PARA_FRAC = 0.30
DUP_LINE_CHAR_FRAC = 0.20     # characters in duplicated lines
DUP_PARA_CHAR_FRAC = 0.20
TOP_NGRAM = {2: 0.20, 3: 0.18, 4: 0.16}          # chars covered by the most frequent n-gram
DUP_NGRAM = {8: 0.24, 9: 0.22, 10: 0.20}     # chars covered by any repeated n-gram (Gopher 5..10-grams at 0.15..0.10 x2, n>=8 only)
LINE_MIN_WORDS = 5            # only lines of >= 5 words count for line duplication (short repeats like 'Quote:' are layout)
CJK_CHAR_10GRAM = 0.25        # Chinese text: share of 10-char windows that occur more than once
MIN_WORDS = 50                # shorter texts skip the n-gram rules (too few samples)


def _dup_frac(items):
    seen, dup, dup_chars, total_chars = set(), 0, 0, 0
    for x in items:
        total_chars += len(x)
        if x in seen:
            dup += 1; dup_chars += len(x)
        else:
            seen.add(x)
    n = max(1, len(items))
    return dup / n, dup_chars / max(1, total_chars)


def _top_ngram_frac(words, n):
    grams = collections.Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    if not grams:
        return 0.
    g, c = grams.most_common(1)[0]
    if c < 2:
        return 0.
    total = sum(len(w) for w in words)
    return c * sum(len(w) for w in g) / max(1, total)


def _dup_ngram_frac(words, n):
    total = sum(len(w) for w in words)
    if len(words) < n or not total:
        return 0.
    counts = collections.Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    covered = [False] * len(words)
    for i in range(len(words) - n + 1):
        if counts[tuple(words[i:i + n])] > 1:
            for j in range(i, i + n):
                covered[j] = True
    return sum(len(w) for w, c in zip(words, covered) if c) / total


def _cjk_share(text):
    s = text[:4000]
    return sum('一' <= ch <= '鿿' for ch in s) / max(1, len(s))


LATEX = re.compile(r'\\[a-zA-Z]+|\$+')


def ngram_words(text):
    return [w for w in WORD.findall(LATEX.sub(' ', text).lower()) if len(w) > 1 and not w.isdigit()]


def repetition_reject(text, mode='prose'):
    lines = [l.strip() for l in text.split('\n') if len(l.split()) >= LINE_MIN_WORDS or (l.strip() and _cjk_share(l) > 0.3 and len(l.strip()) >= 10)]
    paras = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    k = 2.0 if mode == 'math' else 1.0          # maths forums quote the question / repeat the thread title: looser
    lf, lcf = _dup_frac(lines)
    if len(lines) >= 4 and lf > DUP_LINE_FRAC * k:
        return 'dup_line_frac'
    if len(lines) >= 4 and lcf > DUP_LINE_CHAR_FRAC * k:
        return 'dup_line_char_frac'
    pf, pcf = _dup_frac(paras)
    if len(paras) >= 3 and pf > DUP_PARA_FRAC * k:
        return 'dup_para_frac'
    if len(paras) >= 3 and pcf > DUP_PARA_CHAR_FRAC * k:
        return 'dup_para_char_frac'
    if _cjk_share(text) > 0.3:
        s = re.sub(r'\s+', '', text)
        if len(s) >= 200:
            grams = collections.Counter(s[i:i + 10] for i in range(len(s) - 9))
            rep = sum(c for c in grams.values() if c > 1) / max(1, len(s) - 9)
            if rep > CJK_CHAR_10GRAM:
                return 'cjk_dup_10gram'
        return ''
    words = ngram_words(text)
    if len(words) < MIN_WORDS:
        return ''
    if mode == 'math':
        return 'math_loop_2gram' if _top_ngram_frac(words, 2) > 0.30 else ''
    for n, t in TOP_NGRAM.items():
        if _top_ngram_frac(words, n) > t:
            return f'top_{n}gram'
    for n, t in DUP_NGRAM.items():
        if _dup_ngram_frac(words, n) > t:
            return f'dup_{n}gram'
    return ''


if __name__ == '__main__':      # self-test: positive and negative controls
    good = ('The mitochondrion is the site of oxidative phosphorylation in eukaryotic cells. Its inner membrane carries '
            'the electron transport chain, which pumps protons into the intermembrane space. The resulting gradient '
            'drives ATP synthase. Cells with high energy demand, such as muscle fibres and neurons, contain many '
            'mitochondria, and defects in mitochondrial DNA cause a family of inherited disorders that affect these '
            'tissues first. Mitochondria also take part in calcium signalling and in programmed cell death.')
    loop = 'I think that is a good idea. ' * 40
    lines = '\n'.join(['Click here to subscribe to our newsletter today!'] * 8 + ['Some text that is different here.', 'More text that is also different.'])
    zh_good = ('线粒体是真核细胞进行氧化磷酸化的场所。它的内膜上有电子传递链，把质子泵到膜间隙，形成的浓度差驱动三磷酸腺苷合酶。'
               '肌肉和神经元这类耗能多的细胞含有大量线粒体。线粒体脱氧核糖核酸的缺陷会引起一组遗传病，首先影响这些组织。'
               '线粒体还参与钙信号传递和细胞程序性死亡，是细胞代谢的中心。')
    zh_loop = '我觉得这个想法很好，我们一起去吧。' * 30
    assert repetition_reject(good) == '', repetition_reject(good)
    assert repetition_reject(zh_good) == '', repetition_reject(zh_good)
    assert repetition_reject(loop) != ''
    assert repetition_reject(lines) != ''
    assert repetition_reject(zh_loop) != ''
    print('quality_next selftest OK:', repetition_reject(loop), repetition_reject(lines), repetition_reject(zh_loop))
