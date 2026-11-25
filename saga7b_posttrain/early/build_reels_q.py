#!/usr/bin/env python3
"""High-quality K-stage reels (2026-11-25.
Runs the original authors' build_reels_v12.py unchanged (13-gram eval decontamination, exact dedup, EOT-led uint16 documents)
with a stricter acceptance on top of its own accept():
  * kf50b_quality.assess_text objective rejects (credentials, corruption, extreme redundancy, transactional spam) for every domain,
    and its boilerplate-dominated / long-repeated-run review flags treated as rejects;
  * repetition (Gopher-style): characters covered by duplicated word 10-grams (CJK: character 20-grams) > 15% -> drop;
    documents that repeat themselves teach the model to loop;
  * too little content: < 50 words (non-CJK) or < 100 CJK characters.
usage: same CLI as build_reels_v12.py (run from its directory)."""
import collections, os, re, sys
sys.path.insert(0, '/opt/keyframe-v12-20261106')
os.chdir('/opt/keyframe-v12-20261106')
import build_reels_v12 as B
import kf50b_quality as Q

CJK = re.compile(r'[㐀-䶿一-鿿]')
WORD = re.compile(r'\w+', re.UNICODE)
TARGET = lambda text: 'chinese_knowledge' if len(CJK.findall(text[:2000])) > 300 else 'general_knowledge'


def dup_ngram_frac(text):
    cjk = len(CJK.findall(text[:4000])) > 0.3 * max(1, len(text[:4000]))
    toks = list(text.replace(' ', '')) if cjk else WORD.findall(text.lower())
    n = 20 if cjk else 10
    if len(toks) < 2 * n:
        return 0.0
    toks = toks[:60000]
    seen, dup = {}, [False] * len(toks)
    for i in range(len(toks) - n + 1):
        g = hash(tuple(toks[i:i + n]))
        if g in seen:
            for j in range(i, i + n): dup[j] = True
        else:
            seen[g] = i
    return sum(dup) / len(toks)


def quality_reason(text):
    cjk_chars = len(CJK.findall(text))
    if cjk_chars < 100 and len(WORD.findall(text)) < 50:
        return 'q_too_short'
    a = Q.assess_text(text, TARGET(text), {})
    if a['reject']:
        return 'q_' + a['reject'][0]
    if {'boilerplate_dominated_review', 'long_repeated_run_review'} & set(a['review']):
        return 'q_boilerplate_or_run'
    if dup_ngram_frac(text) > 0.15:
        return 'q_repetition'
    return None


_accept = B.accept
def accept(text, stats, seen_local):
    if not _accept(text, stats, seen_local):
        return False
    r = quality_reason(text)
    if r:
        stats[r] = stats.get(r, 0) + 1
        return False
    return True
B.accept = accept

if __name__ == '__main__':
    B.main()
