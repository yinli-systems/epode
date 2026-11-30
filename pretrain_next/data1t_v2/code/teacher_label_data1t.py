#!/usr/bin/env python3
"""teacher_label_data1t.py (COPY of data500b/pipeline/teacher_label.py; diff: GPU_UTIL, ATTN_BACKEND, MAX_LEN, REVERSE env (2 labellers from both ends; parse dedups by id); used with Qwen3-30B-A3B FP8 judge)
teacher_label.py - teacher-labelled document quality (the strong version of quality_score.py). CPU prep now; GPU run needs the OK.

  teacher_label.py prep --per-lang en=200000,zh=200000,ar=200000,math=100000,code=100000 --out /opt/pretrain_next/data500b/clf/teacher/prompts
      Stratified sample from clean/ (fallback norm/): equal share per source inside a language/group, and inside a source equal
      share per heuristic bin (dataset score / filter signals in meta) so good and bad documents are both covered. Each document
      is shown as its first ~6,400 chars + last ~1,600 chars (the ending is needed to judge truncation). Writes
      prompts/<lang>/part-NNN.jsonl: {"id","lang","group","source","prompt"}.
  teacher_label.py run --prompts DIR --out DIR --model /opt/hf17/hub/models--nvidia--Qwen3.8-Flash-Next-NVFP4 [--minutes 28]
      vLLM offline batch (run with /opt/vllm-q38-venv/bin/python, inside `flock /opt/pretrain_next/.gpu_lock`), stops itself after
      --minutes so one segment holds the lock <= 30 min; resumable (skips ids already labelled). NOT RUN YET (GPU needs approval).
  teacher_label.py parse --out DIR      -> labels.jsonl {id, score 0-5, grade A-D, flags[]} + parse-failure rate
Then: quality_score.py train on teacher labels (fastText per language), and the encoder distillation (see README_zh.md section 5).
"""
import argparse, collections, glob, io, json, os, random, re, sys, time

ROOT = '/opt/pretrain_next/data500b'
RUBRIC = {
'en': """You are a strict data editor choosing documents for training a language model. Grade the document below.
A = informative, coherent, well written, complete (natural ending); teaches or explains, good literature, clean code, correct solution.
B = fine and clean but ordinary (plain news, routine docs, average code).
C = low value: thin content, heavy navigation/boilerplate, listicle, shallow product copy, auto-generated stub, awkward translation.
D = harmful: spam/SEO, keyword stuffing, garbled OCR/encoding, machine-translated gibberish, truncated mid-sentence, repeated
paragraphs or lines (loops), link/tag lists, numbers without context, templated pages, cookie/legal boilerplate, adult/gambling,
minified/generated code, data dumps.
Also give score 0-5 (5 = best textbook / encyclopedia quality) and flags from: truncated, loop, boilerplate, machine_translated,
spam, garbled, toxic, personal_data, none.
Answer with JSON only: {"grade": "A|B|C|D", "score": 0-5, "flags": [...]}""",
}
RUBRIC['zh'] = RUBRIC['en'] + '\nThe document is in Chinese; judge it as a native Chinese editor would (fluency, 机翻腔, 标题党, 广告软文).'
RUBRIC['ar'] = RUBRIC['en'] + ('\nThe document is in Arabic; judge it as a native Arabic editor would. Modern Standard Arabic and '
                               'classical Arabic are fine; heavy dialect is at most B; machine-translated Arabic is C or D.')
RUBRIC['math'] = RUBRIC['en'] + '\nThe document is mathematical; a correct, clear, concise solution or exposition is A; wrong or garbled maths is D.'
RUBRIC['code'] = RUBRIC['en'] + '\nThe document is source code or about code; readable, idiomatic, complete code is A; boilerplate, generated, minified or broken code is D.'
JSON_RE = re.compile(r'\{[^{}]*\}')


def read_lines(path):
    import zstandard as zstd
    with open(path, 'rb') as fh:
        yield from io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding='utf-8', errors='replace')


def view(text):
    return text if len(text) <= 8000 else text[:6400] + '\n[... middle omitted ...]\n' + text[-1600:]


def bin_of(rec):
    m = rec.get('meta') or {}
    for k in ('score', 'qwen', 'q', 'int_score', 'hplt_doc_score'):
        if isinstance(m.get(k), (int, float)):
            return f'{k}:{round(float(m[k]) * 2) / 2}'
    return 'none'


def prep(a):
    want = dict(kv.split('=') for kv in a.per_lang.split(','))
    rng = random.Random(29)
    for key, n in want.items():
        n = int(n)
        groups = ['math'] if key == 'math' else ['code'] if key == 'code' else None
        srcs = []
        for root in (f'{ROOT}/clean', f'{ROOT}/norm'):
            for d in sorted(glob.glob(f'{root}/*/*')):
                g, s = d.split('/')[-2:]
                if (groups and g in groups) or (not groups and g not in ('math', 'code')):
                    if s not in [x[1] for x in srcs] and glob.glob(f'{d}/part-*.jsonl.zst'):
                        srcs.append((g, s, d))
        per_src = max(1, n // max(1, len(srcs))); out_dir = f'{a.out}/{key}'; os.makedirs(out_dir, exist_ok=True)
        fo = open(f'{out_dir}/part-000.jsonl', 'w'); total = 0
        for g, s, d in srcs:
            bins = collections.defaultdict(list); files = sorted(glob.glob(f'{d}/part-*.jsonl.zst')); rng.shuffle(files)
            seen = 0
            for f in files[:8]:
                for line in read_lines(f):
                    rec = json.loads(line); l = (rec.get('lang') or '')[:2]
                    if not groups and l != key: continue
                    b = bins[bin_of(rec)]; seen += 1
                    if len(b) < per_src: b.append(rec)
                    elif rng.random() < 0.05: b[rng.randrange(len(b))] = rec
                    if seen > per_src * 6: break
                if seen > per_src * 6: break
            pool = [r for b in bins.values() for r in b]; rng.shuffle(pool)
            k = max(1, per_src // max(1, len(bins)))
            pick = [r for b in bins.values() for r in b[:k]]
            pick += [r for r in pool if r not in pick][:max(0, per_src - len(pick))]
            for r in pick[:per_src]:
                lang = key if key in RUBRIC and key not in ('math', 'code') else key
                fo.write(json.dumps(dict(id=r['id'], lang=(r.get('lang') or ''), group=g, source=s, bin=bin_of(r),
                                         prompt=RUBRIC[lang] + '\n\n<document>\n' + view(r['text']) + '\n</document>'), ensure_ascii=False) + '\n')
                total += 1
        fo.close(); print('PREP', key, 'sources', len(srcs), 'prompts', total, flush=True)


def run(a):
    from vllm import LLM, SamplingParams
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    done = set()
    for f in glob.glob(f'{a.out}/*.jsonl'):
        done |= {json.loads(l)['id'] for l in open(f)}
    llm = LLM(model=a.model, max_model_len=int(os.environ.get('MAX_LEN','4096')), gpu_memory_utilization=float(os.environ.get('GPU_UTIL','0.85')), enable_prefix_caching=True, **({'attention_backend': os.environ['ATTN_BACKEND']} if os.environ.get('ATTN_BACKEND') else {}))
    sp = SamplingParams(temperature=0.0, max_tokens=60)
    for f in sorted(glob.glob(f'{a.prompts}/*/part-*.jsonl'), reverse=bool(os.environ.get('REVERSE'))):
        rows = [json.loads(l) for l in open(f)]; rows = [r for r in rows if r['id'] not in done]
        for i in range(0, len(rows), 4096):
            if (time.time() - t0) / 60 > a.minutes: print('SEGMENT_END'); return
            batch = rows[i:i + 4096]
            msgs = [[{'role': 'user', 'content': r['prompt']}] for r in batch]
            outs = llm.chat(msgs, sp, chat_template_kwargs={'enable_thinking': False})
            with open(f'{a.out}/labels_{os.getpid()}.jsonl', 'a') as fo:
                for r, o in zip(batch, outs):
                    fo.write(json.dumps(dict(id=r['id'], lang=r['lang'], source=r['source'], raw=o.outputs[0].text,
                                             in_tok=len(o.prompt_token_ids)), ensure_ascii=False) + '\n')
            print(f'{time.strftime("%H:%M:%S")} {f} {i + len(batch)}/{len(rows)}', flush=True)


def parse(a):
    ok = bad = 0; c = collections.Counter(); seen = set()
    with open(f'{a.out}/labels.parsed.jsonl', 'w') as fo:
        for f in glob.glob(f'{a.out}/labels_*.jsonl'):
            for l in open(f):
                r = json.loads(l)
                if r['id'] in seen: continue
                seen.add(r['id']); m = JSON_RE.search(r['raw'])
                try:
                    j = json.loads(m.group(0)); sc = float(j['score']); gr = str(j['grade'])[:1]
                    fo.write(json.dumps(dict(id=r['id'], lang=r['lang'], source=r['source'], score=sc, grade=gr, flags=j.get('flags', [])), ensure_ascii=False) + '\n')
                    ok += 1; c[gr] += 1
                except Exception:
                    bad += 1
    print('PARSE ok', ok, 'failed', bad, dict(c))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['prep', 'run', 'parse'])
    ap.add_argument('--per-lang', default='en=200000,zh=200000,ar=200000,math=100000,code=100000')
    ap.add_argument('--out', default=f'{ROOT}/clf/teacher/prompts'); ap.add_argument('--prompts', default=f'{ROOT}/clf/teacher/prompts')
    ap.add_argument('--model', default='/opt/hf17/hub/models--nvidia--Qwen3.8-Flash-Next-NVFP4'); ap.add_argument('--minutes', type=float, default=28)
    a = ap.parse_args()
    dict(prep=prep, run=run, parse=parse)[a.cmd](a)


if __name__ == '__main__':
    main()
