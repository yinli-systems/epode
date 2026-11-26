"""Public synthetic sources -> text shards for build_reels_q.py (2026-11-26, the 5B high-quality synthetic mix).
Writes /opt/saga_loop/kshards3/<domain>/part_NNN.jsonl ({"text": ...}, ~256 MB each), enough raw text per domain for its token target
after decontamination / dedup / quality filtering (1.5x headroom; ~4 characters per token in English, ~1.5 in Chinese):
  nemo_mc    Nemotron-Pretraining-Multiple-Choice   (DeepSeek-V3 / Qwen3-235B)   target 1.5B tokens
  nemo_gen   Nemotron-Pretraining-Generative        (DeepSeek-V3 / Qwen3-235B)   target 0.6B (all of it)
  nemo_fact  Nemotron-Pretraining-Fact-Seeking      (Qwen3-30B, FineWiki)        target 0.8B; short items grouped 8 per document
  fp_faq / fp_tutorial / fp_table / fp_math   FinePhrase rewrites of FineWeb-Edu  target 0.25B each ("No answer" / short dropped)
  zh_cosmo   opencsg chinese-cosmopedia (GLM4 textbook chapters)                 target 0.6B
usage: conv_synth.py [domain ...]   (default: all)"""
import glob, json, os, random, sys
import pyarrow.parquet as pq
S = '/opt/saga_loop/dl/synth'; O = '/opt/saga_loop/kshards3'; R = random.Random(5)
NV = f'{S}/nvidia__Nemotron-Pretraining-Specialized-v1.2'; FP = f'{S}/HuggingFaceFW__finephrase'; ZH = f'{S}/opencsg__chinese-cosmopedia/data'
SPEC = {  # domain: (files glob, how to get text, target tokens, chars per token, group)
    'nemo_mc': (f'{NV}/Nemotron-Pretraining-Multiple-Choice/*.parquet', 'text', 1.5e9, 4.0, 1),
    'nemo_gen': (f'{NV}/Nemotron-Pretraining-Generative/*.parquet', 'text', 0.6e9, 4.0, 1),
    'nemo_fact': (f'{NV}/Nemotron-Pretraining-Fact-Seeking/*.parquet', 'text', 0.8e9, 4.0, 8),
    'fp_faq': (f'{FP}/faq/*.parquet', 'rollout', 0.25e9, 4.0, 1),
    'fp_tutorial': (f'{FP}/tutorial/*.parquet', 'rollout', 0.25e9, 4.0, 1),
    'fp_table': (f'{FP}/table/*.parquet', 'rollout', 0.25e9, 4.0, 1),
    'fp_math': (f'{FP}/math/*.parquet', 'rollout', 0.25e9, 4.0, 1),
    'zh_cosmo': (f'{ZH}/*.parquet', 'text', 0.6e9, 1.5, 1),
}


def texts(files, how):
    for f in files:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            cols = ['text', 'rollout_results'] if how == 'rollout' else ['text']
            for r in pf.read_row_group(g, columns=[c for c in cols if c in pf.schema_arrow.names]).to_pylist():
                if how == 'rollout':
                    rr = r.get('rollout_results') or []
                    t = (rr[0].get('text') or '') if rr and rr[0].get('finish_reason') == 'stop' else ''
                else:
                    t = r.get('text') or ''
                t = t.strip()
                if len(t) >= 80 and t.lower() != 'no answer': yield t


for dom in (sys.argv[1:] or list(SPEC)):
    pat, how, target, cpt, grp = SPEC[dom]; files = sorted(glob.glob(pat)); R.shuffle(files)
    if not files: print('CONV_SKIP', dom, 'no files', flush=True); continue
    os.makedirs(f'{O}/{dom}', exist_ok=True); need = target * cpt * 1.5; chars = docs = part = 0; buf = []; fo = None; fsz = 0

    def emit(t):
        global fo, fsz, part
        if fo is None or fsz > 256 << 20:
            if fo: fo.close()
            fo = open(f'{O}/{dom}/part_{part:03d}.jsonl', 'w'); part += 1; fsz = 0
        line = json.dumps({'text': t}, ensure_ascii=False) + '\n'; fo.write(line); fsz += len(line)

    for t in texts(files, how):
        if grp > 1:
            buf.append(t)
            if len(buf) < grp: continue
            t = '\n\n'.join(buf); buf = []
        emit(t); chars += len(t); docs += 1
        if chars >= need: break
    if fo: fo.close()
    print('CONV', dom, 'docs', docs, 'chars', chars, 'est_tokens', int(chars / cpt), 'parts', part, flush=True)
print('CONV_DONE', flush=True)
