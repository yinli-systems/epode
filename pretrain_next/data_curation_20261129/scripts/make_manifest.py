#!/usr/bin/env python3
"""make_manifest.py copy_plan_final.tsv copy_log.tsv score_dir -> MANIFEST.json (one entry per curated dataset dir)."""
import collections, json, os, sys
plan, log, sd = sys.argv[1:4]
st = {}
for l in open(log):
    p = l.rstrip('\n').split('\t'); st[p[2]] = (p[0], int(p[3]), p[4])
# dataset dir -> (score file, source, licence, decon status, notes)
META = {
 'en/synth_distill_en500': ('en500_K_ver', 'in-house teacher distillation (Qwen3.8-Flash-Next) of textbook/web docs into notes/QA, verified (.ver)', 'derived from source licences (cosmopedia/fineweb-edu, ODC-By/Apache)', 'spot-check 0.4-11.6% docs with bench 13-gram (N1: ifeval/math/humaneval) -> run decontam.py before use', 'K/N1/N2; N2 has 25% replies without terminal punctuation'),
 'en/finephrase_fp_faq': ('kshards3_fp_faq', 'HuggingFaceFW/finephrase faq (Saga kshards3 text)', 'ODC-By', '0% sample hits', ''),
 'en/finephrase_fp_tutorial': ('kshards3_fp_tutorial', 'HuggingFaceFW/finephrase tutorial', 'ODC-By', '0% sample hits', ''),
 'math/finephrase_fp_math': ('kshards3_fp_math', 'HuggingFaceFW/finephrase math', 'ODC-By', '0% sample hits', ''),
 'zh/chinese_cosmopedia_zh_cosmo': ('kshards3_zh_cosmo', 'opencsg/chinese-cosmopedia (Saga kshards3)', 'Apache-2.0', '0.4% (mtbench)', ''),
 'math/reels_bpe49152_swallow_math_text': ('reel49_swallow_math_text', 'tokyotech-llm SwallowMath text rewrites, bpe49152 u16 reels (EOT=0)', 'Llama-3.3 community licence (generated)', '2% hits (math500/omni) -> decontam after decode', 'decode with tokenizers/bpe49152.json, re-tokenise'),
 'code/reels_bpe49152_opc_anneal': ('reel49_opc_anneal', 'OpenCoder annealing corpus, bpe49152 u16 reels', 'MIT / per-file', '1.2% hits', 'decode with tokenizers/bpe49152.json'),
 'reasoning/reels_bpe49152_gen_reason': ('reel14mid_gen_reason', 'Dolmino general_reasoning_mix traces, bpe49152 u16 reels', 'ODC-By', '10% docs hit (omni_math/livecodebench/math) -> MUST decontam', 'decode with tokenizers/bpe49152.json'),
 'math/reels_bpe65536_math15_sol_f36': ('reel65_math15_sol_f36', 'kf_data36 math15_sol / _f36 verified solutions, bpe65536 u16 reels', 'mixed public train splits', '5% hits (math/olympiad) -> MUST decontam', 'decode with tokenizers/bpe65536_r1.json'),
 'instruction_chat/epode_source_release_v1': ('epode_source_release_v1', 'Epode post-train release v1 (re-checked saga_chat_2b final_v1; quarantine.jsonl kept separately)', 'per upstream (Dolci/smoltalk2/OpenMathInstruct-2/... )', '1.2% hits', 'train/val/test splits kept'),
 'instruction_chat/chat_data_1123_decon': ('chat1123_clean', 'smoltalk, tulu3 sft/pref, openmath_cot, skywork/ultrafeedback pref, oasst2, opencode_r after 13-gram decon (+ .removed)', 'per upstream (Apache/ODC-By/CC-BY)', 'decontaminated 11-23 (index evals17); spot-check 3.6% residual hits vs index13', ''),
 'instruction_chat/saga_chat_mix_clean': ('sagachat_mix_clean', 'Saga 7B chat mixes v2-v8 (.clean), excl. banned KodCode / math_worked', 'derived (teacher outputs)', '3.6% hits; n5_math 30% hits -> MUST decontam', 'N5 concise maths, IF, NLI, MCQ, multi-turn'),
 'code/saga_chat_code6_verified': ('sagachat_code_pass', 'Saga code6 distill + unit-test-passed completion code', 'derived', '1.6% hits', ''),
 'instruction_chat/saga_distill_n3': ('distill_n3', 'N3 distill (hard IF, multilingual IF, multi-turn), verified', 'derived', '22.6% hits (ifeval) -> MUST decontam', ''),
 'instruction_chat/saga_distill_n4': ('distill_n4n5', 'N4 code/maths distill outputs', 'derived', '3.3% hits', ''),
 'instruction_chat/saga_distill_n5': ('distill_n4n5', 'N5 concise maths distill outputs', 'derived', '3.3% hits', ''),
 'long_context/saga_lc3_synth': ('lc_synth_lc3', 'in-house long-context synth (multi-doc QA, KV retrieval, CoQA chains, multi-turn)', 'derived (wiki/coqa train)', '32.8% docs hit coqa/squad/boolq -> MUST decontam', ''),
 'long_context/THUDM__LongAlign-10k': ('long_align_writer', 'THUDM/LongAlign-10k', 'Apache-2.0', '1.2%', ''),
 'long_context/THUDM__LongWriter-6k': ('long_align_writer', 'THUDM/LongWriter-6k', 'Apache-2.0', '1.2%', ''),
 'long_context/caskcsg__LongMagpie_multidoc': ('long_magpie', 'caskcsg/LongMagpie multidoc long-context', 'per card', '4.1% hits', ''),
 'instruction_chat/saga_data_v2_sft_v2': ('sagadata_v2_sft', 'Saga data v2 SFT (math_big, IF verified, summarise/rewrite, sem)', 'per upstream', '0% hits', ''),
 'instruction_chat/epode_chat_1116': ('epode_chat_1116', 'Epode chat 11-16 SFT train/heldout', 'per upstream', '2.1%', ''),
 'instruction_chat/chat_v3_in': ('chat_v3_in', 'Canto v2-v4 cleaned IF / maths-code / rewrite / RLVR inputs', 'derived', '6.7% hits', ''),
 'eval_decontam_indexes/kf_data17__decon65_index.npy': (None, 'keyframe 13-gram decon index (tok65 ids)', '-', '-', ''),
 'eval_decontam_indexes/kf_data17_decon_v2': (None, 'keyframe decon v2 index', '-', '-', ''),
}
def tok_est(d, b):
    if 'reels_' in d: return b / 2
    if d.startswith('zh/'): return b / 4.5
    if d.startswith('code/'): return b / 3.5
    return b / 4.2
agg = collections.defaultdict(lambda: dict(files=0, bytes=0, ok=0, fail=[]))
for l in open(plan):
    s, d = l.rstrip('\n').split('\t'); k = '/'.join(d.split('/')[:2])
    a = agg[k]; a['files'] += 1; x = st.get(d)
    if x and x[0] == 'OK': a['ok'] += 1; a['bytes'] += x[1]
    else: a['fail'].append(d)
out = []
for k, a in sorted(agg.items()):
    m = META.get(k, (None, '?', '?', '?', ''))
    sc = json.load(open(f'{sd}/{m[0]}.json')) if m[0] and os.path.exists(f'{sd}/{m[0]}.json') else {}
    out.append(dict(path=k, source=m[1], licence=m[2], decon_status=m[3], notes=m[4], files=a['files'], files_verified=a['ok'],
                    not_verified=a['fail'][:20], bytes=a['bytes'], tokens_est=int(tok_est(k, a['bytes'])),
                    quality=dict(sample_n=sc.get('n'), AB=sc.get('AB'), C=sc.get('C'), D=sc.get('D'), bench13_doc_rate=sc.get('decon_doc_rate'),
                                 top_reasons=dict(list((sc.get('reasons') or {}).items())[:5]), score_file=f'quality_scores/{m[0]}.json' if m[0] else None)))
json.dump(dict(created='2026-11-29', root='/workspace/epode_data_curated_20261129',
               method='sample ~240 docs/source; filter_docs v1.2 + data500b index13 13-gram + loop/ending checks (heuristic grade, not human reading)',
               token_estimate='bytes/4.2 en, /4.5 zh, /3.5 code, reels u16 = bytes/2 (old tokenizer ids)', datasets=out),
          open('MANIFEST.json', 'w'), indent=1, ensure_ascii=False)
for o in out: print(f"{o['path']:50s} {o['files_verified']}/{o['files']} {o['bytes']/1e9:6.2f}GB {o['tokens_est']/1e9:6.2f}Bt AB={o['quality']['AB']}")
