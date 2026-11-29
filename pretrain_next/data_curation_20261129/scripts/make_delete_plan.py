#!/usr/bin/env python3
"""make_delete_plan.py  raw/ws_files.tsv scripts/copy_plan.tsv [copy_log.tsv] -> DELETE_PLAN.tsv + delete_plan_summary.json
Proposes deletions only (nothing is deleted). Files < 8 MiB (code, logs, configs, manifests) are never proposed.
Excluded entirely: eval/benchmark data, model weights/checkpoints (not data; outside this brief), paths read by running jobs."""
import collections, json, os, re, sys

ws, plan = sys.argv[1], sys.argv[2]
log = sys.argv[3] if len(sys.argv) > 3 else None
CUR = '/workspace/epode_data_curated_20261129/'
copied = {}
for pf in plan.split(','):
    for l in open(pf):
        s, d = l.rstrip('\n').split('\t'); copied[s] = CUR + d
OPEN = set()
for f in ('open_newpod.txt', 'open_epode.txt'):
    if os.path.exists(f): OPEN |= {l.strip() for l in open(f) if l.startswith('/workspace/')}
ok = set()
if log:
    for l in open(log):
        r = json.loads(l)
        if r.get('status') == 'OK': ok.add(r['src'])

EXCL = [  # (regex, why) -> not in plan
    (r'^(saga_foundation_100b_20261126|flagship_1t_20261129|epode_data_curated_20261129)/', 'out of scope / active other session / curated output'),
    (r'^saga_loop/setup_podk_1126/', 'in use by a running process'),
    (r'(^|/)(evals?|evaluations?|benchmarks?|bench_cache|evalpod_results|evalsets|decon18|gpqa)(/|$)|hf17|^kf_eval|^ev41_xfer|^ev1120|^frontier18|samples_[a-z0-9_]+.*\.jsonl$|hfds\.tar', 'eval / benchmark data (keep)'),
    (r'\.(pt|safetensors|bin\.index\.json|onnx|gguf)$|/(models?|model_bf16|model_fp8|weights|ckpt|checkpoints|exports|hfx|qwen3_30b_fp8|encoders)/|^saga_backup_1121_models|^epode_rag/', 'model weights / not training data (outside this brief)'),
    (r'venv\.tar$|repo_code\.tar$|/bge-m3/|\.so$', 'software / model, not data (outside this brief)'),
    (r'/records_20261128/|^saga_records_20261128', 'records'),
]
RULES = [  # (regex, reason, note)
    (r'^epode_posttrain_upgrade_20261126/source_release_v1/|^chat_data_1123/decon/|saga_chat/data/mix/|saga_chat/data/code6/|^saga_data_v2_20261125/clean/|^chat_v3_in/|distill/out/en500_N2\.ver|^keyframe_v12_20261106/pt2/|^epode_posttrain_upgrade_20261126/canto_dual_prep_v1/', 'MID_QUALITY_USER_DROP', 'sample A/B 58-85% (below bar); user 11-29: drop everything not clearly high quality'),
    (r'/saga_chat/data/dpo/|/dpo4_m/|^saga_dpo_1122/|/dpo[34]/', 'OFF_POLICY_DPO', 'preference pairs sampled from old models; records_20261128: reused off-policy pairs lose, regenerate on-policy'),
    (r'\.partial$|\.part$|\.tmp$', 'INCOMPLETE_PARTIAL', 'unfinished write left by an interrupted job'),
    (r'distill/out/en500_(K|N1|N2)(\.v1)?\.jsonl$', 'SUPERSEDED', 'unverified / v1 generation; the .ver.jsonl (verified) file is kept'),
    (r'/dl/long/nvidia__ChatQA2', 'REDOWNLOADABLE_RAW', 'unmodified HF download (nvidia/ChatQA2-Long-SFT-data)'),
    (r'kodcode|code_kod|math_worked', 'BANNED_SOURCE', 'KodCode chat-style code / long-LaTeX worked maths: hurt HumanEval / GSM8K (records_20261128)'),
    (r'^saga_chat_2b_20261125/clean/final_v1/', 'SUPERSEDED', 'epode source_release_v1 is the re-checked, quarantined release of this file (SOURCE_RELEASE.json sha match)'),
    (r'^chat_data_1123/clean/', 'SUPERSEDED', 'chat_data_1123/decon = same files after 13-gram decontamination (kept)'),
    (r'^saga_loop/backup_1126/reels_s5c?/|/pack_[^/]*/|/packed/|/pack/|kdpack|\.u32$|rows\.bin|/pack_test/|/pack_val/', 'DERIVED_TOKENIZED', 'packed / tokenised artefact; text source kept or dropped separately'),
    (r'^keyframe_v12_20261106/backup_podB/', 'DERIVED_TOKENIZED', 'bpe49152 reel tar backups of public HF datasets (data13/14/16); data500b rebuilds from raw at a higher bar; data14 also holds bench_cache copies of CMMLU/C-Eval that exist in hf17 tars'),
    (r'^keyframe_v12_20261106/reels14mid_[AB]\.tar', 'DUPLICATE', 'tar of reels14mid/ (extracted copy exists)'),
    (r'\.(u16|npy)$', 'DERIVED_TOKENIZED', 'old-tokenizer reels of public HF data; re-derivable from HF / data500b'),
    (r'/dl/fw2_|/dl/wiki_|/dl/pg19|/dl/zh_fineweb_edu|/dl/code/|/dl/k3/|/dl/sem/|/dl/aya|/dl/synth/|/dl/long/caskcsg|^kf_data41/raw|/raw/|\.parquet$|\.json\.gz$|\.jsonl\.gz$', 'REDOWNLOADABLE_RAW', 'unmodified HF download; the processed / curated version is kept or the source is rebuilt by data500b'),
    (r'kcpt2/(fineweb_edu|wiki_en|zh_edu|wiki_zh)|kmix/(fineweb_edu|wiki_en|zh_edu|wiki_zh|finemath)|cpt_v1/', 'DUP_OF_DATA500B', 'same public source is rebuilt in data500b/flagship (fineweb_edu, wikipedia, cci/zh, pes2o/doab, finemath)'),
    (r'kcpt2/nemo_hq|kcpt2/pg19|cpt2/|kshards3/(nemo_|fp_table)|reels14mid/(flan|synth_qa|fc_mmlu)|kmix/', 'LOW_QUALITY', 'sample score below bar (see QUALITY table)'),
    (r'', 'INTERMEDIATE_OR_OTHER', 'intermediate generation inputs/requests/samples, older post-train mixes, unverified outputs'),
]
SCORE_NOTE = {'kcpt2/nemo_hq': 'D 36% (30% truncated mid-sentence)', 'kcpt2/pg19': 'D 42% (truncated)', 'cpt2/books': 'D 68%, 48% bench hits',
              'cpt2/': 'D 25-33% (truncated)', 'kshards3/nemo_fact': 'D 48% (repetition)', 'kshards3/nemo_gen': 'D 24%', 'kshards3/nemo_mc': 'D 20% MCQ templates',
              'kshards3/fp_table': 'D 17%', 'reels14mid/flan': 'D 38%', 'reels14mid/synth_qa': 'D 37% truncated', 'kmix/': 'C/D 49% (mixed slices)'}

deferred = []; rows = []; summ = collections.defaultdict(lambda: [0, 0]); excl = collections.defaultdict(lambda: [0, 0])
for l in open(ws):
    p = l.rstrip('\n').split('\t')
    if len(p) < 4: continue
    top, rel, sz = p[0], p[1], int(p[2]); key = f'{top}/{rel}'; path = '/workspace/' + key
    why = next((w for rx, w in EXCL if re.search(rx, key)), None)
    if why:
        excl[why][0] += 1; excl[why][1] += sz; continue
    if sz < 8 << 20: continue
    if path in OPEN:
        deferred.append((path, sz, 'HELD_OPEN', '', 'open by a process (my stuck D-state reads on new pod): delete only after it exits')); continue
    if path in copied and path not in ok:
        continue                                   # KEEP whose curated copy is not verified: original is the only copy
    if path in copied:
        st = 'verified'
        reason, note, kept = 'COPIED_TO_CURATED', f'decontaminated copy {st} (readback sha256)', copied[path]
    else:
        reason, note = next((r, n) for rx, r, n in RULES if re.search(rx, key)); kept = ''
        if reason == 'LOW_QUALITY':
            note += ': ' + next((v for k, v in SCORE_NOTE.items() if k in key), '')
    rows.append((path, sz, reason, kept, note)); summ[reason][0] += 1; summ[reason][1] += sz
with open('DELETE_PLAN.tsv', 'w') as f:
    f.write('path\tbytes\treason\tkept_copy\tnote\n')
    for r in sorted(rows, key=lambda r: (r[2], r[0])): f.write('\t'.join(map(str, r)) + '\n')
with open('DELETE_PLAN_DEFERRED.tsv', 'w') as f:
    f.write('path\tbytes\treason\tkept_copy\tnote\n')
    for r in deferred: f.write('\t'.join(map(str, r)) + '\n')
out = dict(deferred=dict(files=len(deferred), GiB=round(sum(r[1] for r in deferred) / 2**30, 1)),proposed={k: dict(files=v[0], GiB=round(v[1] / 2**30, 1)) for k, v in summ.items()},
           total_GiB=round(sum(v[1] for v in summ.values()) / 2**30, 1),
           excluded={k: dict(files=v[0], GiB=round(v[1] / 2**30, 1)) for k, v in excl.items()})
json.dump(out, open('delete_plan_summary.json', 'w'), indent=1); print(json.dumps(out, indent=1))
