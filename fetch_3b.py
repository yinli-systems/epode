#!/usr/bin/env python3
"""Raw data for the 3B MoE pretraining mix: more general web text and far more step-by-step math than the 1B.

Downloads table files only (parquet / jsonl / jsonl.zst) anonymously from the Hugging Face Hub into OUT/<repo>/,
skipping files already present with the right size, so a run can be stopped and resumed. Tokenizer-agnostic: the
text is tokenized later, once the 3B tokenizer is chosen. Gated repositories are skipped.
Groups (--group):
  math  step-by-step solutions and the best math web (OpenMathReasoning, OpenMathInstruct-2, MegaMath-web-pro,
        dolmino math, FineMath-4+, InfiWebMath-4+, Nemotron post-training math, NuminaMath-1.5, OpenR1 extended)
  knowledge  knowledge-dense text: English Wikipedia (full), StackExchange, FLAN templates, dolmino wiki, peS2o papers
  web   general web text not filtered for "educational value" (DCLM-baseline, FineWeb sample) for everyday language,
        which is what HellaSwag-style continuation needs
usage: fetch_3b.py --out /workspace/keyframe_data3b/raw --group math|web [--workers 2]
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor

# repo, path prefixes to keep (empty = all tables), cap in GB
GROUPS = {
    'math': [
        ('project-numina/NuminaMath-1.5', [], 1),
        ('open-r1/OpenR1-Math-220k', ['extended/'], 3),
        ('nvidia/OpenMathInstruct-2', ['data/train-'], 12),
        ('nvidia/OpenMathReasoning', ['data/cot-', 'data/tir-'], 47),
        ('allenai/dolmino-mix-1124', ['data/math/'], 25),
        ('HuggingFaceTB/finemath', ['finemath-4plus/', 'infiwebmath-4plus/'], 36),
        ('LLM360/MegaMath', ['megamath-web-pro/'], 53),
        ('nvidia/Nemotron-Post-Training-Dataset-v1', ['data/math'], 30),
    ],
    'knowledge': [
        ('wikimedia/wikipedia', ['20231101.en/'], 25),
        ('allenai/dolmino-mix-1124', ['data/stackexchange/', 'data/wiki/', 'data/flan/'], 40),
        ('allenai/dolmino-mix-1124', ['data/pes2o/'], 40),
    ],
    'web': [
        ('mlfoundations/dclm-baseline-1.0-parquet', ['filtered/'], 45),
        ('HuggingFaceFW/fineweb', ['sample/350BT/'], 15),
    ],
}
TABLE = ('.parquet', '.jsonl', '.jsonl.gz', '.json.gz', '.jsonl.zst', '.json.zst')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--group', required=True, choices=sorted(GROUPS))
    ap.add_argument('--workers', type=int, default=2)
    a = ap.parse_args()
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=False); inv = {}
    for repo, keep, cap in GROUPS[a.group]:
        try:
            info = api.dataset_info(repo, files_metadata=True, token=False)
        except Exception as e:
            print('MISSING', repo, type(e).__name__, flush=True); continue
        if getattr(info, 'gated', False):
            print('GATED_SKIP', repo, flush=True); continue
        files = sorted((s.rfilename, s.size or 0) for s in info.siblings if s.rfilename.endswith(TABLE)
                       and (not keep or any(s.rfilename.startswith(k) for k in keep)))
        pick, used = [], 0
        for fn, sz in files:                    # take files in order until the cap
            if used + sz > cap * 2**30:
                break
            pick.append((fn, sz)); used += sz
        dest = f'{a.out}/{repo.replace("/", "__")}'
        todo = [(fn, sz) for fn, sz in pick if not (os.path.exists(f'{dest}/{fn}') and os.path.getsize(f'{dest}/{fn}') == sz)]
        print('REPO', repo, 'files', len(pick), 'of', len(files), 'GB', round(used / 2**30, 1), 'to_fetch', len(todo), flush=True)

        def get(item):
            fn, sz = item
            for attempt in range(5):
                try:
                    hf_hub_download(repo, fn, repo_type='dataset', token=False, local_dir=dest)
                    return 1
                except Exception as e:
                    print('RETRY', repo, fn, type(e).__name__, str(e)[:80], flush=True); time.sleep(10 * (attempt + 1))
            return 0
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as pool:
            ok = sum(pool.map(get, todo))
        inv[repo] = dict(files=len(pick), fetched=ok, gb=round(used / 2**30, 1), seconds=round(time.time() - t0),
                         license=(info.card_data or {}).get('license') if info.card_data else None)
        print('GOT', repo, json.dumps(inv[repo]), flush=True)
        os.makedirs(a.out, exist_ok=True)
        json.dump(inv, open(f'{a.out}/inventory_{a.group}.json', 'w'), indent=1)
    print('FETCH3B_DONE', a.group, flush=True)


if __name__ == '__main__':
    main()
