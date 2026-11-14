from huggingface_hub import HfApi
api = HfApi()
for r in ['deepmind/pg19', 'emozilla/pg19', 'manu/project_gutenberg', 'sedthh/gutenberg_english']:
    try:
        info = api.dataset_info(r, files_metadata=True)
        fs = [(s.rfilename, s.size or 0) for s in info.siblings if s.rfilename.endswith(('.parquet', '.jsonl', '.json.gz', '.txt'))]
        lic = (info.card_data or {}).get('license') if info.card_data else None
        print(r, 'license', lic, 'gated', info.gated, 'files', len(fs), 'GB', round(sum(x[1] for x in fs) / 1e9, 2), [f for f, _ in fs][:4], flush=True)
    except Exception as e:
        print(r, 'ERR', type(e).__name__, str(e)[:80], flush=True)
