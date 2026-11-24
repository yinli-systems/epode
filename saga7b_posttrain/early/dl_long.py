"""Long-context SFT sets with permissive / unstated-but-research licenses. ChatQA2 long SFT is NOT downloaded (non-commercial, OpenAI ToU)."""
import os, json
os.environ['HF_HUB_OFFLINE'] = '0'
from huggingface_hub import snapshot_download, HfApi
D = '/opt/saga_loop/dl/long'; os.makedirs(D, exist_ok=True)
for r in ['THUDM/LongAlign-10k', 'THUDM/LongWriter-6k', 'caskcsg/LongMagpie_multidoc_longcontext_dataset']:
    try:
        i = HfApi().dataset_info(r); lic = (i.card_data or {}).get('license') if i.card_data else None
        snapshot_download(r, repo_type='dataset', local_dir=f"{D}/{r.replace('/', '__')}", max_workers=8)
        print('DONE', r, 'license=', lic, flush=True)
    except Exception as e: print('FAIL', r, str(e)[:150], flush=True)
