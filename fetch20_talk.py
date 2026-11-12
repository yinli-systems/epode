"""(v20 sources) Fetch more human dialogue sources (raw files only) into /opt/data20/raw. Nothing is used before build20.py filters, audits and decontaminates it."""
import os, json, time
from huggingface_hub import snapshot_download
tok = None
try: tok = open('/root/.kf_hf_token').read().strip() or None
except Exception: pass
SETS = [('mediasum', 'ccdv/mediasum', None), ('samsum', 'knkarthick/samsum', None), ('dialogsum', 'knkarthick/dialogsum', None),
        ('personachat', 'AlekseyKorshuk/persona-chat', None), ('bst', 'ParlAI/blended_skill_talk', None), ('prosocial', 'allenai/prosocial-dialog', None),
        ('kdconv', 'thu-coai/kd_conv_with_kb', None), ('lccc', 'thu-coai/lccc', None), ('crosswoz', 'GEM/CrossWOZ', None), ('naturalconv', 'xywang1/NaturalConv', None),
        ('coig_cqia', 'm-a-p/COIG-CQIA', None), ('cornell', 'spawn99/CornellMovieDialogCorpus', None), ('qmsum', 'pszemraj/qmsum-cleaned', None)]
rep = {}
for name, repo, pats in SETS:
    t0 = time.time()
    try:
        p = snapshot_download(repo, repo_type='dataset', local_dir=f'/opt/data20/raw/{name}', allow_patterns=pats, token=tok, max_workers=4)
        sz = sum(os.path.getsize(os.path.join(d, x)) for d, _, f in os.walk(p) for x in f if '/.cache/' not in d)
        rep[name] = dict(repo=repo, ok=True, mb=round(sz / 2**20, 1), s=round(time.time() - t0))
    except Exception as e:
        rep[name] = dict(repo=repo, ok=False, error=type(e).__name__)
    print('DL21', name, json.dumps(rep[name]), flush=True)
print('DL21_DONE', sum(v['ok'] for v in rep.values()), 'of', len(rep), flush=True)
