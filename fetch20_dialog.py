"""(v20 sources) Fetch the raw files of the candidate v20 datasets (natural human dialogue, logic, high-quality Chinese) into /opt/data20/raw.
Only downloads; nothing is used for training before the audit, decontamination and key-balance checks of build20.py."""
import os, sys, json, time, traceback
from huggingface_hub import snapshot_download
tok = None
try: tok = open('/root/.kf_hf_token').read().strip() or None
except Exception: pass
SETS = [  # (name, repo, allow_patterns)
    ('oasst1', 'OpenAssistant/oasst1', None), ('oasst2', 'OpenAssistant/oasst2', None),
    ('no_robots', 'HuggingFaceH4/no_robots', None), ('dolly15k', 'databricks/databricks-dolly-15k', None),
    ('dailydialog', 'roskoN/dailydialog', None), ('dailydialog_b', 'pixelsandpointers/better_daily_dialog', None),
    ('topical_chat', 'Conversational-Reasoning/Topical-Chat', None), ('wow', 'chujiezheng/wizard_of_wikipedia', None),
    ('empathetic', 'Estwld/empathetic_dialogues_llm', None), ('multiwoz', 'pfb30/multi_woz_v22', None),
    ('proofwriter', 'tasksource/proofwriter', None), ('folio', 'tasksource/folio', None), ('folio_yale', 'yale-nlp/FOLIO', None),
    ('clutrr', 'CLUTRR/v1', None), ('entailmentbank', 'tasksource/entailmentbank', None), ('mnli', 'nyu-mll/multi_nli', None),
    ('esnli', 'presencesw/esnli', None), ('logiqa2', 'tasksource/logiqa-2.0-nli', None),
    ('zhwiki', 'wikimedia/wikipedia', ['20231101.zh/*']), ('coig_cqia', 'BAAI/COIG-CQIA', None),
    ('hc3_zh', 'Hello-SimpleAI/HC3-Chinese', None), ('zhihu_kol', 'wangrui6/Zhihu-KOL', None),
    ('c3', 'dataset-org/c3', None), ('cmrc2018', 'hfl/cmrc2018', None), ('drcd', 'hfl/drcd', None),
]
os.makedirs('/opt/data20/raw', exist_ok=True); rep = {}
for name, repo, pats in SETS:
    t0 = time.time()
    try:
        p = snapshot_download(repo, repo_type='dataset', local_dir=f'/opt/data20/raw/{name}', allow_patterns=pats, token=tok, max_workers=4)
        n = sum(len(f) for _, _, f in os.walk(p)); sz = sum(os.path.getsize(os.path.join(d, x)) for d, _, f in os.walk(p) for x in f)
        rep[name] = dict(repo=repo, ok=True, files=n, mb=round(sz / 2**20, 1), s=round(time.time() - t0))
    except Exception as e:
        rep[name] = dict(repo=repo, ok=False, error=type(e).__name__ + ': ' + str(e)[:160].replace(tok or '\0', '***'))
    print('DL20', name, json.dumps(rep[name]), flush=True)
json.dump(rep, open('/opt/data20/raw/_download.json', 'w'), indent=1); print('DL20_DONE', sum(v['ok'] for v in rep.values()), 'of', len(rep), flush=True)
