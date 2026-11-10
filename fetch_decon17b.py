"""Second pass for the decontamination texts: datasets that need per-config loading or unusual split names."""
import re
from datasets import load_dataset, get_dataset_config_names
import fetch_decon17 as F
OUT = '/opt/evals17/decon'
JOBS = [  # name, repo, configs (None = all), splits
    ('arc_c', 'allenai/ai2_arc', ['ARC-Challenge'], ['test', 'validation']), ('arc_e', 'allenai/ai2_arc', ['ARC-Easy'], ['test', 'validation']),
    ('piqa', 'baber/piqa', [None], ['validation', 'test']), ('siqa', 'lighteval/siqa', [None], ['validation']),
    ('mmlu_redux', 'edinburgh-dawg/mmlu-redux-2.0', None, ['test']), ('supergpqa', 'm-a-p/SuperGPQA', [None], ['train']),
    ('ceval', 'ceval/ceval-exam', None, ['val', 'test']), ('cmmlu', 'haonan-li/cmmlu', None, ['test', 'dev']),
    ('math', 'EleutherAI/hendrycks_math', None, ['test']), ('mgsm', 'juletxara/mgsm', None, ['test']),
    ('mbppplus', 'evalplus/mbppplus', [None], ['test']), ('bigcodebench', 'bigcode/bigcodebench', [None], ['v0.1.4', 'v0.1.3', 'v0.1.2']),
    ('include', 'CohereForAI/include-base-44', None, ['test']), ('ifeval', 'google/IFEval', [None], ['train']),
    ('agieval', 'hails/agieval-sat-math', [None], ['test'])]
for name, repo, cfgs, splits in JOBS:
    n = 0
    try:
        if cfgs is None:
            try: cfgs = get_dataset_config_names(repo)
            except Exception: cfgs = [None]
        with open(f'{OUT}/{name}.txt', 'a') as f:
            for cfg in cfgs:
                for sp in splits:
                    try: ds = load_dataset(repo, cfg, split=sp) if cfg else load_dataset(repo, split=sp)
                    except Exception: continue
                    for row in ds:
                        parts = [t for k in F.TXT_KEYS if k in row for t in F.texts(row[k]) if isinstance(t, str) and len(t.strip()) >= 8]
                        if parts:
                            f.write(re.sub(r'\s+', ' ', ' \n '.join(parts)).strip()[:20000] + '\n'); n += 1
                    break                                   # first split that loads is enough per config
        print('DECON2', name, n, 'configs', len(cfgs), flush=True)
    except Exception as e:
        print('DECON2_FAIL', name, type(e).__name__, str(e)[:150], flush=True)
print('DECON2_DONE', flush=True)

