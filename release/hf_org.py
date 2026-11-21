"""Organisation-level changes on huggingface.co/Epode (runs on pod M; the token stays in its file):
  1. README Space (Epode/README, static, public): the organisation card from release/cards/_org/
  2. Prelude-1B-Base and Lyric-135M: the one-line "not part of the MoE family" note inserted under the first heading of
     their current README (their other content unchanged)
  3. unrelated public repos set to private (reversible in the repo settings): Epode/goemotions-roberta-large-focal-sota,
     Epode/qwen2.5-coder-7b-solidity-lora (models), Epode/genz-contextual-abusive-slang-v2-silver (dataset)
usage: hf_org.py SRC_ROOT [--go]   (without --go: prints the plan and the edited READMEs only)"""
import json, os, re, sys
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download

SRC, GO, SKIP_PRIVATE = sys.argv[1], '--go' in sys.argv, '--skip-private' in sys.argv   # private storage is full: hold step 3
api = HfApi(token=open('/opt/t18/secrets/hf.token').read().strip())
O = os.path.join(SRC, 'cards', '_org')
notes = json.load(open(os.path.join(O, 'notes.json')))
PRIVATE = [('Epode/goemotions-roberta-large-focal-sota', 'model'), ('Epode/qwen2.5-coder-7b-solidity-lora', 'model'),
           ('Epode/genz-contextual-abusive-slang-v2-silver', 'dataset')]

print('== 1. Space Epode/README (static, public): README.md', os.path.getsize(os.path.join(O, 'README.md')), 'bytes + index.html')
edited = {}
for repo, note in notes.items():
    p = hf_hub_download(repo, 'README.md', token=api.token, force_download=True)
    t = open(p).read()
    if 'Not part of the Epode MoE base family' in t:
        print('== 2.', repo, 'note already present'); continue
    m = re.search(r'^# .*\n', t, re.M)
    assert m, f'{repo}: no heading'
    edited[repo] = t[:m.end()] + '\n' + note + t[m.end():]
    print('== 2.', repo, 'insert after', repr(m.group(0).strip()), '->', len(t), '->', len(edited[repo]), 'bytes')
for repo, kind in PRIVATE:
    info = api.dataset_info(repo) if kind == 'dataset' else api.model_info(repo)
    print('== 3.', kind, repo, 'now', 'private' if info.private else 'public', '-> private')
if not GO:
    for repo, t in edited.items():
        print('\n---- edited head of', repo, '----\n' + t[:900])
    print('PLAN_ONLY'); sys.exit()
api.create_repo('Epode/README', repo_type='space', space_sdk='static', private=False, exist_ok=True)
api.create_commit('Epode/README', repo_type='space', commit_message='Organisation card',
                  operations=[CommitOperationAdd('README.md', os.path.join(O, 'README.md')),
                              CommitOperationAdd('index.html', os.path.join(O, 'index.html'))])
print('SPACE_OK')
for repo, t in edited.items():
    api.create_commit(repo, [CommitOperationAdd('README.md', t.encode())], commit_message='Note: not part of the Epode MoE base family')
    print('NOTE_OK', repo)
for repo, kind in ([] if SKIP_PRIVATE else PRIVATE):
    api.update_repo_settings(repo, private=True, repo_type=kind)
    print('PRIVATE_OK', repo)
print('HF_ORG_DONE')
