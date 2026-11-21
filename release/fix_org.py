"""Epode is a personal account: the README Space becomes a rendered landing page (new title + index.html), and the note on
Prelude / Lyric points at it instead of an "organisation page". usage: fix_org.py SRC_ROOT"""
import json, os, sys
from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
SRC = sys.argv[1]; O = os.path.join(SRC, 'cards', '_org'); api = HfApi(token=open('/opt/t18/secrets/hf.token').read().strip())
c = api.create_commit('Epode/README', repo_type='space', commit_message='Landing page: rendered family table',
                      operations=[CommitOperationAdd('README.md', os.path.join(O, 'README.md')), CommitOperationAdd('index.html', os.path.join(O, 'index.html'))])
print('SPACE_OK', c.oid[:8])
new = json.load(open(os.path.join(O, 'notes.json')))
for repo, note in new.items():
    t = open(hf_hub_download(repo, 'README.md', token=api.token, force_download=True)).read()
    i = t.find('> **Not part of the Epode MoE base family.**'); j = t.find('\n', i)
    assert i >= 0 and j > i, repo
    t2 = t[:i] + note.rstrip('\n') + t[j:]
    if t2 != t:
        api.create_commit(repo, [CommitOperationAdd('README.md', t2.encode())], commit_message='Note: link to the Epode page')
    print('NOTE_OK', repo, len(t), '->', len(t2))
