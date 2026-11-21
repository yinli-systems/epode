"""Canto revision e06-start (after the private-storage stop), corrected Canto card on main, then the three unrelated
public repos set to private. usage: hf_e06.py SRC_ROOT"""
import hashlib, os, sys
from huggingface_hub import HfApi, CommitOperationAdd
SRC = sys.argv[1]; api = HfApi(token=open('/opt/t18/secrets/hf.token').read().strip()); R = 'Epode/Canto-3.3B-Base'
man = dict(l.split()[::-1] for l in open(os.path.join(SRC, 'MD5SUMS')) if l.strip())
d = os.path.join(SRC, 'canto_e06'); files = sorted(os.listdir(d))
for f in files:
    h = hashlib.md5()
    with open(os.path.join(d, f), 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 24), b''): h.update(b)
    assert h.hexdigest() == man['canto_e06/' + f], f
print('MD5_OK canto_e06', len(files))
main = {b.name: b.target_commit for b in api.list_repo_refs(R).branches}['main']
c = api.create_commit(R, [CommitOperationAdd('README.md', os.path.join(SRC, 'cards', 'Canto-3.3B-Base', 'README.md'))],
                      commit_message='Card: e06-start revision')
print('CARD_OK', c.oid[:8])
api.create_branch(R, branch='e06-start', revision=c.oid, exist_ok=True)
ops = [CommitOperationAdd(f, os.path.join(d, f)) for f in files]
ops.append(CommitOperationAdd('README.md', os.path.join(SRC, 'cards', 'Canto-3.3B-Base', 'README_e06-start.md')))
c2 = api.create_commit(R, ops, revision='e06-start', commit_message='Revision e06-start in the release format')
print('COMMIT e06-start', c2.oid[:8])
for repo, kind in (('Epode/goemotions-roberta-large-focal-sota', 'model'), ('Epode/qwen2.5-coder-7b-solidity-lora', 'model'),
                   ('Epode/genz-contextual-abusive-slang-v2-silver', 'dataset')):
    api.update_repo_settings(repo, private=True, repo_type=kind); print('PRIVATE_OK', repo)
print('E06_DONE')
