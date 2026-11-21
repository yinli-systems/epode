"""Publishes the release folders to the (private) Epode Hugging Face repos; runs on pod M, the token stays in its file.
Per repo, nothing is deleted from history:
  1. branch `archive-original` = the current main (created once, never moved)
  2. one commit on main: delete every file that is not part of the release, add the release folder + README.md
  3. optional revision branches (Verse `pretrain-24000`, Canto `e06-start`): branch from the new main, one commit that
     swaps in that checkpoint's safetensors and a short README pointer
  4. the private collection "Epode MoE Base Family" with the released repos
Every local file is md5-checked against the manifest written next to the folders before anything is sent.
usage: hf_release.py SRC_ROOT [--go]    (without --go: prints the plan only)"""
import hashlib, json, os, sys
from huggingface_hub import HfApi, CommitOperationAdd, CommitOperationDelete

SRC, GO = sys.argv[1], '--go' in sys.argv
api = HfApi(token=open('/opt/t18/secrets/hf.token').read().strip())
PLAN = [('Epode/Note-0.5B-Base', 'note', None), ('Epode/Verse-1B-Base', 'verse', ('pretrain-24000', 'verse_pt24000')),
        ('Epode/Canto-3.3B-Base', 'canto', ('e06-start', 'canto_e06'))]
man = dict(l.split()[::-1] for l in open(os.path.join(SRC, 'MD5SUMS')) if l.strip())


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def files(d):
    out = []
    for root, _, fs in os.walk(os.path.join(SRC, d)):
        for f in fs:
            p = os.path.join(root, f); rel = os.path.relpath(p, os.path.join(SRC, d))
            key = os.path.relpath(p, SRC)
            assert key in man, f'not in manifest: {key}'
            out.append((rel, p, key))
    return sorted(out)


def check(d):
    for rel, p, key in files(d):
        assert md5(p) == man[key], f'md5 mismatch {key}'
    print('MD5_OK', d, len(files(d)), 'files', flush=True)


for repo, d, rev in PLAN:
    check(d)
    if rev:
        check(rev[1])
    info = api.model_info(repo)
    old = [s.rfilename for s in info.siblings]
    new = [rel for rel, _, _ in files(d)] + ['README.md']
    dele = [f for f in old if f not in new and f != '.gitattributes']
    print(f'== {repo} main {info.sha[:8]}: delete {len(dele)} ({", ".join(dele[:12])}{" ..." if len(dele) > 12 else ""}); '
          f'add/replace {len(new)} ({", ".join(new)})', flush=True)
    if rev:
        print(f'   revision {rev[0]}: from new main, swap in {[r for r, _, _ in files(rev[1]) if r.endswith(".safetensors") or r.endswith(".json")]}', flush=True)
    if not GO:
        continue
    refs = [b.name for b in api.list_repo_refs(repo).branches]
    if 'archive-original' not in refs:
        api.create_branch(repo, branch='archive-original', revision=info.sha)
        print('   BRANCH archive-original ->', info.sha[:8], flush=True)
    ops = [CommitOperationDelete(path_in_repo=f) for f in dele]
    ops += [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=p) for rel, p, _ in files(d)]
    ops.append(CommitOperationAdd(path_in_repo='README.md', path_or_fileobj=os.path.join(SRC, 'cards', repo.split('/')[1], 'README.md')))
    c = api.create_commit(repo, ops, commit_message='Release format: safetensors + shared trust_remote_code model, lm-eval 0.4.13 card; old files in branch archive-original')
    print('   COMMIT main', c.oid[:8], flush=True)
    if rev:
        name, rd = rev
        refs = [b.name for b in api.list_repo_refs(repo).branches]
        if name not in refs:
            api.create_branch(repo, branch=name, revision=c.oid)
        main_w = [rel for rel, _, _ in files(d) if 'safetensors' in rel]
        rev_files = files(rd)
        ops = [CommitOperationDelete(path_in_repo=f) for f in main_w if f not in [r for r, _, _ in rev_files]]
        ops += [CommitOperationAdd(path_in_repo=rel, path_or_fileobj=p) for rel, p, _ in rev_files]
        ops.append(CommitOperationAdd(path_in_repo='README.md', path_or_fileobj=os.path.join(SRC, 'cards', repo.split('/')[1], f'README_{name}.md')))
        c2 = api.create_commit(repo, ops, revision=name, commit_message=f'Revision {name} in the release format')
        print('   COMMIT', name, c2.oid[:8], flush=True)
if GO:
    slug = None
    for col in api.list_collections(owner='Epode'):
        if col.title == 'Epode MoE Base Family':
            slug = col.slug
    if slug is None:
        slug = api.create_collection(title='Epode MoE Base Family', namespace='Epode', private=True,
                                     description='Sparse mixture-of-experts base models trained from scratch: Note 0.5B, Verse 1B, Canto 3.3B (Saga 7B to follow).').slug
    have = {i.item_id for i in api.get_collection(slug).items}
    for repo, _, _ in PLAN:
        if repo not in have:
            api.add_collection_item(slug, item_id=repo, item_type='model')
    print('COLLECTION', slug, flush=True)
print('HF_RELEASE_DONE' if GO else 'PLAN_ONLY', flush=True)
