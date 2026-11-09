#!/usr/bin/env python3
"""Upload the staged 1B MoE to a new PRIVATE Hugging Face repo with the login already on this machine, then verify that
every local file is on the Hub with the same size (and, for LFS files, the same SHA-256).
usage: hf_upload15.py <stage_dir> <repo_id>
"""
import hashlib, os, sys
from huggingface_hub import HfApi


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def main():
    st, repo = sys.argv[1:3]
    api = HfApi()
    if api.repo_exists(repo):
        raise SystemExit(f'{repo} already exists; not overwriting')
    api.create_repo(repo, private=True)
    api.upload_folder(folder_path=st, repo_id=repo, commit_message='Keyframe 1B MoE: final mid-trained weights and end-of-pretraining weights')
    info = api.model_info(repo, files_metadata=True)
    remote = {s.rfilename: s for s in info.siblings}
    bad = 0
    for root, _, files in os.walk(st):
        for fn in files:
            p = os.path.join(root, fn); rel = os.path.relpath(p, st); r = remote.get(rel)
            ok = r is not None and r.size == os.path.getsize(p)
            if ok and r.lfs:
                ok = r.lfs.sha256 == sha256(p)
            bad += not ok
            print('OK ' if ok else 'BAD', rel, os.path.getsize(p), flush=True)
    print('PRIVATE', info.private, 'FILES', len(remote), 'BAD', bad)
    print('UPLOAD_VERIFIED' if bad == 0 and info.private else 'UPLOAD_PROBLEM', flush=True)


if __name__ == '__main__':
    main()
