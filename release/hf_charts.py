"""Adds the same-tier benchmark charts: card + assets/bars_<model>.png on each model repo (main), bars_saga.png on the
landing page Space. usage: hf_charts.py SRC_ROOT"""
import os, sys
from huggingface_hub import HfApi, CommitOperationAdd
SRC = sys.argv[1]; C = os.path.join(SRC, 'cards'); api = HfApi(token=open('/opt/t18/secrets/hf.token').read().strip())
for repo, k in (('Epode/Note-0.5B-Base', 'note'), ('Epode/Verse-1B-Base', 'verse'), ('Epode/Canto-3.3B-Base', 'canto')):
    d = os.path.join(C, repo.split('/')[1])
    c = api.create_commit(repo, [CommitOperationAdd('README.md', os.path.join(d, 'README.md')),
                                 CommitOperationAdd(f'assets/bars_{k}.png', os.path.join(d, 'assets', f'bars_{k}.png'))],
                          commit_message='Card: same-tier benchmark chart (same harness, active parameters shown)')
    print('CHART_OK', repo, c.oid[:8])
O = os.path.join(C, '_org')
c = api.create_commit('Epode/README', repo_type='space', commit_message='Landing page: Saga same-tier chart',
                      operations=[CommitOperationAdd(f, os.path.join(O, f)) for f in ('README.md', 'index.html', 'bars_saga.png')])
print('SPACE_OK', c.oid[:8])
