"""After the private-storage stop: remove the empty e06-start branch (only if it points at main), push the corrected
Canto card, create the collection. usage: fix_canto.py SRC_ROOT"""
import os, sys
from huggingface_hub import HfApi, CommitOperationAdd
SRC = sys.argv[1]; api = HfApi(token=open('/opt/t18/secrets/hf.token').read().strip()); R = 'Epode/Canto-3.3B-Base'
b = {x.name: x.target_commit for x in api.list_repo_refs(R).branches}
if 'e06-start' in b:
    assert b['e06-start'] == b['main'], 'e06-start has its own commits: not deleting'
    api.delete_branch(R, branch='e06-start'); print('DELETED_EMPTY_BRANCH e06-start (was', b['main'][:8], '= main)')
c = api.create_commit(R, [CommitOperationAdd('README.md', os.path.join(SRC, 'cards', 'Canto-3.3B-Base', 'README.md'))],
                      commit_message='Card: E06 start checkpoint stays in archive-original (private storage limit)')
print('CARD_OK', c.oid[:8])
slug = next((x.slug for x in api.list_collections(owner='Epode') if x.title == 'Epode MoE Base Family'), None)
if slug is None:
    slug = api.create_collection(title='Epode MoE Base Family', namespace='Epode', private=True,
                                 description='Sparse mixture-of-experts base models trained from scratch: Note 0.5B, Verse 1B, Canto 3.3B (Saga 7B to follow).').slug
have = {i.item_id for i in api.get_collection(slug).items}
for r in ('Epode/Note-0.5B-Base', 'Epode/Verse-1B-Base', 'Epode/Canto-3.3B-Base'):
    if r not in have:
        api.add_collection_item(slug, item_id=r, item_type='model')
print('COLLECTION', slug, [i.item_id for i in api.get_collection(slug).items])
