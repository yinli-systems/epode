"""Deletes Epode/video-model-node0-rescue (2026-11-21, after confirming it is the only copy of
node0/w0_r000087.pt). Refuses if the repo holds anything other than that one checkpoint."""
from huggingface_hub import HfApi
api = HfApi(token=open('/opt/t18/secrets/hf.token').read().strip()); R = 'Epode/video-model-node0-rescue'
files = sorted(s.rfilename for s in api.model_info(R).siblings)
assert files == ['.gitattributes', 'node0/w0_r000087.pt'], files
api.delete_repo(R, repo_type='model'); print('DELETED', R, files)
print('REMAINING', sorted(m.id for m in api.list_models(author='Epode')))
