# source on the new pod. HF login lives in /opt/hf_home (user's own login; never read or print the token). Never touch /workspace here.
export HF_HOME=/opt/hf_home HF_HUB_CACHE=/opt/hf_home/hub XDG_CACHE_HOME=/opt/cache TMPDIR=/opt/tmp HF_HUB_ENABLE_HF_TRANSFER=1 HF_XET_HIGH_PERFORMANCE=1
unset HF_TOKEN_PATH
PY=/opt/fd1t/venv/bin/python; C=/opt/fd1t/code; cd /opt/fd1t; mkdir -p logs /opt/cache /opt/tmp
