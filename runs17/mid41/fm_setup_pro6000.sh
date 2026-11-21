#!/bin/bash
# RTX PRO 6000 eval pod (2026-11-21): rebuild the serving-benchmark setup of the 2026-11-15 review round
# (runs17/v8/fm_chain_review.sh) on a fresh pod. Inputs uploaded to /opt/fmsrc: hf/serve_epode.py, hf/modeling_epode.py,
# tools/fastmoe/*.py, tools/vllm_epode/*.py, runs17/v8/fm_*.sh, runs17/v8/bench_speed.py. CK = checkpoint to serve.
# Positive controls come from the chain itself: vLLM vs HF-port parity gate, served == offline greedy, serve_check.py.
set -e
CK=${CK:?checkpoint}; F=/opt/t18/fm; S=/opt/fmsrc; R=/opt/keyframe-v12-20261106
mkdir -p $F/port11 $F/vplug2/epode_vllm-0.1.dist-info $F/serve $F/rv /opt/t18
mkdir -p /opt/omni-tide-20261102/.venv/bin; ln -sfn /opt/ev/venv/bin/python /opt/omni-tide-20261102/.venv/bin/python
/opt/ev/venv/bin/pip -q install aiohttp
if [ ! -x /opt/vllm-venv/bin/vllm ]; then
  python3 -m venv /opt/vllm-venv; /opt/vllm-venv/bin/pip -q install -U pip
  /opt/vllm-venv/bin/pip -q install vllm==0.20.0; /opt/vllm-venv/bin/pip -q install lm_eval==0.4.13
fi
/opt/vllm-venv/bin/python -c "import vllm, torch; print('VLLM', vllm.__version__, torch.__version__, torch.cuda.get_device_capability(0))"
cp $S/epode_vllm.py $F/vplug2/
printf '[vllm.general_plugins]\nepode = epode_vllm:register\n' > $F/vplug2/epode_vllm-0.1.dist-info/entry_points.txt
printf 'Metadata-Version: 2.1\nName: epode_vllm\nVersion: 0.1\n' > $F/vplug2/epode_vllm-0.1.dist-info/METADATA
cp $S/*.py $S/*.sh $F/port11/
cp $S/lockrun_v3.sh $F/lockrun_v3.sh; cp $S/fm_chain_review.sh $F/ 2>/dev/null || true
if [ ! -s $F/tok_epode/tokenizer.json ]; then
  mkdir -p $F/tok_epode; cp $R/tok17/bpe65536_r1.json $F/tok_epode/tokenizer.json
  printf '{"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "<|eot|>", "eos_token": "<|eot|>", "pad_token": "<|eot|>", "model_max_length": 4096}\n' > $F/tok_epode/tokenizer_config.json
fi
[ -s $F/tok_epode_bos/tokenizer.json ] || /opt/ev/venv/bin/python $S/make_bos_tok.py $F/tok_epode $F/tok_epode_bos
[ -s $F/saga_hf/config.json ] || /opt/ev/venv/bin/python $S/export_hf.py $CK $R/kf7b65_cfg.json $F/tok_epode $F/saga_hf
ls $F/saga_hf | head; echo FM_SETUP_DONE
