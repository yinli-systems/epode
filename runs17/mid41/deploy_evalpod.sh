#!/bin/bash
# Deploy the Saga eval stack on a fresh RunPod eval pod (written 2026-11-21 for an RTX PRO 6000, works on any NVIDIA GPU).
# Run on the Mac with an ssh-agent holding the pod key: M streams everything straight to the pod over its public TCP SSH
# port (agent forwarding), no /workspace (its FUSE reads hung on the B300 eval pod). Paths are the same as on pod M, so
# fulleval7b.py / eval_kf12.py / eval41_score.sh run unchanged. Phases (each prints one PHASE line):
#   gpu     name, compute capability, memory
#   env     venv /opt/ev/venv: torch 2.10.0 cu130 + the pod-M eval pins; FA4 stack installed and tried on this GPU
#   files   code, eval sets, tokenizers, lm-eval task dir, token caches, HF datasets (14 GB), helpers from the Mac
#   attn    parity of FlexAttention and FA4 (if it runs) against per-document SDPA on packed documents, + speed
#   pick    the fastest attention that passed parity -> /opt/ev/ATTN (fa4 | flex | sdpa)
# Positive controls and scoring are separate (deploy_evalpod.sh control / score): Verse step 2000 must give the model-card
# avg8 63.18 / MMLU 43.05 / HellaSwag 55.42 (v13 harness), and mxs the pod-M lm-eval row 70.00 / 53.18 / 30.98 / 61.87 / 30.49.
# usage: deploy_evalpod.sh <host> <port> [phase ...]     (default: all setup phases)
# FROM_WORKSPACE=1: the big caches (evalcache 0.6 GB, hf17 14 GB) are not streamed from M (only ~10 MB/s to EUR pods);
# the pod extracts them itself from /workspace/ev41_xfer/ev41_{evalcache,hf17}.tar (md5-checked, ~110 MB/s).
H=$1; PT=$2; shift 2; PH=${*:-gpu env files attn pick}
SP=/tmp/scratch
V12="$(cd "$(dirname "$0")/../.." && pwd)"
source $SP/agent.env; export SSH_AUTH_SOCK
P="ssh -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new -p $PT -i $HOME/.ssh/id_ed25519 root@$H"
MA="ssh -A -o BatchMode=yes -o ConnectTimeout=20 -p <PORT> -i $HOME/.ssh/id_ed25519 root@<HOST>"
say() { echo "$(date -u +%T) PHASE $*"; }
for ph in $PH; do case $ph in
gpu) say gpu "$($P 'nvidia-smi --query-gpu=name,compute_cap,memory.total,power.limit --format=csv,noheader; df -h /opt | tail -1 | awk "{print \$4\" free\"}"')" ;;
env)
  $P 'set -e; mkdir -p /opt/ev; cd /opt/ev; python3 -m venv venv; . venv/bin/activate; pip -q install -U pip
      drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
      cu=cu130; [ "${drv:-0}" -lt 580 ] && cu=cu128          # cu130 wheels need driver >= 580; cu128 also supports sm_120
      echo "driver $drv -> torch 2.10.0+$cu"
      pip -q install torch==2.10.0 --index-url https://download.pytorch.org/whl/$cu
      printf "%s\n" torch==2.10.0 tokenizers==0.22.2 datasets==3.6.0 huggingface_hub==0.36.2 > c.txt
      pip -q install -c c.txt tokenizers==0.22.2 numpy pillow datasets==3.6.0 huggingface_hub==0.36.2 lm_eval==0.4.13 transformers==4.57.1 accelerate==1.15.0 evaluate==0.4.6 sacrebleu==2.6.0 rouge_score==0.1.2 sqlitedict==2.1.0 math-verify==0.9.0 latex2sympy2_extended==1.11.0 sympy==1.14.0 antlr4-python3-runtime==4.13.2 pytablewriter==1.2.1 word2number==1.1 more-itertools==11.2.1 nltk==3.10.4 scikit-learn==1.9.1 sentencepiece==0.2.3 safetensors==0.8.0 dill==0.3.8
      pip -q install --no-deps flash-attn-4==4.0.0b37 quack-kernels==0.6.5 apache-tvm-ffi==0.1.15.post2 torch-c-dlpack-ext==0.1.5 einops==0.8.2 nvidia-cutlass-dsl==4.8.1 || true
      mkdir -p /opt/ev1120; ln -sfn /opt/ev/venv /opt/ev1120/venv
      python -c "import torch, lm_eval, transformers; print(\"versions\", torch.__version__, lm_eval.__version__, transformers.__version__, torch.cuda.get_device_capability(0))"' 2>&1 | tail -2
  say env done ;;
files)
  R=/opt/keyframe-v12-20261106; O=/opt/omni-tide-20261102
  if [ "$FROM_WORKSPACE" = 1 ]; then T18X=''; HFX='true'; else T18X=evalcache; HFX="tar cf - -C /opt hf17 | \$Q 'tar xf - -C /opt'"; fi
  $MA "Q='ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p $PT -c aes128-gcm@openssh.com root@$H'
    \$Q 'mkdir -p $R $O/source $O/data /opt/t18 /opt/t18ev'
    cd $R && tar cf - --exclude=__pycache__ *.py *.json tok/bpe49152.json tok17/bpe65536_r1.json hf17 hf kern ops evals17 runs17/stable3/score_model.sh runs17/mid41/eval41_score.sh runs17/mid41/export41.py | \$Q 'tar xf - -C $R'
    tar cf - -C $O/source --exclude=__pycache__ kfv3 ace | \$Q 'tar xf - -C $O/source'
    tar cf - -C $O/data keyframe_evalset_v4.json keyframe_genevalset_v2.json codeset.json | \$Q 'tar xf - -C $O/data'
    tar cf - -C /opt/t18 mathlibs $T18X | \$Q 'tar xf - -C /opt/t18'
    tar cf - -C /opt/t18ev fulleval7b.py soup2728 | \$Q 'tar xf - -C /opt/t18ev'
    $HFX
    du -sb /opt/hf17 | cut -f1" > /tmp/deploy_hf17_M.txt
  scp -q -P $PT -i $HOME/.ssh/id_ed25519 "$V12/attn_flex41.py" "$V12/attn_sdpa41.py" "$V12/sitecustomize.py" root@$H:$R/
  scp -q -P $PT -i $HOME/.ssh/id_ed25519 $SP/flex_test.py root@$H:/opt/ev/flex_test.py
  $P "ln -sfn $R '/opt/剪辑小模型'; mkdir -p /opt/ev1120/ev1120_bundle; ln -sfn $R /opt/ev1120/ev1120_bundle/repo; ln -sfn $O/source/kfv3 /opt/ev1120/ev1120_bundle/kfv3; ln -sfn $O/source/ace /opt/ev1120/ev1120_bundle/ace; mkdir -p /opt/ev41/ckpt /opt/ev1120/out /opt/ev1120/ckpt"
  say files "hf17 bytes M $(cat /tmp/deploy_hf17_M.txt) pod $($P 'du -sb /opt/hf17 | cut -f1')" ;;
attn) say attn "$($P 'cd /opt/ev && PYTHONPATH=/opt/keyframe-v12-20261106:/opt/omni-tide-20261102/source/kfv3:/opt/omni-tide-20261102/source/ace timeout 1800 /opt/ev/venv/bin/python flex_test.py 2>&1 | grep -E "^(window|  |FA4|REF)" | tr "\n" "|"')" ;;
pick) say pick "$($P 'cat /opt/ev/ATTN 2>/dev/null || echo "none written: read the attn phase"')" ;;
*) echo "unknown phase $ph" ;;
esac; done
