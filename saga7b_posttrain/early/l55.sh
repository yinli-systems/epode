source /opt/saga_loop/code/env.sh; mkdir -p $L/dl; cd $L
df -h /opt | tail -1
nohup setsid env HF_HOME=/opt/hf17 $PY_VLLM $L/code/dl.py > $L/logs/dl.log 2>&1 < /dev/null &
echo "## 13:15 USER APPROVED ALL DOWNLOADS (~100 GB to /opt/saga_loop/dl): bge-m3, aya_dataset, wikipedia 20231101 zh+en, opencsg/chinese-fineweb-edu-v2 (~10GB), fineweb-2 x14 languages (~1.5GB each), pg19, Qwen3-30B-A3B-Thinking-2507-FP8. Sequential, budget-limited." >> /workspace/saga_loop/LOG.md
sleep 45; cat $L/logs/dl.log | tail -5
