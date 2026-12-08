#!/bin/bash
# Raw post-training sources (public, no token) -> /opt/chat17/data/raw/<repo name>. Licences: see reports/chat_small_plan.md.
D=/opt/chat17/data/raw; mkdir -p $D; H=/opt/chat17/vllm/bin/hf
dl() { r=$1; shift; $H download $r --repo-type dataset --local-dir $D/$(basename $r) --max-workers 16 "$@" > /opt/chat17/logs/dl_$(basename $r).log 2>&1 && echo "DL_OK $r" || echo "DL_FAIL $r"; }
dl HuggingFaceTB/smoltalk2 --include "SFT/*no_think*" --exclude "SFT/OpenThoughts3*" --exclude "SFT/LongAlign*" --exclude "SFT/*_think-*"
dl nvidia/Nemotron-Post-Training-Dataset-v1 --include "data/chat-*" --include "data/math-0000[0-3]-*" --include "data/code-0000[0-3]-*" --include "data/stem-0000[0-3]-*"
dl allenai/WildChat-4.8M --include "data/train-0000[0-9]-*"
dl nvidia/OpenMathInstruct-2 --include "data/train-0000[0-3]-*"
dl KodCode/KodCode-V1-SFT-4o --include "data/train-*"
dl m-a-p/COIG-CQIA
dl OpenAssistant/oasst2
dl CAS-SIAT-XinHai/CPsyCoun
dl facebook/empathetic_dialogues
dl thu-coai/esconv
dl Magpie-Align/Magpie-Qwen2-Pro-200K-Chinese
dl allenai/tulu-3-sft-mixture
dl HumanLLMs/Human-Like-DPO-Dataset
dl HuggingFaceH4/mt_bench_prompts
dl tatsu-lab/alpaca_eval --include "alpaca_eval.json"
dl lmarena-ai/arena-hard-auto --include "data/arena-hard-v0.1/question.jsonl" --include "data/arena-hard-v2.0/question.jsonl"
dl google/IFEval
du -sh $D/*; echo DL_DATA_DONE
