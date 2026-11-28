#!/bin/bash
# Runs the CLI on known historical cases (honest replay: refit without that run) and on new hypothetical mixes.
cd "$(dirname "$0")/.."
P=.venv/bin/python
out=reports/cli_examples_zh.md
echo "# CLI 示例（自动生成）" > $out
run() { echo -e "\n## $1\n\n\`\`\`\n\$ predict.py ${@:2}" >> $out; $P scripts/predict.py "${@:2}" 2>/dev/null >> $out; echo '```' >> $out; }
run "历史重放：coder2（去掉 KodCode 的数学/代码 SFT）" --case sagachat:coder2_x24q
run "历史重放：Verse 裁判挑长 chosen 的偏好轮（qp_verse）" --case epode:qp_verse
run "历史重放：x24q 改 θ_g=4e6 不训练" --case sagak:x24q_tg4e6
run "新配比：Saga x24q 上做 SFT，含 30% KodCode 讲解型代码 + 简洁数学" --family saga7b --stage sft --parent sagachat:x24q --chat-ref sagachat:tf_x24q_F3 \
    --mix dom_math=0.4,math_concise=0.35,dom_code=0.3,code_kod=0.3,dom_if=0.1,replay_share=0.2,tokens=1.2e8 --hp lr=1e-4,emb_lr=1e-4,steps=450
run "新配比：同上，但代码改成只写函数体（completion）" --family saga7b --stage sft --parent sagachat:x24q --chat-ref sagachat:tf_x24q_F3 \
    --mix dom_math=0.4,math_concise=0.35,dom_code=0.3,code_completion=0.3,dom_if=0.1,replay_share=0.2,tokens=1.2e8 --hp lr=1e-4,emb_lr=1e-4,steps=450
run "新 merge：DPO v3m × chat3 各一半" --family saga7b --stage merge --merge sagachat:dpo3m_x24q:0.5,sagachat:chat3_x24q:0.5
run "新偏好轮：Note s4 上做在线 IF 偏好对（已核对、长度中性）" --family note0.5b --stage dpo --parent epode:s4_note_lr2e-5 \
    --mix dom_if=0.9,dom_antirep=0.1,on_policy=1,verified=1,chosen_longer_share=0.5 --hp lr=2e-6,beta=0.1,steps=200
