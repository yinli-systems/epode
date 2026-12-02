# GPQA-Diamond on Saga 7B base (x24q, HF layout) with eval_frontier18's OWN prompts/shots/shuffle/scoring; only the model loader
# is swapped (native build_direct needs keyframe_train_take5_v4, absent on the new pod). 2026-12-02.
import sys, types, json, random, torch
sys.path.insert(0, "/opt/keyframe-v12-20261106"); sys.path.insert(0, "/opt/keyframe-v12-20261106/hf17")
HF = "/opt/pretrain_next/evalsci/models/saga7b_base"
def build_direct(ckpt, cfg):
    sys.path.insert(0, HF)
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(HF, torch_dtype=torch.bfloat16, trust_remote_code=True).cuda().eval()
sys.modules["lm_eval17"] = types.SimpleNamespace(build_direct=build_direct)
import eval_frontier18 as E
lm = E.LM(None, None, "/opt/keyframe-v12-20261106/tok17/bpe65536_r1.json", 8)
res = E.t_gpqa(lm, E.SIZES["small"], {}, False, random.Random(0))
json.dump(res, open("/opt/pretrain_next/evalsci/models/gpqa_x24q_hf.json", "w"), indent=1, default=str)
print("GPQA_X24Q", json.dumps(res.get("full", res), default=str)[:300])
