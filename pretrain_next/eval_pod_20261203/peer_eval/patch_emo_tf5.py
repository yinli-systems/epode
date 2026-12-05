"""patch_emo_tf5.py MODEL_DIR... (peer-eval pod; 2026-12-05 ~21:35 Dubai): make allenai EMO / StdMoE remote code load under
transformers 5.25 (vLLM nightly venv, Transformers backend). Idempotent; keeps modeling_emo.py.orig; atomic replace.
 1. OutputRecorder moved to transformers.utils.output_capturing.
 2. ROPE_INIT_FUNCTIONS has no "default" entry: standard RoPE inverse frequencies computed locally.
 3. transformers 5 _init_weights re-derives RoPE buffers via module.compute_default_rope_parameters: expose the same function.
 4. transformers 5 create_causal_mask(config, inputs_embeds, attention_mask, cache, position_ids): no input_embeds / cache_position
    keywords; branch on a module-level constant (no try/except inside forward, so torch.compile can trace it).
 5. vLLM's Transformers backend swaps the experts ModuleList for its fused-MoE runner, called as experts(hidden, topk_ids, topk_weights):
    after EMO's own routing (unchanged), hand the selected experts and weights to it instead of the per-expert loop."""
import os, shutil, sys
IMP0 = "from transformers.utils.generic import OutputRecorder, check_model_inputs\n"
IMP1 = ("try:  # 12-05 peer eval: OutputRecorder moved to transformers.utils.output_capturing in transformers 5.x\n"
        "    from transformers.utils.generic import OutputRecorder, check_model_inputs\nexcept ImportError:\n"
        "    from transformers.utils.generic import check_model_inputs\n    from transformers.utils.output_capturing import OutputRecorder\n")
ROPE0 = "        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]\n"
ROPE1 = ("        # 12-05 peer eval: transformers 5.x dropped the default entry of ROPE_INIT_FUNCTIONS; standard RoPE inverse frequencies\n"
         "        if self.rope_type in ROPE_INIT_FUNCTIONS:\n            self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]\n"
         "        else:\n            def _default_rope(cfg, dev=None):\n                rp = getattr(cfg, \"rope_parameters\", None) or {}\n"
         "                base = getattr(cfg, \"rope_theta\", None) or rp.get(\"rope_theta\", 10000.0)\n"
         "                hd = getattr(cfg, \"head_dim\", None) or cfg.hidden_size // cfg.num_attention_heads\n"
         "                dim = int(hd * (getattr(cfg, \"partial_rotary_factor\", None) or rp.get(\"partial_rotary_factor\", 1.0)))\n"
         "                inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=dev, dtype=torch.float) / dim))\n"
         "                return inv, 1.0\n            self.rope_init_fn = _default_rope\n")
R3A = "            self.rope_init_fn = _default_rope\n"
R3B = R3A + "            self.compute_default_rope_parameters = _default_rope  # transformers 5 _init_weights looks this up\n"
MASK0 = ("        causal_mask = create_causal_mask(\n            config=self.config,\n            input_embeds=inputs_embeds,\n"
         "            attention_mask=attention_mask,\n            cache_position=cache_position,\n            past_key_values=past_key_values,\n"
         "            position_ids=position_ids,\n        )\n")
MASK1 = ("        if _CCM_TF5:  # 12-05 peer eval: transformers 5.x signature\n"
         "            causal_mask = create_causal_mask(self.config, inputs_embeds, attention_mask, past_key_values, position_ids=position_ids)\n"
         "        else:\n" + "".join("    " + l + "\n" for l in MASK0.rstrip("\n").split("\n")))
CCM0 = "from transformers.masking_utils import create_causal_mask\n"
CCM1 = CCM0 + ("import inspect as _inspect_ccm  # 12-05 peer eval\n"
               "_CCM_TF5 = \"inputs_embeds\" in _inspect_ccm.signature(create_causal_mask).parameters\n")
R5A = "        routing_weights = routing_weights.to(hidden_states.dtype)\n"
R5B = R5A + ("\n        if not isinstance(self.experts, nn.ModuleList):  # 12-05 peer eval: vLLM Transformers backend fused-MoE runner\n"
             "            final_hidden_states = self.experts(hidden_states, selected_experts, routing_weights)\n"
             "            return final_hidden_states.reshape(batch_size, sequence_length, hidden_dim), router_logits\n")
for d in sys.argv[1:]:
    p = os.path.join(d, "modeling_emo.py"); s = open(p).read(); s0 = s
    if not os.path.exists(p + ".orig"): shutil.copy2(p, p + ".orig")
    if IMP1 not in s: assert s.count(IMP0) == 1, (p, "import"); s = s.replace(IMP0, IMP1)
    if "_default_rope" not in s: assert s.count(ROPE0) == 1, (p, "rope"); s = s.replace(ROPE0, ROPE1)
    if "compute_default_rope_parameters = _default_rope" not in s: assert s.count(R3A) == 1, (p, "r3"); s = s.replace(R3A, R3B)
    if "_CCM_TF5 =" not in s:
        assert s.count(CCM0) == 1 and s.count(MASK0) == 1, (p, "mask"); s = s.replace(CCM0, CCM1).replace(MASK0, MASK1)
    if "fused-MoE runner" not in s:
        assert s.count(R5A) == 1, (p, "moe"); s = s.replace(R5A, R5B)
    if s != s0:
        open(p + ".tmp", "w").write(s); os.replace(p + ".tmp", p)
    print("patched" if s != s0 else "unchanged", p)
