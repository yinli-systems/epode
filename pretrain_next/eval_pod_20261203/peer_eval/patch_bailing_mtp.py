"""Skip the multi-token-prediction layers (model.layers.<i> with i >= num_hidden_layers) when vLLM loads a Bailing MoE V2 checkpoint
for plain next-token scoring (Ling-mini-base-2.0 ships 1 MTP layer that BailingMoeModel has no module for). peer-eval pod, 2026-12-05.
usage: python3 patch_bailing_mtp.py /opt/peer_eval/venv/lib/python3.12/site-packages/vllm/model_executor/models/bailing_moe.py"""
import os, sys
p = sys.argv[1]; s = open(p).read()
assert "_skip_mtp" not in s, "already patched"
old = '''        loader = AutoWeightsLoader(self)
        return loader.load_weights(self._normalize_lm_head(weights))'''
new = '''        loader = AutoWeightsLoader(self)
        return loader.load_weights(self._normalize_lm_head(self._skip_mtp(weights)))

    def _skip_mtp(self, weights):
        import re as _re
        n = self.config.num_hidden_layers
        for name, w in weights:
            m = _re.match(r"model\\.layers\\.(\\d+)\\.", name)
            if m and int(m.group(1)) >= n:
                continue
            yield name, w'''
assert s.count(old) == 1
s = s.replace(old, new)
open(p + ".tmp", "w").write(s); os.replace(p + ".tmp", p); print("patched", p)
