"""Builds the Hugging Face remote-code package shared by every Epode model (release/epode_hf/):
configuration_epode.py + modeling_epode.py, generated from hf/modeling_epode.py (the 7B port, the one source) with the
patches the smaller models need. Each patch must match exactly once, so an upstream change fails loudly.

  * EpodeConfig moves to configuration_epode.py and gains `emb_scale` (None = sqrt(d): Note, Verse, Saga; 1.0: Canto)
  * the output head is tied only when config.tie_word_embeddings is true (Canto is untied)
  * the Triton fused paths were verified only for power-of-two hidden, expert and shared-expert widths (the 7B): for any
    other shape (Note's experts 192 / shared 768, Verse 1280, Canto 1536) the model uses the plain torch paths
    (parity_release.py: Note with the fused paths differs from the native model, 0.87 relative logit error)
  * norms, router and value-residual lambdas stay fp32 when loaded with torch_dtype=bfloat16 (_keep_in_fp32_modules_strict),
    and the balancing-bias buffers are created fp32
usage: python release/build_pkg.py   (from the repo root)"""
import os, re

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(R, 'hf', 'modeling_epode.py')).read()
OUT = os.path.join(R, 'release', 'epode_hf')
os.makedirs(OUT, exist_ok=True)


def once(s, old, new):
    assert s.count(old) == 1, f'anchor not found exactly once: {old[:70]!r}'
    return s.replace(old, new)


# ---- configuration_epode.py ----
m = re.search(r'\nclass EpodeConfig\(PretrainedConfig\):\n.*?\n\n\n', src, re.S)
assert m, 'EpodeConfig block not found'
cfg = m.group(0).strip('\n')
cfg = once(cfg, 'rope_theta_global=0.0, softcap=30.0, bos_token_id=0,',
           'rope_theta_global=0.0, softcap=30.0, emb_scale=None, bos_token_id=0,')
cfg = once(cfg, 'self.max_position_embeddings = seq\n', 'self.max_position_embeddings = seq\n        self.emb_scale = emb_scale\n')
conf_py = ('"""Configuration of the Epode mixture-of-experts language models (Note 0.5B, Verse 1B, Canto 3.3B, Saga 7B).\n\n'
           'Field names follow the training code: d = hidden size, n_head / n_kv = query / key-value heads, n_dense = leading\n'
           'dense layers (FFN dense_ff), n_exp routed experts (FFN exp_ff) with moe_top_k active plus one shared expert\n'
           '(FFN shared_ff), window = sliding-window size, global_every = a global-attention layer every n-th layer (and the\n'
           'last), softcap = logit soft-cap, emb_scale = input embedding scale (None = sqrt(d)), rope_theta_global = RoPE base\n'
           'of the global layers (0 = same as rope_theta)."""\n'
           'from transformers import PretrainedConfig\n\n\n' + cfg + '\n')
open(os.path.join(OUT, 'configuration_epode.py'), 'w').write(conf_py)

# ---- modeling_epode.py ----
mod = src.replace(m.group(0), '\n\n')
mod = once(mod, 'from transformers import PretrainedConfig, PreTrainedModel, GenerationMixin\n',
           'from transformers import PreTrainedModel, GenerationMixin\n')
mod = once(mod, 'from transformers.modeling_outputs import CausalLMOutputWithPast\n',
           'from transformers.modeling_outputs import CausalLMOutputWithPast\n'
           'try:\n    from .configuration_epode import EpodeConfig\nexcept ImportError:                                 # imported as a plain module\n'
           '    from configuration_epode import EpodeConfig\n')
n = mod.count('c.d ** .5')
assert n == 3, f'expected 3 embedding-scale sites, found {n}'
mod = mod.replace('c.d ** .5', '(c.emb_scale or c.d ** .5)')
mod = once(mod, "    _tied_weights_keys = ['head.weight']\n",
           "    _tied_weights_keys = ['head.weight']\n"
           "    _keep_in_fp32_modules_strict = ['norm', 'n1', 'n2', 'qn', 'kn', 'router', 'lam']   # parameter-name components\n")
mod = once(mod, "s.register_buffer('bias', torch.zeros(c.n_exp), persistent=True)",
           "s.register_buffer('bias', torch.zeros(c.n_exp, dtype=torch.float32), persistent=True)   # fp32 even under a bf16 default")
mod = once(mod, '        s.head.weight = s.emb.weight\n        s.post_init()',
           '        if c.tie_word_embeddings:\n            s.head.weight = s.emb.weight\n'
           '        if any(n & (n - 1) for n in (c.d, c.exp_ff, c.shared_ff)):   # Triton kernels: verified for power-of-two\n'
           '            # d / expert / shared widths only (the 7B); Note (192 / 768), Verse, Canto use the torch paths\n'
           '            _torch_paths_only()\n        s.post_init()')
mod = once(mod, '\nclass EpodeForCausalLM(PreTrainedModel, GenerationMixin):\n',
           '\ndef _torch_paths_only():\n'
           '    """Plain torch prefill / decode / experts (same math and dtypes), for hidden sizes the Triton kernels do not tile."""\n'
           '    global MOE_FUSED, FUSED_STEP, FUSED_PREFILL, FAST_GEN\n'
           '    MOE_FUSED = FUSED_STEP = FUSED_PREFILL = FAST_GEN = False\n\n\n'
           'class EpodeForCausalLM(PreTrainedModel, GenerationMixin):\n')
mod = once(mod, '"""Epode MoE language model for Hugging Face transformers (AutoModelForCausalLM with trust_remote_code).\n',
           '"""Epode MoE language model for Hugging Face transformers (AutoModelForCausalLM with trust_remote_code).\n'
           'One file for the whole family (Note 0.5B, Verse 1B, Canto 3.3B, Saga 7B); the config selects the size.\n'
           'Attention is PyTorch SDPA (no FlashAttention needed); the optional Triton kernels are used on CUDA when Triton is\n'
           'installed and the hidden size is a power of two, otherwise the plain torch paths (same math and dtypes).\n'
           'Tested with PyTorch 2.10 and transformers 4.57.\n')
open(os.path.join(OUT, 'modeling_epode.py'), 'w').write(mod)
print('PKG_OK', OUT, len(conf_py), len(mod))
