"""The fixed chat templates of Epode Verse 1B and Epode Canto 3.3B (no thinking mode), at token-id level for training
and as Jinja templates for vLLM / transformers.

Verse 1B (bpe49152, specials that pretraining reserved):   <|eot|>  then per message
    <|system|>\\n{content}<|end|>\\n   <|user|>\\n{content}<|end|>\\n   <|assistant|>\\n{content}<|end|>\\n
  ids: <|eot|> 0, <|user|> 4, <|assistant|> 5, <|system|> 6, <|end|> = <|reserved_0|> 9 (end of turn)
Canto 3.3B (cl100k_base + the ids its earlier SFT used):   <|endoftext|>  then per message
    <|im_start|>{role}\\n{content}<|im_end|>\\n
  ids: <|endoftext|> 100257, <|im_start|> 100264, <|im_end|> 100265 (end of turn)
Loss mask: assistant content + its end-of-turn token (the model learns to stop); headers, other roles and the newline
after the end token are context. Control ids are inserted as ids; message text is encoded as plain text, so a control
string typed inside a message can never act as a control token. Generation stops at the end-of-turn id (or EOT).
"""
END_ID = {'verse1b': 9, 'canto3b': 100265, 'saga7b': 9, 'flagship15b6': 9}
EOT_ID = {'verse1b': 0, 'canto3b': 100257, 'saga7b': 0, 'flagship15b6': 0}
# pretrain_next: the 15.6B flagship keeps Saga's tokenizer (tok17/bpe65536_r1) and therefore Saga's ids and template
VERSE_LIKE = ('verse1b', 'saga7b', 'flagship15b6')    # Saga 7B (bpe65536_r1): the same special ids as Verse (eot 0, user 4, assistant 5, system 6, end 9)
ROLE_ID = {'system': 6, 'user': 4, 'assistant': 5}           # verse1b
IM_START = 100264
TRIM_KINDS = ('flagship15b6',)       # message content is stripped in render() and with `| trim` in the Jinja template
CONTROL_STRINGS = ('<|eot|>', '<|user|>', '<|assistant|>', '<|system|>', '<|reserved_0|>', '<|end|>', '<|im_start|>',
                   '<|im_end|>', '<|endoftext|>', '<|think|>', '<|/think|>')
JINJA = {
    'saga7b': ("{{ bos_token }}{% for m in messages %}{{ '<|' + m['role'] + '|>\n' + m['content'] + '<|reserved_0|>\n' }}"
               "{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}"),
    'flagship15b6': ("{{ bos_token }}{% for m in messages %}{{ '<|' + m['role'] + '|>\n' + (m['content'] | trim) + '<|reserved_0|>\n' }}"
                     "{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}"),
    'verse1b': ("{{ bos_token }}{% for m in messages %}{{ '<|' + m['role'] + '|>\n' + m['content'] + '<|reserved_0|>\n' }}"
                "{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}"),
    'canto3b': ("{{ bos_token }}{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}"
                "{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"),
}


def encoder(kind):
    """Plain-text encoder (no special-token parsing) for message content."""
    if kind in VERSE_LIKE:
        from tokenizers import Tokenizer
        import os
        t = Tokenizer.from_file(os.environ.get('EPODE_TOKENIZER') or ('/opt/keyframe-v12-20261106/' + ('tok/bpe49152.json' if kind == 'verse1b' else 'tok17/bpe65536_r1.json')))
        return lambda s: t.encode(s, add_special_tokens=False).ids if s else []
    import tiktoken
    t = tiktoken.get_encoding('cl100k_base')
    return lambda s: t.encode(s, disallowed_special=()) if s else []


def clean(text):
    for s in CONTROL_STRINGS:
        text = text.replace(s, '')
    return text


def _header(kind, role, enc):
    if kind in VERSE_LIKE:
        return [ROLE_ID[role]] + enc('\n')
    return [IM_START] + enc(role + '\n')


def render(kind, messages, enc):
    """(ids, mask) of a whole conversation; mask 1 on assistant content + end-of-turn token."""
    ids, mask = [EOT_ID[kind]], [0]
    nl = enc('\n')
    for m in messages:
        text = clean(m['content'])
        if kind in TRIM_KINDS:          # pretrain_next: '\n' header + content starting with '\n\n' merged into one token in HF
            text = text.strip()         # (ids 230,323 vs 1113); trimming on both sides makes template and ids identical
        h = _header(kind, m['role'], enc); body = enc(text)
        a = 1 if m['role'] == 'assistant' else 0
        ids += h + body + [END_ID[kind]] + nl
        mask += [0] * len(h) + [a] * (len(body) + 1) + [0] * len(nl)
    return ids, mask


def prompt_ids(kind, messages, enc):
    """Inference prompt: the conversation so far plus the assistant header."""
    ids, _ = render(kind, messages, enc)
    return ids + _header(kind, 'assistant', enc)
