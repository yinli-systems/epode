"""Uniform wrapper around every tokenizer we compare (HF tokenizer.json, tiktoken, SentencePiece .model).
Each Tok has: name, vocab (model rows incl. specials), encode_batch(list[str]) -> list[list[int]], decode(ids) -> str,
token_bytes(id) -> bytes|None (the raw bytes a token stands for; None for specials/unk)."""
import functools, glob, json, os

ROOT = '/opt/pretrain_next/tokenizer'
V12 = '/opt/keyframe-v12-20261106'


def _bytes_decoder():
    bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


BYTE_DEC = _bytes_decoder()


class Tok:
    kind = 'hf'

    def __init__(self, name, path):
        from tokenizers import Tokenizer
        self.name, self.path = name, path
        self.t = Tokenizer.from_file(path)
        self.vocab = self.t.get_vocab_size(with_added_tokens=True)
        j = json.load(open(path))
        dec = json.dumps(j.get('decoder')) + json.dumps(j.get('pre_tokenizer'))
        self.bytelevel = 'ByteLevel' in dec
        self.special = {a['id'] for a in j.get('added_tokens', []) if a.get('special')}
        self.unk = j['model'].get('unk_token') if isinstance(j['model'].get('unk_token'), str) else None
        self.unk_id = self.t.token_to_id(self.unk) if self.unk else (j['model'].get('unk_id') if j['model'].get('type') == 'Unigram' else None)

    def encode_batch(self, xs):
        return [e.ids for e in self.t.encode_batch(xs, add_special_tokens=False)]

    def encode(self, x):
        return self.t.encode(x, add_special_tokens=False).ids

    def decode(self, ids):
        return self.t.decode(ids, skip_special_tokens=False)

    @functools.lru_cache(maxsize=None)
    def token_bytes(self, i):
        if i in self.special or i == self.unk_id: return None
        s = self.t.id_to_token(i)
        if s is None: return None
        if self.bytelevel:
            try: return bytes(BYTE_DEC[c] for c in s)
            except KeyError: return s.encode()
        if len(s) == 6 and s.startswith('<0x') and s.endswith('>'): return bytes([int(s[3:5], 16)])
        return s.replace('▁', ' ').encode()


class TikTok(Tok):
    kind = 'tiktoken'

    def __init__(self, name, enc):
        import tiktoken
        self.name, self.path = name, enc
        self.e = tiktoken.get_encoding(enc); self.vocab = self.e.n_vocab; self.special = set(self.e._special_tokens.values()); self.unk_id = None

    def encode_batch(self, xs):
        return self.e.encode_ordinary_batch(xs, num_threads=64)

    def encode(self, x):
        return self.e.encode_ordinary(x)

    def decode(self, ids):
        return self.e.decode(ids)

    @functools.lru_cache(maxsize=None)
    def token_bytes(self, i):
        if i in self.special: return None
        try: return self.e.decode_single_token_bytes(i)
        except KeyError: return None


class SPTok(Tok):
    kind = 'sentencepiece'

    def __init__(self, name, path):
        import sentencepiece as spm
        self.name, self.path = name, path
        self.sp = spm.SentencePieceProcessor(model_file=path); self.vocab = self.sp.get_piece_size(); self.unk_id = self.sp.unk_id()
        self.special = {i for i in range(self.vocab) if self.sp.is_control(i)}

    def encode_batch(self, xs):
        return self.sp.encode(xs, num_threads=64)

    def encode(self, x):
        return self.sp.encode(x)

    def decode(self, ids):
        return self.sp.decode(ids)

    @functools.lru_cache(maxsize=None)
    def token_bytes(self, i):
        if i in self.special or i == self.unk_id: return None
        if self.sp.is_byte(i): return bytes([int(self.sp.id_to_piece(i)[3:5], 16)])
        return self.sp.id_to_piece(i).replace('▁', ' ').encode()


def public():
    T = f'{ROOT}/toks'
    out = {'tok17_65k': lambda: Tok('tok17_65k', f'{V12}/tok17/bpe65536_r1.json'),
           'bpe49152': lambda: Tok('bpe49152', f'{V12}/tok/bpe49152.json'),
           'cl100k': lambda: TikTok('cl100k', 'cl100k_base'),
           'o200k': lambda: TikTok('o200k', 'o200k_base'),
           'qwen2.5': lambda: Tok('qwen2.5', f'{T}/Qwen__Qwen2.5-7B/tokenizer.json'),
           'qwen3': lambda: Tok('qwen3', f'{T}/Qwen__Qwen3-8B/tokenizer.json'),
           'deepseek_v3': lambda: Tok('deepseek_v3', f'{T}/deepseek-ai__DeepSeek-V3/tokenizer.json'),
           'mistral_tekken': lambda: Tok('mistral_tekken', f'{T}/mistralai__Mistral-Nemo-Base-2407/tokenizer.json'),
           'xlmr_unigram': lambda: Tok('xlmr_unigram', f'{T}/FacebookAI__xlm-roberta-base/tokenizer.json'),
           'bloom': lambda: Tok('bloom', f'{T}/bigscience__bloom-560m/tokenizer.json'),
           'allam_sp': lambda: SPTok('allam_sp', f'{T}/humain-ai__ALLaM-7B-Instruct-preview/tokenizer.model'),
           'falcon_h1': lambda: Tok('falcon_h1', f'{T}/tiiuae__falcon-h1-7b-base/tokenizer.json'),
           # distillation teacher Qwen3.8-Flash-Next (md5 085e1016..., identical to pod M /opt/saga_loop/dl/qwen38_flash_next_fp8/tokenizer.json)
           'qwen3.8_teacher': lambda: Tok('qwen3.8_teacher', f'{T}/Qwen__Qwen3.8-Flash-Next-FP8/tokenizer.json')}
    return out


def ours():
    out = {}
    for f in sorted(glob.glob(f'{ROOT}/trained/*.json')):
        n = os.path.basename(f)[:-5]
        out[n] = (lambda f=f, n=n: Tok(n, f))
    return out


def all_toks():
    d = public(); d.update(ours()); return d
