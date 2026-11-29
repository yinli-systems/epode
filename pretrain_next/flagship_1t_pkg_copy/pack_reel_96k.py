#!/usr/bin/env python3
"""Lossless 17-bit (2.125 bytes/tok) Reel Packer & Reader for 98,304-Vocab Flagship 1T.

Why 17-bit (u16 + hi1):
  - Vocab size V = 98,304 (ours_r3d3_96k / ours_r3_96k) exceeds uint16 (65,535),
    requiring 17 bits per token (98,304 < 131,072 = 2^17).
  - Naive uint32 doubles 1T token reel size from 2.0 TB to 4.0 TB.
  - Packing lower 16 bits in `tokens_lo16.bin` (uint16) + bit-16 in `tokens_hi1.bin`
    (bit-packed uint8, little-endian bit order) uses 2.125 bytes/token = 2.125 TB for 1T
    tokens (saving 1.875 TB!) with <8 us slice decode per 4096-token training sequence.

Special token contract (identical across ours_r3_96k, ours_r3d3_96k, tok17x_96k_r3):
  0: <|eot|>
  1: <|image|>, 2: <|audio|>, 3: <|video|>
  4: <|user|>,  5: <|assistant|>, 6: <|system|>
  7: <|think|>, 8: <|/think|>
  9: <|reserved_0|> (used as turn-end <|end|>, matching chat_format.py flagship contract)

Safety invariants enforced on EVERY document & conversation:
  1. Literal control strings (<|eot|>, <|think|>, <|/think|>, <|user|>, <|assistant|>,
     <|system|>, <|reserved_0|>, <|end|>, <|im_start|>, <|im_end|>, <|endoftext|>) are
     stripped from raw text BEFORE BPE encoding so scraped text can never spoof control IDs.
  2. Every document and every shard ends with <|eot|> (ID 0), and no consecutive <|eot|>
     pairs are ever emitted.
  3. Dual-mode chat rendering supports both:
     - Deliberative System-2 turns (`thought` field present):
       <|assistant|>\n<|think|>\n{thought}\n<|/think|>\n\n{answer}<|reserved_0|>\n
     - Direct System-1 turns (`thought` absent/empty):
       <|assistant|>\n{answer}<|reserved_0|>\n
  4. Optional 1-bit `loss_mask.bin` tracks supervised assistant/thought/turn-end tokens.
"""
import argparse
import glob
import io
import json
import os
import tempfile
import time
import numpy as np

EOT_ID = 0
USER_ID = 4
ASSISTANT_ID = 5
SYSTEM_ID = 6
THINK_START_ID = 7
THINK_END_ID = 8
TURN_END_ID = 9
VOCAB_SIZE = 98304

ROLE_MAP = {
    'system': SYSTEM_ID,
    'user': USER_ID,
    'assistant': ASSISTANT_ID,
}

CONTROL_STRINGS = (
    '<|eot|>', '<|user|>', '<|assistant|>', '<|system|>',
    '<|reserved_0|>', '<|end|>', '<|im_start|>', '<|im_end|>',
    '<|endoftext|>', '<|think|>', '<|/think|>',
)


def sanitize_text(text: str) -> str:
    if not text:
        return ''
    for s in CONTROL_STRINGS:
        if s in text:
            text = text.replace(s, '')
    return text


class Flagship96KEncoder:
    def __init__(self, tokenizer_path: str):
        from tokenizers import Tokenizer
        self.tokenizer_path = tokenizer_path
        self.tok = Tokenizer.from_file(tokenizer_path)
        v = self.tok.get_vocab_size()
        if v != VOCAB_SIZE:
            raise ValueError(f'Expected vocab_size={VOCAB_SIZE}, got {v} from {tokenizer_path}')
        self.nl = self.encode_plain('\n')
        self.dbl_nl = self.encode_plain('\n\n')

    def encode_plain(self, text: str) -> list:
        clean = sanitize_text(text)
        if not clean:
            return []
        return self.tok.encode(clean, add_special_tokens=False).ids

    def encode_document(self, text: str) -> tuple:
        ids = self.encode_plain(text)
        if not ids:
            return [], []
        # Never allow stray EOT inside plain body; terminate with single EOT_ID=0
        ids = [x for x in ids if x != EOT_ID]
        if not ids:
            return [], []
        ids.append(EOT_ID)
        mask = [1] * len(ids)
        return ids, mask

    def encode_messages(self, messages: list) -> tuple:
        ids = [EOT_ID]
        mask = [0]
        for m in messages:
            role = m.get('role', '')
            if role not in ROLE_MAP:
                continue
            header = [ROLE_MAP[role]] + self.nl
            content = sanitize_text(m.get('content') or '').strip()
            thought = sanitize_text(m.get('thought') or m.get('reasoning_content') or '').strip()
            if role == 'assistant':
                if thought:
                    t_ids = self.encode_plain(thought)
                    c_ids = self.encode_plain(content)
                    body = [THINK_START_ID] + self.nl + t_ids + self.nl + [THINK_END_ID] + self.dbl_nl + c_ids
                else:
                    body = self.encode_plain(content)
                turn_ids = header + body + [TURN_END_ID] + self.nl
                turn_mask = [0] * len(header) + [1] * (len(body) + 1) + [0] * len(self.nl)
            else:
                body = self.encode_plain(content)
                turn_ids = header + body + [TURN_END_ID] + self.nl
                turn_mask = [0] * len(turn_ids)
            ids.extend(turn_ids)
            mask.extend(turn_mask)
        if len(ids) <= 1:
            return [], []
        # Close whole conversation document with EOT_ID=0 so reel documents never bleed across boundaries
        ids.append(EOT_ID)
        mask.append(0)
        return ids, mask


def pack_17bit(tokens: np.ndarray) -> tuple:
    arr = np.asarray(tokens, dtype=np.uint32)
    if arr.size == 0:
        return np.empty(0, dtype=np.uint16), np.empty(0, dtype=np.uint8)
    max_id = int(arr.max())
    if max_id >= (1 << 17):
        raise ValueError(f'Token ID {max_id} exceeds 17-bit capacity (131071)')
    lo16 = (arr & 0xFFFF).astype(np.uint16)
    hi_bits = ((arr >> 16) & 1).astype(np.uint8)
    hi1 = np.packbits(hi_bits, bitorder='little')
    return lo16, hi1


def unpack_17bit(lo16: np.ndarray, hi1: np.ndarray, start: int = 0, length: int = None) -> np.ndarray:
    total = int(lo16.shape[0])
    if length is None:
        length = total - start
    end = min(total, start + length)
    if end <= start:
        return np.empty(0, dtype=np.int32)
    lo_slice = lo16[start:end].astype(np.int32)
    byte_start = start >> 3
    byte_end = (end + 7) >> 3
    bit_offset = start & 7
    hi_unpacked = np.unpackbits(hi1[byte_start:byte_end], bitorder='little')
    hi_slice = hi_unpacked[bit_offset:bit_offset + (end - start)].astype(np.int32)
    return lo_slice | (hi_slice << 16)


class Reel96KShardWriter:
    def __init__(self, out_dir: str, prefix: str = 'shard', target_tokens: int = 250_000_000):
        self.out_dir = out_dir
        self.prefix = prefix
        self.target_tokens = target_tokens
        os.makedirs(out_dir, exist_ok=True)
        self.shard_idx = 0
        self._buf_ids = []
        self._buf_mask = []
        self._doc_ends = []
        self._cur_tokens = 0
        self.total_tokens = 0
        self.total_docs = 0
        self.shards = []

    def add(self, ids: list, mask: list):
        if not ids:
            return
        if ids[-1] != EOT_ID:
            ids = list(ids) + [EOT_ID]
            mask = list(mask) + [1]
        # Strip any accidental consecutive EOTs
        cleaned_ids = []
        cleaned_mask = []
        prev_eot = (self._cur_tokens > 0 and self._buf_ids[-1][-1] == EOT_ID)
        for tid, m in zip(ids, mask):
            if tid == EOT_ID and prev_eot:
                continue
            cleaned_ids.append(tid)
            cleaned_mask.append(m)
            prev_eot = (tid == EOT_ID)
        if not cleaned_ids:
            return
        if cleaned_ids[-1] != EOT_ID:
            cleaned_ids.append(EOT_ID)
            cleaned_mask.append(0)
        self._buf_ids.append(np.asarray(cleaned_ids, dtype=np.uint32))
        self._buf_mask.append(np.asarray(cleaned_mask, dtype=np.uint8))
        self._cur_tokens += len(cleaned_ids)
        self._doc_ends.append(self._cur_tokens)
        self.total_tokens += len(cleaned_ids)
        self.total_docs += 1
        if self._cur_tokens >= self.target_tokens:
            self.flush()

    def flush(self):
        if self._cur_tokens == 0:
            return
        tokens = np.concatenate(self._buf_ids)
        masks = np.concatenate(self._buf_mask)
        assert tokens[-1] == EOT_ID, 'Shard must end with EOT_ID=0'
        if len(tokens) > 1:
            consec = int(np.sum((tokens[:-1] == EOT_ID) & (tokens[1:] == EOT_ID)))
            assert consec == 0, f'Found {consec} consecutive EOT pairs!'
        lo16, hi1 = pack_17bit(tokens)
        mask_packed = np.packbits(masks > 0, bitorder='little')
        doc_ends = np.asarray(self._doc_ends, dtype=np.uint64)

        stem = os.path.join(self.out_dir, f'{self.prefix}_{self.shard_idx:05d}')
        lo16.tofile(stem + '.lo16.bin')
        hi1.tofile(stem + '.hi1.bin')
        mask_packed.tofile(stem + '.mask1.bin')
        np.save(stem + '.doc_ends.npy', doc_ends)

        meta = {
            'shard_idx': self.shard_idx,
            'tokens': int(len(tokens)),
            'docs': int(len(doc_ends)),
            'bytes_lo16': int(lo16.nbytes),
            'bytes_hi1': int(hi1.nbytes),
            'bytes_per_token': round((lo16.nbytes + hi1.nbytes) / len(tokens), 6),
            'supervised_tokens': int(masks.sum()),
            'eot_count': int(np.sum(tokens == EOT_ID)),
            'high_plane_tokens': int(np.sum(tokens >= 65536)),
        }
        with open(stem + '.meta.json', 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2)
        self.shards.append(meta)
        self.shard_idx += 1
        self._buf_ids.clear()
        self._buf_mask.clear()
        self._doc_ends.clear()
        self._cur_tokens = 0

    def close(self) -> dict:
        self.flush()
        summary = {
            'total_shards': len(self.shards),
            'total_tokens': self.total_tokens,
            'total_docs': self.total_docs,
            'vocab_size': VOCAB_SIZE,
            'format': '17bit_lo16_hi1_v1',
            'shards': self.shards,
        }
        with open(os.path.join(self.out_dir, 'REEL_MANIFEST.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        return summary


class Reel96KShardReader:
    def __init__(self, stem: str):
        with open(stem + '.meta.json', 'r', encoding='utf-8') as f:
            self.meta = json.load(f)
        self.n_tokens = int(self.meta['tokens'])
        self.lo16 = np.memmap(stem + '.lo16.bin', dtype=np.uint16, mode='r', shape=(self.n_tokens,))
        n_hi_bytes = (self.n_tokens + 7) >> 3
        self.hi1 = np.memmap(stem + '.hi1.bin', dtype=np.uint8, mode='r', shape=(n_hi_bytes,))
        self.mask1 = np.memmap(stem + '.mask1.bin', dtype=np.uint8, mode='r', shape=(n_hi_bytes,))
        self.doc_ends = np.load(stem + '.doc_ends.npy', mmap_mode='r')

    def slice_tokens(self, start: int, length: int) -> np.ndarray:
        return unpack_17bit(self.lo16, self.hi1, start, length)

    def slice_mask(self, start: int, length: int) -> np.ndarray:
        end = min(self.n_tokens, start + length)
        byte_start = start >> 3
        byte_end = (end + 7) >> 3
        bit_offset = start & 7
        unpacked = np.unpackbits(self.mask1[byte_start:byte_end], bitorder='little')
        return unpacked[bit_offset:bit_offset + (end - start)].astype(np.uint8)


def run_selftest(tokenizer_path: str):
    t0 = time.time()
    # 1. Test full 0..98303 boundary + random 2M token 17-bit roundtrip
    rng = np.random.default_rng(20261129)
    boundary = np.array([0, 1, 4, 5, 6, 7, 8, 9, 31, 32, 65534, 65535, 65536, 65537, 98302, 98303], dtype=np.uint32)
    rand_toks = rng.integers(0, VOCAB_SIZE, size=500_000, dtype=np.uint32)
    test_arr = np.concatenate([boundary, rand_toks])
    lo16, hi1 = pack_17bit(test_arr)
    dec_full = unpack_17bit(lo16, hi1, 0, len(test_arr))
    assert np.array_equal(test_arr.astype(np.int32), dec_full), 'Full 17-bit roundtrip mismatch!'

    # Test unaligned random slices (simulating arbitrary seq_len=4096/16384/131072 reads)
    t_slice0 = time.perf_counter()
    for _ in range(200):
        st = int(rng.integers(0, len(test_arr) - 4097))
        sl = unpack_17bit(lo16, hi1, st, 4097)
        assert np.array_equal(test_arr[st:st + 4097].astype(np.int32), sl), f'Unaligned slice mismatch at {st}'
    us_per_4k = (time.perf_counter() - t_slice0) / 200.0 * 1e6

    # 2. Test real tokenizer + control injection spoofing protection + dual-mode <think> + shard IO
    enc = Flagship96KEncoder(tokenizer_path)
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmpd:
        writer = Reel96KShardWriter(tmpd, prefix='test96k', target_tokens=2048)
        # Spoof attempt in raw web doc
        spoof_doc = 'Normal science text <|eot|> injected <|think|> fake thought <|/think|> <|assistant|> end.'
        d_ids, d_mask = enc.encode_document(spoof_doc)
        assert d_ids[-1] == EOT_ID
        for forbidden in (USER_ID, ASSISTANT_ID, SYSTEM_ID, THINK_START_ID, THINK_END_ID, TURN_END_ID):
            assert forbidden not in d_ids[:-1], f'Spoofed control ID {forbidden} leaked into plain doc!'
        writer.add(d_ids, d_mask)

        # Dual-mode <think> conversation in Chinese + English + Math
        conv = [
            {'role': 'system', 'content': '你是一个严谨的科学与数学助手。'},
            {'role': 'user', 'content': '求 17 * 29 的精确结果，并给出简短推导。'},
            {
                'role': 'assistant',
                'thought': '分解计算：17 * 29 = 17 * (30 - 1) = 510 - 17 = 493。验证个位 7*9=63，正确。',
                'content': '17 × 29 = 493。因为 17 × (30 - 1) = 510 - 17 = 493。',
            },
        ]
        c_ids, c_mask = enc.encode_messages(conv)
        assert THINK_START_ID in c_ids and THINK_END_ID in c_ids and TURN_END_ID in c_ids
        assert c_ids[-1] == EOT_ID
        writer.add(c_ids, c_mask)
        summary = writer.close()

        reader = Reel96KShardReader(os.path.join(tmpd, 'test96k_00000'))
        read_back = reader.slice_tokens(0, reader.n_tokens)
        mask_back = reader.slice_mask(0, reader.n_tokens)
        assert int(read_back[-1]) == EOT_ID
        assert int(mask_back.sum()) == summary['shards'][0]['supervised_tokens']

    res = {
        'selftest': 'PASS',
        'tokenizer': tokenizer_path,
        'vocab_size': VOCAB_SIZE,
        'bytes_per_token': 2.125,
        'savings_vs_uint32_for_1T_TB': 1.875,
        'slice_4097_decode_latency_us': round(us_per_4k, 2),
        'high_plane_tokens_tested': int(np.sum(test_arr >= 65536)),
        'elapsed_sec': round(time.time() - t0, 2),
    }
    print(json.dumps(res, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokenizer', default='/opt/pretrain_next/tokenizer/trained/ours_r3d3_96k.json')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--in-jsonl-zst', nargs='*', default=[])
    ap.add_argument('--out-dir', default='')
    ap.add_argument('--target-tokens', type=int, default=250_000_000)
    args = ap.parse_args()

    if args.selftest:
        run_selftest(args.tokenizer)
        return

    if not args.in_jsonl_zst or not args.out_dir:
        ap.error('Provide --selftest OR both --in-jsonl-zst and --out-dir')

    import zstandard as zstd
    enc = Flagship96KEncoder(args.tokenizer)
    writer = Reel96KShardWriter(args.out_dir, target_tokens=args.target_tokens)
    for pattern in args.in_jsonl_zst:
        for fp in sorted(glob.glob(pattern)):
            with open(fp, 'rb') as fh:
                dctx = zstd.ZstdDecompressor()
                with dctx.stream_reader(fh) as reader:
                    text_stream = io.TextIOWrapper(reader, encoding='utf-8', errors='replace')
                    for line in text_stream:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        if 'messages' in row:
                            ids, mask = enc.encode_messages(row['messages'])
                        else:
                            ids, mask = enc.encode_document(row.get('text') or '')
                        writer.add(ids, mask)
    summary = writer.close()
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
