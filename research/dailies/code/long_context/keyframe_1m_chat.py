"""Simple, audited long-document QA CLI for the streaming Keyframe model.

No hidden truncation or unsupported claims about 1M reasoning. The current
checkpoint can handle a real 1,048,576-token input; robust multi-hop reasoning
must be evaluated separately. Defaults to exact streaming prefill in 4K chunks.

Example:
  PYTHONPATH=/root/keyframe:/root/keyframe/runs/deploy78 \
    /root/keyframe/.venv/bin/python keyframe_1m_chat.py \
      --ckpt /root/keyframe/lc_1m_r84_20261102_s256_model_only.pt \
      --context_file /path/to/utf8_document.txt \
      --question 'Which date does the report establish?' \
      --max_context 1048576 --max_new 64
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import keyframe_train_take5_v4 as K
import video_model_chat as chat
from lc_1m_r84_20261102_stream_kv_depths import StreamingKeyframe


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True, help="r84-compatible model-only or full checkpoint")
    p.add_argument("--context_file", type=Path, required=True, help="UTF-8 text file")
    p.add_argument("--question", required=True)
    p.add_argument("--system_prompt", default="", help="Optional; omitted by default to match grounded QA examples")
    p.add_argument("--max_context", type=int, choices=(32768, 131072, 262144, 1048576), default=1048576)
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("--max_new", type=int, default=64)
    p.add_argument("--rope_theta_global", type=float, default=1000000.0)
    p.add_argument("--yarn_factor", type=float, default=0.0, help="0=auto for context length")
    p.add_argument("--json", action="store_true", help="Emit single JSON record")
    a = p.parse_args()
    if a.chunk < 128 or a.chunk > 16384 or a.max_new < 1 or a.max_new > 2048:
        p.error("chunk must be 128..16384 and max_new must be 1..2048")
    if not a.context_file.is_file():
        p.error("context_file does not exist")
    if not Path(a.ckpt).is_file():
        p.error("checkpoint does not exist")
    return a


def build_prompt(context, question, system_prompt=""):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages += [
        {"role": "content": context},
        {"role": "content": question},
    ]
    return chat.prompt(messages, think=False)


@torch.inference_mode()
def answer(a):
    document = a.context_file.read_text(encoding="utf-8", errors="strict")
    t0 = time.perf_counter()
    ids = build_prompt(document, a.question, a.system_prompt)
    tokenization_s = time.perf_counter() - t0
    input_tokens = len(ids)
    # Reject instead of silently discarding early evidence. One token is
    # reserved for the first generated answer token.
    if input_tokens + a.max_new > a.max_context:
        raise ValueError(
            f"input is {input_tokens:,} tokens + {a.max_new:,} answer tokens; "
            f"configured context is {a.max_context:,}. Reduce the source or "
            "max_new; automatic truncation is deliberately disabled."
        )
    factor = a.yarn_factor if a.yarn_factor > 0 else max(1.0, a.max_context / 32768)
    orig = 32768 if factor > 1 else 0

    load_t0 = time.perf_counter()
    model = StreamingKeyframe(a.ckpt, a.max_context, a.rope_theta_global, factor, orig)
    load_s = time.perf_counter() - load_t0
    torch.cuda.reset_peak_memory_stats()
    prefill_t0 = time.perf_counter()
    hidden = model.prefill(torch.tensor(ids, dtype=torch.long), a.chunk)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - prefill_t0
    generated = []
    stop_reason = "max_new"
    decode_t0 = time.perf_counter()
    for _ in range(a.max_new):
        nxt = int(F.linear(hidden[:, -1].float(), model.model.head.weight).argmax(-1).item())
        if nxt in (K.EOT, chat.IM_END):
            stop_reason = "end_of_message"
            break
        generated.append(nxt)
        if model.pos >= a.max_context:
            stop_reason = "context_limit"
            break
        hidden = model.feed(torch.tensor([nxt], dtype=torch.long))
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - decode_t0
    text_ids = [t for t in generated if 0 <= t < 100256]
    result = dict(
        answer=chat.enc().decode(text_ids),
        input_tokens=input_tokens,
        output_tokens=len(generated),
        max_context=a.max_context,
        yarn_factor=factor,
        chunk=a.chunk,
        tokenization_s=round(tokenization_s, 2),
        load_s=round(load_s, 2),
        prefill_s=round(prefill_s, 2),
        decode_s=round(decode_s, 2),
        prefill_tok_s=round(input_tokens / max(prefill_s, 1e-9)),
        peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2),
        stop_reason=stop_reason,
    )
    return result


def main():
    a = parse_args()
    result = answer(a)
    if a.json:
        print(json.dumps(result, ensure_ascii=False), flush=True)
    else:
        print(result["answer"], flush=True)
        stats = {k: v for k, v in result.items() if k != "answer"}
        print("\n[Keyframe 1M performance] " + json.dumps(stats, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
