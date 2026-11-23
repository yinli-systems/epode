"""Build pinned HumanEval164 + MBPP500 evaluation data from official HF Parquet snapshots.

Datasets:
  openai/openai_humaneval (openai_humaneval/test-00000-of-00001.parquet)
  google-research-datasets/mbpp (full/test-00000-of-00001.parquet,
                                 full/prompt-00000-of-00001.parquet)
MBPP few-shot exemplars are task IDs 2, 3, 4, specified by Google Research.
This file does not generate model outputs or perform code execution.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


def load(path):
    return pq.read_table(path).to_pylist()


def prepare(humaneval_parquet, mbpp_test_parquet, mbpp_prompt_parquet, output):
    he = load(humaneval_parquet)
    mb = load(mbpp_test_parquet)
    prompt = load(mbpp_prompt_parquet)
    shots = [row for row in prompt if row["task_id"] in (2, 3, 4)]
    assert len(he) == 164, len(he)
    assert len(mb) == 500, len(mb)
    assert [int(row["task_id"]) for row in shots] == [2, 3, 4]
    assert len({row["task_id"] for row in he}) == len(he)
    assert len({int(row["task_id"]) for row in mb}) == len(mb)
    assert not set(int(row["task_id"]) for row in mb).intersection({2, 3, 4})
    data = {"humaneval": he, "mbpp": mb, "mbpp_shots": shots}
    payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    print(json.dumps({"output": str(path), "humaneval_n": len(he),
                      "mbpp_n": len(mb), "mbpp_shots": [2, 3, 4],
                      "size_bytes": len(payload),
                      "sha256": hashlib.sha256(payload).hexdigest()}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--humaneval-parquet", required=True)
    p.add_argument("--mbpp-test-parquet", required=True)
    p.add_argument("--mbpp-prompt-parquet", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    prepare(a.humaneval_parquet, a.mbpp_test_parquet, a.mbpp_prompt_parquet, a.out)
