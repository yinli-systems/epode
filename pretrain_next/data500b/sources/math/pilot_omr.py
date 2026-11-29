import pyarrow.parquet as pq, statistics
from huggingface_hub import HfFileSystem
fs = HfFileSystem()
for f in ("data/cot-00000-of-00144.parquet", "data/tir-00000-of-00005.parquet", "data/genselect-00000-of-00003.parquet"):
    try:
        with fs.open(f"datasets/nvidia/OpenMathReasoning/{f}", "rb") as fh:
            pf = pq.ParquetFile(fh); t = pf.read_row_group(0, columns=["generated_solution", "problem_type", "pass_rate_72b_tir"] if "cot" in f else None)
            print(f, pf.metadata.num_rows, t.column_names)
            c = "generated_solution" if "generated_solution" in t.column_names else t.column_names[0]
            L = sorted(len(x) for x in t.column(c).to_pylist()); print("  chars p10/50/90", L[len(L)//10], L[len(L)//2], L[9*len(L)//10])
    except Exception as e: print(f, "ERR", str(e)[:120])
