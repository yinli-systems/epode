"""peek_parquet_schema.py REPO PATH : schema + first-row-group stats of one remote parquet (reads the footer and one row group only)."""
import sys, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
fs = HfFileSystem(); f = pq.ParquetFile(fs.open(f"datasets/{sys.argv[1]}/{sys.argv[2]}", "rb"))
print(f.schema_arrow); print("rows", f.metadata.num_rows, "row_groups", f.metadata.num_row_groups)
t = f.read_row_group(0).to_pandas()
for c in t.columns:
    if c != "content": print(c, t[c].head(3).tolist())
if "content" in t: print("len p50", t["content"].str.len().median(), "stars>=1", (t.get("max_stars_count", 0).fillna(0) >= 1).mean()); print(t["content"].iloc[0][:400])
