import glob, json, os, sys
import pyarrow.parquet as pq
R = "/opt/fd1t/synth/_src/hf"
for d in sorted(glob.glob(R + "/*/")):
    fs = [f for f in glob.glob(d + "**/*", recursive=True) if os.path.isfile(f) and "/.cache/" not in f]
    print("==", d.split("/")[-2], [f.replace(d, "") for f in fs])
    for f in fs[:1]:
        if f.endswith(".parquet"):
            t = pq.read_table(f); print("  rows", t.num_rows, t.column_names); r = t.slice(0, 1).to_pylist()[0]
            print("  ", json.dumps(r, ensure_ascii=False, default=str)[:700])
        else:
            s = open(f, encoding="utf-8", errors="replace").read(800); print("  ", s.replace("\n", "\\n")[:700])
for f in ["/opt/saga_math/hf_src/ape210k", "/opt/saga_math/hf_src/math23k", "/opt/saga_math/hf_src/numina15", "/opt/saga_math/hf_src/gsm8k", "/opt/saga_math/hf_src/hendrycks_math/algebra"]:
    fs = [x for x in glob.glob(f + "/**/*", recursive=True) if os.path.isfile(x) and "/.cache/" not in x]
    print("==", f, [x.replace(f, "") for x in fs][:12])
