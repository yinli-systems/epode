"""print the starcoderdata parquet paths to ingest (one per line) in priority order + the repo revision on stderr"""
import sys
from huggingface_hub import HfApi
api = HfApi(); info = api.dataset_info("bigcode/starcoderdata"); print("revision", info.sha, file=sys.stderr)
MAIN = "python javascript typescript java c cpp c-sharp go rust ruby php shell sql".split()
RARE = ("kotlin scala lua r julia haskell dart perl elixir erlang clojure ocaml f-sharp scheme racket common-lisp emacs-lisp cuda fortran zig groovy coffeescript powershell "
        "assembly verilog vhdl systemverilog prolog tcl lean isabelle agda idris matlab cmake dockerfile makefile glsl solidity ada pascal visual-basic smalltalk awk "
        "mathematica stan sas stata standard-ml literate-haskell batchfile").split()
fs = [f for f in api.list_repo_files("bigcode/starcoderdata", repo_type="dataset") if f.endswith(".parquet")]
for lang in MAIN + RARE:
    for f in sorted(x for x in fs if x.split("/")[0] == lang): print(f)
