#!/bin/bash
# resumable (adapter skips tags with .done). <=10 parallel downloads+normalisers. raw files deleted by the adapter after each shard.
cd /opt/pretrain_next/data500b
export HF_HOME=/opt/hf_home HF_HUB_DOWNLOAD_TIMEOUT=60 SC_REV=9fc30b578cedaec69e47302df72cf00feed7c8c4 STARS_MIN=20 STARS_MIN_RARE=5
export RARE=kotlin,scala,lua,r,julia,haskell,dart,perl,elixir,erlang,clojure,ocaml,f-sharp,scheme,racket,common-lisp,emacs-lisp,cuda,fortran,zig,groovy,coffeescript,powershell,assembly,verilog,vhdl,systemverilog,prolog,tcl,lean,isabelle,agda,idris,matlab,cmake,dockerfile,makefile,glsl,solidity,ada,pascal,visual-basic,smalltalk,awk,mathematica,stan,sas,stata,standard-ml,literate-haskell,batchfile
mkdir -p raw/code/starcoderdata
cat work/code/starcoder_files.txt | taskset -c 64-127,192-255 xargs -P 10 -n 1 sh -c 'for i in 1 2 3; do venv/bin/python sources/code/adapt_starcoderdata.py "$0" && break; sleep 20; done'
