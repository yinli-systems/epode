#!/bin/bash
# end-to-end test: items -> 1 worker (1/200 of HF + small gen) -> master13 decon -> finalize
set -e
cd /opt/fd1t/code/fmt_slices; L=/opt/fd1t/synth/_logs; T=/opt/fd1t/synth/_work/test2
nice -n 19 /opt/fd1t/venv/bin/python src_items.py all > $L/src_items2.log 2>&1
rm -rf $T; nice -n 19 /opt/fd1t/venv/bin/python build_fmt_slices.py --worker 3 --nworkers 200 --fmt-gen-tokens 1e6 --cr-gen-tokens 7e5 --out $T/raw > $L/test2_build.log 2>&1
bash run_decon_master.sh $T/raw $T/decon > $L/test2_decon.log 2>&1
nice -n 19 /opt/fd1t/venv/bin/python finalize_fmt.py --raw $T/raw --decon $T/decon --out $T/final --val 100 > $L/test2_final.log 2>&1
echo CHAIN_DONE >> $L/test2_final.log
