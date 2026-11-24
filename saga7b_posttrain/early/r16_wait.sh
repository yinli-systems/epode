#!/bin/bash
# waits for R13_DONE (name must NOT match "saga_loop/code/ev", otherwise train_eval4 deadlocks), then hands off to ev_r16_stage2.sh (named ev_* so R14/R15 wait)
until grep -q "R13_DONE" /workspace/saga_loop/LOG.md; do sleep 1; done
exec bash /opt/saga_loop/code/ev_r16_stage2.sh
