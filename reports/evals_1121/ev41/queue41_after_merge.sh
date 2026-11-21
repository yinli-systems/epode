#!/bin/bash
until grep -q MERGE_MC_DONE /opt/ev1120/out/summary.log; do sleep 30; done
exec bash /opt/ev41/queue41.sh
