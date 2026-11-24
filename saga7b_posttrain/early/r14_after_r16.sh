#!/bin/bash
source /opt/saga_loop/code/env.sh
# R14 relaunch: wait for the R16 round to finish, then run the original R14 generation steps
waitmark R16_DONE
exec bash /opt/saga_loop/code/r14_driver.sh
