#!/bin/bash
# copy the local code/ folder to the pod (only this workstream's folder)
cd /path/to/Epode-Saga7B/pretrain_next/layer_redundancy && COPYFILE_DISABLE=1 tar --no-xattrs -czf - code | ../tools/p_epode.sh 'tar xzf - -C /opt/pretrain_next/layer_redundancy && echo synced'
