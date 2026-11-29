#!/bin/bash
# ssh 到 Epode pod（= pod K，同一台机器，1×B300）。
exec ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=$HOME/.ssh/known_hosts_runpodproxy -o ConnectTimeout=20 -o ServerAliveInterval=30 -p ${POD_PORT} -i $HOME/.ssh/id_ed25519 root@${POD_IP} "$@"
