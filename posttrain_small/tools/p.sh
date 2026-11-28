#!/bin/bash
exec ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=$HOME/.ssh/known_hosts_runpodproxy -o ConnectTimeout=20 -o ServerAliveInterval=30 -p <PORT> -i $HOME/.ssh/id_ed25519 root@<POD_IP> "$@"
