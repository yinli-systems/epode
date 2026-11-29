#!/bin/bash
# ssh 到 pod M（1×B300）。这条线对 pod M 只读，除非另有说明。
exec ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=30 -p <PORT> root@${POD_IP} "$@"
