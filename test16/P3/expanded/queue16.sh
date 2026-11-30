#!/usr/bin/env bash
set -eu
cd /workspace/cutie-p3-20261129
card=$1
prior=$2
# The external and 2017 local queues own their GPUs first.
while test -d "/proc/$prior"; do sleep 10; done
split=val
if [[ $card = 1 ]]; then split=train; fi
bash expanded/code/launch.sh "$card" --dataset "d16-$split" --rgb expanded/local17/JPEGImages/480p --ann expanded/labels16/Annotations/480p --list "expanded/local16-$split.txt"
