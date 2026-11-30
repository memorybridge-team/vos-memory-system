#!/usr/bin/env bash
# Run one ordered queue on each GPU. Each finished method is saved atomically.
set -eu
cd /workspace/cutie-p3-20261129
card=$1
external=lvos
split=val
data=/workspace/j700qtcgrg/CMMT/data/LVOSv2/extracted/valid
if [[ $card = 1 ]]; then
  external=m3vos
  split=train
  data=/workspace/j700qtcgrg/CMMT/data/M3VOS-manual/data
fi
bash expanded/code/launch.sh "$card" --dataset "$external" --rgb "$data/JPEGImages" --ann "$data/Annotations" --list "expanded/$external.txt"
bash expanded/code/launch.sh "$card" --dataset "d17-$split" --rgb expanded/local17/JPEGImages/480p --ann expanded/local17/Annotations/480p --list "expanded/local17-$split.txt"
