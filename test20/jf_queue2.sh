#!/usr/bin/env bash
# usage: bash jf_queue2.sh <gpu> <shard> <shards> : all six directions for one shard
set -uo pipefail
T=$(cd "$(dirname "$0")" && pwd); g=$1; s=$2; n=$3
for d in tiny-to-small tiny-to-base_plus tiny-to-large small-to-base_plus small-to-large base_plus-to-large; do
  bash "$T/jf/run_shard.sh" "$g" "$s" "$n" "$d"
done
date -Is > "$T/jf/QUEUE2_DONE.s$s"
