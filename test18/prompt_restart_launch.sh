#!/usr/bin/env bash
# Start the RESTART run at 03:00 KST once prompt-compare has finished, one worker per GPU, then summarize.
cd "$(dirname "$0")" || exit 1
out=runs/prompt-restart-20261204
cmp=runs/prompt-compare
exec 9>"$out/.launch.lock"
flock -n 9 || { echo 'launcher already running' >&2; exit 1; }
if [ -e "$out/gpu0.exit" ] || [ -e "$out/gpu1.exit" ]; then echo 'exit records exist; inspect first' >&2; exit 1; fi
echo "launcher armed $(date -Is)"
target=$(date -d '03:00' +%s)
while [ "$(date +%s)" -lt "$target" ]; do sleep 30; done
echo "03:00 reached $(date -Is)"
while [ ! -e "$cmp/summary.exit" ]; do
  if [ -e "$cmp/gpu0.exit" ] && [ -e "$cmp/gpu1.exit" ] && { [ "$(cat $cmp/gpu0.exit)" != 0 ] || [ "$(cat $cmp/gpu1.exit)" != 0 ]; }; then
    echo "prompt-compare failed; not starting $(date -Is)"; exit 1
  fi
  sleep 60
done
echo "prompt-compare done (summary.exit=$(cat $cmp/summary.exit)) $(date -Is)"
date -Is > "$out/start"
TEST18_GPU=GPU-0c560aa0-beab-2263-ebfa-6afec4e80208 ./prompt_restart.sh run > "$out/gpu0.log" 2>&1 &
a=$!
TEST18_GPU=GPU-8c8eeb2a-6154-347a-e856-2837a62e6ad9 ./prompt_restart.sh run > "$out/gpu1.log" 2>&1 &
b=$!
echo "$a $b" > "$out/workers.pid"
ar=0; br=0
wait "$a" || ar=$?
wait "$b" || br=$?
echo "$ar" > "$out/gpu0.exit"; echo "$br" > "$out/gpu1.exit"
if ((ar || br)); then echo "worker failure gpu0=$ar gpu1=$br $(date -Is)"; exit 1; fi
rc=0
CUDA_VISIBLE_DEVICES="" ./prompt_restart.sh summary > "$out/summary.log" 2>&1 || rc=$?
echo "$rc" > "$out/summary.exit"
date -Is > "$out/end"
echo "finished rc=$rc $(date -Is)"
exit "$rc"
