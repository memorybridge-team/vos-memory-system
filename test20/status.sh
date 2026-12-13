cd ~/vos-memory-system/test20
for d in jf/runs/unseen/*/*/; do printf "%s %s\n" "${d#jf/runs/unseen/}" "$(ls $d/cases 2>/dev/null | wc -l)"; done | column -t
echo "failed: $(grep -h "CASE FAILED\|Traceback" jf/logs/*.log 2>/dev/null | wc -l)"; tail -n3 jf/logs/done.log 2>/dev/null
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; date
