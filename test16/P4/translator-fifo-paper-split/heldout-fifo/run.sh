#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../sensory-1x1/env.sh
exec 7>../job.lock
flock 7
exec 8>"$root/p6-fifo-v1/run.lock"
flock 8
note() { printf '\n- %s · %s\n' "$(TZ=Asia/Seoul date '+%m-%d %H:%M KST')" "$1" >>진행기록.md; }
trap 'note "작업 중단. 단계별 로그를 확인한다."' ERR
note "목록과 학습 평균 고정 후 두 GPU에서 보류·외부 품질 평가 시작."
for stage in quality timing; do
    arg=()
    if [[ "$stage" == timing ]]; then
        arg=(--timing)
        note "품질 평가 완료. 사전에 선정한 각 8편의 5개 방법 지연·처리량 반복 측정 시작."
    fi
    CUDA_VISIBLE_DEVICES="$gpu0" python3 -Bu evaluate.py --worker 0 "${arg[@]}" >>"$stage-0.log" 2>&1 &
    a=$!
    CUDA_VISIBLE_DEVICES="$gpu1" python3 -Bu evaluate.py --worker 1 "${arg[@]}" >>"$stage-1.log" 2>&1 &
    b=$!
    status=0
    wait "$a" || status=1
    wait "$b" || status=1
    [[ "$status" == 0 ]]
done
python3 -Bu report.py
note "품질·비용 감사와 결과 집계 완료."
