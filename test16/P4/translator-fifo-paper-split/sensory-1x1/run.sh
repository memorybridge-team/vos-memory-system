#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
exec 7>../job.lock
flock 7
exec 8>"$root/p6-fifo-v1/run.lock"
flock 8
note() {
    printf '\n- %s · %s\n' "$(TZ=Asia/Seoul date '+%m-%d %H:%M KST')" "$1" >>진행기록.md
}
trap 'note "실행이 중단됐다. job.log와 단계별 작업 로그를 확인한다."' ERR
note "두 GPU에서 학습 영상의 Small·Base sensory 쌍 수집을 시작했다."
run_workers collect_sensory
note "학습 영상의 상태 쌍 수집이 끝났다. 영상별 캐시를 검사하고 1×1 가중치를 적합한다."
CUDA_VISIBLE_DEVICES="" python3 -Bu fit_sensory.py
note "학습 전용 데이터로 체크포인트를 고정했다. 두 GPU에서 전체 검증 영상의 실제 전환을 시작했다."
run_workers evaluate_sensory
python3 -Bu report_sensory.py
note "306편의 프레임·객체를 대조하고 검증 결과를 결과.md에 기록했다."
