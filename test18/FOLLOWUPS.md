# test18 후속 실험 준비

## 공통 질문과 평가

기존 K/V 혼합 실험에서 PUMaVOS의 평균 개선을 얻지 못했다. 후속 실험은 첫 프롬프트 메모리를 만드는 단계와 읽는 비중을 각각 바꿔 실패를 줄일 수 있는지 확인한다. 두 실험은 독립적으로 실행하며 기존 TT를 각 실험 안에서 재현한다.

PUMaVOS 전체 78개 전환의 전환 후 J&F 차이(각 후보−TT)를 주 비교로 사전 지정한다. 영상 단위 paired bootstrap 5,000회, seed 7, 케이스 수로 가중한 합계 비율과 95% 구간을 사용한다. 차이가 양수이고 구간 하한이 0보다 크면 해당 후보의 개선 근거로 판단한다. 후보별 결과를 모두 공개하며 가장 좋은 설정만 선택해 확증 결과로 제시하지 않는다. M3-VOS 530개 전환에서는 방향의 재현과 새 실패를 확인한다. 이미 살펴본 데이터셋의 후속 탐색이며 일반화는 미사용 영상으로 확인해야 한다.

Source-only, Target-only, 전체 메모리 선형 Ridge 참고군도 보고한다. 기존 both_tracked 조건의 보조 집계를 유지한다. 각 후보는 GT 가시 프레임의 첫 30개, 전환 후 실제 프레임 기준 1–30·31–100·101–300·301+의 J&F와 TT 대비 차이·95% 구간을 보고한다. 빈 구간은 n=0과 null이다. 10점 및 20점 Target-only 격차 기준의 실패율·회복·새 실패와 실패율 변화 구간, 케이스별 Δ의 10·50·90백분위·절댓값 10점 초과 건수를 보고한다. 케이스에는 프레임별 J/F trace와 GT 가시성 마스크를 저장한다.

## 실험 A · 특징 전송 뒤 Target에서 마스크 결합

조건은 `TT`, `feature_trunk3`다. `feature_trunk3−TT`가 주 비교다. 첫 프롬프트가 들어오는 실제 Small rollout에서 trunk stride 16·32 특징을 hook으로 한 번 보관한다. 전환 시 기존 trunk3 affine map으로 Large top-level 특징을 예측하고, Large 자신의 memory encoder에서 원래 초기 프롬프트 마스크와 결합한다. 첫 프롬프트 공간 메모리를 이 결과로 교체하며 최근 공간 메모리와 모든 객체 포인터는 TT의 값을 사용한다.

기존 `feat_path_check.py`의 `apply_map`, `cond_memory`를 재사용한다. Large의 템플릿은 영(0) 영상으로 한 번 만들며, 프롬프트 재구성의 프레임 저장소는 RGB 접근 시 예외를 낸다. 미래 GT는 점수 계산과 보조 집단 정의에만 쓰고 재구성에는 초기 프롬프트 마스크만 쓴다. 추가 캐시는 두 trunk 특징의 원래 bf16 해상도를 보관하며 약 4.5 MiB다. 현재 저장 dtype에 따라 크기가 달라질 수 있다. 전환 추가 연산은 affine 변환과 Target 프롬프트 처리 경로다. 이 경로는 `add_new_mask`와 `propagate_in_video_preflight`를 사용하므로 실제 비용에는 관련 prompt 처리 연산도 포함된다.

기존 가중치 `/workspace/linear-transfer-large-20261108/runs/feat-path-20261109/feature_maps.pt`와 해당 실험의 `experiments_v4/feat_path_check.py`를 읽는다. 파일 해시는 사전 점검과 결과에 기록한다. 이 비교는 첫 프롬프트의 표현 경로를 바꾼 효과를 측정하며 경계 개선 자체는 추가 마스크 분석으로 확인해야 한다.

## 실험 B · 첫 프롬프트 attention 비중 조절

조건은 `TT`, `prompt_half`, `prompt_quarter`다. softmax 직전 첫 프롬프트의 4,096개 토큰에만 각각 log(0.5), log(0.25)를 더한다. 나머지 토큰의 logit에는 0을 더한다. 이는 정규화 이전 가중치를 절반·4분의 1로 만드는 연산이며 정규화 이후 attention 확률의 변화량은 토큰 간 상대값에 따라 달라진다. 모든 memory cross-attention 층과 전환 후 모든 프레임에 동일하게 적용한다.

두 설정의 전체 기간 TT 대비 차이를 함께 보고한다. 초기와 후기 구간의 변화, 회복과 새 실패를 확인한다. 실험 중 결과를 보고 계수를 선택하거나 바꾸지 않는다. 첫 프롬프트가 실제 토큰 접두인지와 층별 호출 수를 단언하며, Target의 Q/K/V 투영, RoPE, 포인터의 RoPE 제외 규칙은 원래 연산 순서를 따른다. 문맥 종료 시 원래 attention forward를 복원한다.

## 실행 및 재시작

서버의 작업 위치는 `~/vos-memory-system/test18`이다. `followup.sh`는 기존 검증 환경과 GPU UUID 선택 방식을 사용한다.

```bash
cd ~/vos-memory-system/test18
./followup.sh feature preflight
./followup.sh feature smoke
./followup.sh bias preflight
./followup.sh bias smoke
./followup.sh check

# 본평가를 실행할 때 사용하는 명령
./followup.sh feature run
./followup.sh feature summary
./followup.sh bias run
./followup.sh bias summary
```

기본 GPU는 물리 GPU 0이다. `TEST18_GPU`로 다른 UUID를 지정할 수 있다. 출력은 각각 `runs/followup-feature`, `runs/followup-bias`이며 케이스별 원자적 저장과 잠금으로 재시작·다중 작업을 지원한다. 동일 코드·가중치 해시의 완료 케이스는 건너뛰며 불일치하면 파일과 키를 명시하고 중단한다. 결과 생성 함수와 조건 정의를 runner 해시에 넣고 보고 함수는 제외한다. 기반 평가기와 특징 변환 코드·가중치, 실제 SAM attention 코드의 해시도 기록한다. summary는 전체 케이스 파일을 요구한다.

## 준비 검증

preflight는 기존 입력의 해시와 556개 영상–객체의 608개 전환을 확인한다. 각 smoke는 M3-VOS `0005_open_cup_7` 객체 1의 50% 전환 후 3프레임에서 TT가 원래 평가의 프레임별 J를 재현하는지 확인한다. A는 같은 프롬프트 텐서를 다시 넣는 identity_feature를 TT와 비교한다. B는 factor=1의 identity_bias를 원래 TT 경로와 비교한다. 두 identity의 J·F·J&F 및 프레임별 J/F가 정확히 같아야 통과한다. smoke 점수는 효능 평가에 사용하지 않는다.

현재 요청의 산출물은 구현·준비 검증·Cursor 검토와 수정 기록이다. 후속 본평가 시작 여부는 별도로 기록한다.

2026-12-02 준비 검증에서 두 preflight와 GPU 0 smoke가 통과했다. TT의 3프레임 J&F는 두 실행 모두 99.23117747이고 identity_feature·identity_bias도 같은 값이다. 특징 재구성과 두 bias 후보가 실제 실행됐다. `check_followups.py`는 factor=1 원래 attention 일치, 0.5·0.25 logit 비율과 명시적 softmax 결과 일치, 포인터 RoPE 제외 및 예외 발생 시 원상 복구를 검사한다. 두 케이스 합성 데이터에서 전체·both_tracked 보고 경로, 초기 30개 채점 프레임과 시간 구간, 두 실패 기준 및 빈 집합 처리도 통과했다.

## Cursor 검토와 추가 검증

Herdr Cursor 검토에서 필수 수정 오류가 없다는 판정을 받았다. 선택적으로 제안된 후보 개입 확인과 특징 encoder 경로의 수치 검증을 추가했고 모두 통과했다. `./followup.sh check`는 저장된 smoke의 입력·코드 해시, identity 일치와 후보 trace 변화, 두 합성 케이스의 집계와 bias 수치 검증, native top-level 특징을 이용한 별도 encoder 동등성 진단을 실행한다. GPU 진단은 기본 물리 GPU 0을 사용한다. 실제 후보의 성능 효과는 후속 본평가에서 측정한다. [검토 및 반영 기록](FOLLOWUP_REVIEW.md)에 판단 근거를 저장했다.
