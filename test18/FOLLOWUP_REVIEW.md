# test18 후속 실험 Cursor 검토와 반영

2026-12-02에 Herdr의 기존 Cursor 세션 `w1:p2`(Grok 4.7 Extra High)로 구현 후 독립 검토를 진행했다. 아래 검토는 초기 구현 다섯 파일과 서버의 실제 SAM·특징 변환 소스를 대조한 결과다. 검토자는 파일을 수정하거나 후속 본평가를 실행하지 않았다.

## 판단과 반영

필수 코드 수정은 없다는 판정을 받아 결과 생성 코드를 유지했다. 선택적 검증 두 가지는 실행 경로를 확인하는 데 도움이 되어 추가했다.

- smoke에서 feature_trunk3·prompt_half·prompt_quarter의 프레임별 J가 각각 TT와 달라 실제 개입이 작동하는지 검사했다. 이 단언은 지정된 smoke 영상에만 적용한다. identity는 TT와 같아야 한다.
- 별도 GPU 0 진단에서 실제 Large top-level 특징을 같은 값으로 고정하고 원래 입력 경로와 영 RGB·영 하위 FPN 템플릿 경로의 공간 메모리를 비교했다. 두 텐서는 정확히 같았다. 이 진단의 native Large 특징은 후속 실험군 생성에 사용하지 않는다.

모든 추가 검사는 통과했다. `./followup.sh check`로 bias 수치 검증·두 케이스 집계·저장된 smoke 검증·특징 encoder 진단을 재현할 수 있다. bf16 mask 양자화는 dtype에 따른 동작으로 판단했다. 케이스 잠금 충돌 시 건너뛰는 동작은 다중 작업 분담에 사용하며, summary는 전체 결과를 요구한다. 작업 실패 후 다시 run하면 남은 케이스를 처리한다.

준비 과정에서는 두 실험의 GPU 0 smoke만 수행했다. 후속 본평가는 준비 완료 상태다. 기존 K/V 본평가는 별도의 프로세스와 출력 경로로 계속 실행한다.

## Cursor 검토 원문

필수 수정은 없습니다. 로컬과 gpu-server:~/vos-memory-system/test18의 다섯 파일 해시도 같고, 확인한 범위에서 후속 본평가 코드는 그대로 써도 됩니다. GPU
0/1에서 기존 test18 본평가가 도는 동안 후속 실행만 시작하지 않으면 됩니다.

A. 프롬프트 feature

초기 trunk 호출은 프롬프트 프레임입니다. rollout의 첫 이미지 사용이 add_new_mask(frame_idx=start)이고, hook은 그 첫 image_encoder.trunk 출력만
저장합니다. 출력 2·3번의 shape (1,384,64,64), (1,768,32,32)는 feat_path_check.small_inputs와 같습니다.

재구성도 같은 함수를 탑니다. stride 32를 nearest로 2배한 뒤 1152채널로 붙이고, apply_map('trunk3')가 앞 384채널은 3×3 unfold, 뒤 768채널은 pointwise로
4224차원에 보냅니다. 가중치 shape (4224, 256) 검사와 맞습니다. 케이스당 한 번만 만들고 모든 switch가 그 초기 프롬프트를 씁니다.

Target RGB는 들어가지 않습니다. cond_memory는 영 RGB와 영 FPN 템플릿을 넣고 top level만 교체하며, NoFrames는 프레임을 읽으면 예외를 냅니다. 캐시가
있으므로 forward_image도 다시 호출되지 않습니다. 메모리 인코더는 top pix_feat와 마스크만 사용합니다. use_mask_input_as_output_without_sam: true라서
마스크 logit과 object score는 GT 마스크에서 나오고, 영 high-res feature로 만드는 object pointer는 replace_prompt가 버린 뒤 TT pointer를 유지합니다.
마스크는 video.labels(start)[0] == obj이고, 기록 (64,64,64)는 conditioning slot에 대상 dtype으로 들어갑니다. identity_feature는 기존 TT conditioning
tensor를 그대로 다시 씁니다.

B. Attention bias

biased_forward는 공식 RoPEAttention.forward와 같습니다. projection, head 분리, RoPE는 pointer를 뺀 k[:, :, :num_k_rope], 그다음 SDPA와 out_proj입니다.
log(factor)는 RoPE 이후 logit에만 더해지고, 앞 4096개 key입니다. 4096 <= num_k_rope라서 pointer는 bias와 RoPE 밖입니다. prompt_bias는 raw value의 앞
4096개가 prompt_tokens와 같은지 모든 층에서 확인하고, 예외가 나도 finally에서 instance forward를 지웁니다. factor 1은 mask가 None이라 native SDPA와
같습니다.

결과, hash, lock

Runner hash는 생산 함수와 arm·factor JSON만 포함합니다. summarize와 report는 빠져 있어서 집계를 바꿔도 기존 케이스 파일은 유효합니다. Feature run은
feat_path_check.py와 feature_maps.pt도 hash합니다. load_case는 hash가 다르면 resume를 멈춥니다. 시간 구간은 전환 후 프레임 번호 기준이고, n은 프레임
수가 아니라 그 구간에 점수가 있는 케이스 수입니다. check_followups.py의 31–100 n==2와 같습니다.

테스트가 안 보는 것

확정 오류는 아닙니다.

• GPU smoke는 identity와 TT의 J/F/trace가 같은지만 보고, feature_trunk3나 prompt_half가 TT와 달라지는지는 보지 않습니다. Bias 수식은 CPU 테스트가
  담당합니다.
• 영 FPN이 mask memory를 바꾸지 않는다는 점은 SAM 소스로 확인했고, 별도 oracle 테스트는 없습니다.
• BlockingIOError이면 그 케이스를 같은 프로세스에서 다시 시도하지 않습니다. 한 프로세스 실행에서는 락을 잡은 쪽이 없으므로 영향이 없습니다.

bf16에서 log(0.5), log(0.25)가 그 dtype으로 양자화되는 것은 SDPA mask dtype을 맞춘 결과이며, 고칠 항목이 아닙니다.
