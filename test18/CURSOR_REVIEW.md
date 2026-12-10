# test18 Cursor 독립 검토

검토일은 2026-12-02다. Herdr의 기존 Cursor 세션 `w1:p2`에서 Grok 4.7 Extra High로 검토했다. 아래는 해당 세션의 최종 답변을 저장한 내용이다. 로컬·서버 소스 검토와 서버 preflight 실행을 포함한다. GPU smoke는 기존 결과 파일을 확인했다.

본평가를 돌려도 됩니다. 로컬 experiment.py와 서버 사본의 SHA-256이 같고, 서버에서 ./test18.sh preflight는 통과했습니다. GPU smoke는 다시 실행하지
않았고, 저장된 runs/smoke.json만 읽었습니다. 반드시 고쳐야 할 오류는 찾지 못했습니다.

1. Value 경로

value_route는 각 memory cross-attention의 v_proj 입력에서 앞쪽 토큰만 바꿉니다. 길이는 조건 프레임 하나(is_conditioning이 하나라는 단언)의 공간 토큰
수입니다.

 vos-memory-system/test18/experiment.py lines 81-86

def value_route(model, key_state, value_state, steps):
    expected = prompt_tokens(key_state).to(model.device)
    replacement = prompt_tokens(value_state).to(model.device)
    ...
        assert torch.equal(values[:, :length], expected), "unexpected prompt token order"
        return (torch.cat((replacement.to(values.dtype), values[:, length:]), dim=1),)

서버 SAM 2.1 Large 설정은 조건 프레임을 메모리 열의 맨 앞에 두고, 그 뒤에 최근 공간 메모리, 마지막에 객체 포인터를 붙입니다(sam2_base.py 525–576,
646–648행). 따라서 앞쪽 H×W개만 첫 프롬프트 공간 토큰입니다. 포인터는 이 구간에 들어가지 않습니다.

K에는 공간 위치와 시간 위치가 더해지고(memory_attention.py 76행, sam2.1_hiera_l.yaml 49행 pos_enc_at_cross_attn_keys: true), RoPE는 끝의 포인터 토큰을
제외한 K에만 적용됩니다(transformer.py 279–302행). V는 위치 인코딩 없는 memory입니다. V만 바꿔도 K의 위치와 RoPE 인덱스는 그대로입니다. K 선택은
continuations(..., mappings[k])이고 hook은 v_proj에만 있습니다.

이 단언은 접두 토큰이 방금 주입한 K쪽 프롬프트와 값이 같은지, 그리고 4개 층이 프레임 수만큼 호출됐는지를 잡습니다. 접두가 다른 프레임이거나 순서가
바뀌면 torch.equal이 실패합니다. TT와 RR은 hook을 걸지 않으므로 이 검사는 RT, TR, identity smoke에만 있습니다.

2. 네 조건의 상태

assemble 명세는 (첫 공간, 나머지 공간, 조건 포인터, 나머지 포인터)입니다. 네 팔 모두 나머지 공간과 포인터는 "tf"입니다(experiment.py 124–125행,
jf_eval.py 229–242행). 그래서 최근 공간 메모리와 객체 포인터는 같은 Transformer 출력입니다. RT는 Ridge 상태를 주입한 뒤 V 접두만 Transformer로 바꾸고,
TR은 그 반대입니다.

Sources.resolve는 s, s만 받고 'target' 분기를 타지 않습니다(experiment.py 116–125행). 네이티브 Large 상태는 사용하지 않습니다. 팔마다 fresh()로 새
추론 상태를 만들고(jf_eval.py 61–67행), switch+1부터 전파합니다(unseen_eval.py 180–186행). 과거 RGB를 읽으면 예외가 납니다(167–168행).

3. TT 재현과 identity smoke

TT는 기존 transformer trace의 프레임별 J와 요약 J·F·J&F를 1e-9로 비교합니다(experiment.py 144–160행). 서버의 기준 556개 영상–객체, 모든 전환에서 trace
길이가 switch+1 … end와 같았고, Small·Base·Transformer의 n은 0이 아니었습니다. 프레임 정렬은 맞습니다. 프레임별 F는 요약값만 검사합니다.

identity smoke는 같은 텐서를 V에 다시 넣었을 때 TT·RR과 딕셔너리가 같은지 봅니다(152–155행). 저장된 runs/smoke.json에서 identity_T는 TT와,
identity_R은 RR과 같고, RT·TR은 둘과 달랐습니다. 이 파일은 한 영상, 50% 컷, 3프레임입니다. 혼합 팔이 TT와 달라야 한다는 단언은 코드에 없습니다. 이번
파일에서는 실제로 달랐습니다.

4. 점수와 집단

J&F는 GT가 있는 프레임만 모아 케이스 안에서 J, F를 평균한 뒤 케이스를 균등 평균합니다(unseen_eval.py 123–129, 208–214행, experiment.py 236–246행).
점수는 0–1로 저장되고 집계 때 100을 곱합니다. Source-only와 Target-only는 기존 small·base 점수이고, TT만 다시 실행해 대조합니다.

both_tracked는 실험 출력을 쓰지 않습니다. 전환 프레임과 다음 프레임의 GT, last_visible == switch, 다음 프레임 Small·Base IoU 0.5 이상을
봅니다(131–135행). README의 보조 집단 정의와 같습니다. 주 분석은 전체 케이스입니다.

5. 실패와 bootstrap

실패는 Target-only보다 J&F가 10점 이상 낮은 경우입니다(237행, >=). 회복은 TT만 실패하고 해당 팔은 실패하지 않은 건, 새 실패는 그 반대입니다.
bootstrap은 영상 단위 5,000회, seed 7, 2.5–97.5 백분위이며 네 팔이 같은 표본을 씁니다(229–248행). 빈 영상은 클러스터에 들어가지 않습니다. 한
데이터셋이 전부 걸러지면 integers(0)에서 집계가 죽습니다. 기준 데이터에서는 전환 후 채점 프레임이 없는 케이스가 없었습니다.

6. 실행 가능성

서버 개인 체크아웃에서 ./test18.sh preflight를 실행했고 OK가 나왔습니다. test18.sh는 ~/cmmt-six-direction-training/env.sh를 읽고, 평가기 해시를
preflight.json과 비교하며, GPU UUID …0c560aa0…(물리 GPU 0)을 고정합니다. 코드나 가중치가 바뀌면 기존 결과 해시는 불일치로 건너뛰지 않습니다. 영상 픽셀
자체는 해시에 포함되지 않습니다. 이번 점검 때 두 GPU 사용량은 1MiB였습니다.

반드시 고칠 것. 없습니다.

선택. smoke가 혼합 팔의 점수 차이를 단언하지 않습니다. 프레임별 F는 평균만 봅니다. preflight 출력의 “556”은 영상–객체 수이고, 전환 행은 PUMA 78과
M3-VOS 530입니다.
