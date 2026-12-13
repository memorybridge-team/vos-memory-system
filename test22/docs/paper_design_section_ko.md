# 논문 초안: 번역기 설계 (Design Rationale)

이 파일은 논문에 넣을 설계 설명의 초안이다. 분량은 약 한 쪽이다.

- 인용은 번호 형식 `[n]`으로 적었다. 기존 논문 파일(hwp)을 열어 볼 수 없어서 인용 형식을 확인하지 못했다. 다른 형식을 쓴다면 번호만 바꾸면 된다.
- 출처에 기대는 문장 뒤에는 `〔근거: …〕`를 붙였다. 쪽수는 디스크에 있는 PDF(대부분 arXiv 판)의 쪽수이다. 논문에 넣을 때는 이 표시를 지운다. 각 근거가 실제로 무엇을 말하는지는 `docs/translator_model_design.md`의 2절과 7절에 있다.
- 학습한 모델이 아직 없으므로 성능에 관한 문장은 없다. 결과가 나오기 전에는 "더 정확하다", "충분하다", "작은 보정" 같은 표현을 넣지 않는다.
- 2026-11-12에 PDF를 직접 읽고 고친 판이다. 바뀐 점: [24]를 추가했고, 3.2절·3.3절·3.4절·3.5절의 근거를 고쳤다.

---

## 3. 번역기 설계

### 3.1 입력과 출력

SAM 2는 프레임마다 메모리 기록 하나를 만든다. 기록은 공간 메모리와 객체 포인터로 이루어진다 [1]. 〔근거: SAM 2 [1] 4절, 부록 D〕 SAM 2.1의 Small, Base+, Large는 backbone은 다르지만 기록의 모양은 같다. 공간 메모리는 64채널, 64×64 위치이고 객체 포인터는 길이 256의 벡터이다. 〔근거: SAM 2.1 공개 config와 저장된 state에서 직접 확인. 논문 [1]은 메모리 특징을 64차원으로 투영한다고 적는다〕

번역기는 전환 시점에 작은 모델이 저장해 둔 기록을 받아, 큰 모델이 읽을 수 있는 기록으로 바꾼다. 두 SAM 2.1 모델은 모두 고정한다. 번역기는 기록을 하나씩 따로 처리하며, 기록·객체·프레임 사이에 정보를 주고받지 않는다. SAM 2가 각 기록을 한 프레임에서 만들기 때문이다. 〔근거: SAM 2 [1] 4절. EdgeTAM [19] 4쪽도 저장된 메모리를 프레임별로 따로 처리한다〕 프레임 번호, 기록 순서, 유효 여부, 객체 번호는 바꾸지 않는다. 위치 인코딩은 큰 모델이 다시 만든다.

### 3.2 Stitching layer

두 모델은 입력 크기와 stride가 같으므로 메모리의 위치 (i, j)는 두 모델에서 같은 영상 영역에 놓인다. 그러나 채널 좌표는 공유하지 않는다. 따로 학습한 두 망의 채널은 서로 맞지 않으며, 변환 없이 그대로 이으면 작동하지 않는다고 알려져 있다 [2]. 〔근거: Lenc와 Vedaldi [2] 7쪽. 항등 map으로 이으면 top-1 오류가 99%를 넘는다〕 그래서 번역기의 첫 단계는 채널 좌표를 바꾸는 선형 map이다.

$$Z = S(M) = WM + b$$

여기서 $M$은 작은 모델의 공간 메모리이고, $W$와 $b$는 모든 위치에서 같다. 즉 $S$는 1×1 convolution이다. 이 층은 model stitching의 stitching layer와 같은 형태이다 [3, 4]. 〔근거: Bansal 외 [3] 4–5쪽은 고정한 두 모델 사이에 1×1 convolution을 둔다. Csiszárik 외 [4] 4쪽도 1×1 convolution을 쓰고 나머지 망은 고정한다. Lenc와 Vedaldi [2] 4쪽은 학습하는 선형 필터 층이라는 생각을 처음 제시했으나 필터 크기는 밝히지 않는다〕 다만 이 연구들은 분류 모델의 중간 층을 잇는다. 저장된 메모리 기록에 적용한 것은 본 연구의 설정이다.

$W$와 $b$는 쌍을 이룬 기록에서 ridge 회귀 [6]로 구한 값에서 시작해 학습한다. 최소제곱 해에서 시작해 stitching layer를 학습하는 방법은 선행 연구를 따른 것이다 [4, 5]. 〔근거: Csiszárik 외 [4] 6쪽은 최소제곱 해로 초기화했을 때 학습이 가장 안정적이었다고 보고한다. Pan 외 [5] 5쪽, 8쪽도 최소제곱 해로 초기화한 뒤 학습한다. 두 연구 모두 최소제곱 해만으로는 부족하다고 보고한다. Pan 외는 이어 붙인 모델도 함께 학습하지만 본 연구는 두 모델을 고정한다〕 저장된 상태를 닫힌 형식의 ridge map으로 같은 모델군의 다른 크기 모델에 옮기는 방법은 언어 모델의 key-value cache에서 먼저 쓰였다 [24]. 〔근거: Heo 외 [24] 1쪽, 3쪽〕

### 3.3 두 모델

Stitching layer 뒤에는 Pre-LN Transformer 블록 [8, 9, 10, 22] 하나를 둔다. 블록의 각 부분층은 residual 가지 [7]이므로, 블록은 선형 추정값 $Z$에 대한 보정을 학습한다. 선형 map만으로 부족한 모델 쌍에서 비선형 map이 도움이 된다는 보고가 있다 [24]. 〔근거: Heo 외 [24] 7쪽. 단, 그 연구는 선형 map을 MLP로 바꾸며, 선형 map 위에 블록을 더하지는 않는다〕

$$Z \leftarrow Z + \mathrm{Attn}(\mathrm{LN}(Z)) \quad \text{(Transformer 모델만)}$$
$$\hat{M} = Z + \mathrm{FFN}(\mathrm{LN}(Z))$$

**MLP 모델**은 feed-forward 부분층만 가진다. 이 부분층은 모든 위치에 같은 2층 망(64→256→64, GELU [21])을 적용한다 [8, 9]. 〔근거: Vaswani 외 [8] 5쪽의 위치별 feed-forward 망과 내부 너비 4배. GELU와 Pre-LN은 ViT [9] 3–4쪽. 같은 형태(선형 2층, GELU, 너비 4배)의 망을 다른 모델의 특징 공간으로 가는 projector로 쓴 예는 UNIC [18] 3쪽이며, 그 projector는 학습 중에만 쓰인다〕 따라서 MLP 모델은 이웃 위치를 보지 않는다.

**Transformer 모델**은 여기에 self-attention 부분층 하나를 더한 것이다. 각 위치는 같은 기록 안의 다른 위치를 참조한다. 계산량을 줄이기 위해 key와 value는 가로·세로 4배로 줄인 격자(16×16)에서 만든다 [12]. 〔근거: PVT [12] 4–5쪽의 spatial-reduction attention. 단, PVT는 64채널 단계에서 8배, 그다음 단계에서 4배를 쓴다(6쪽). MViTv2 [20] 4쪽은 해상도가 가장 높은 단계에서 4배를 쓴다〕 위치 정보는 고정 sine 인코딩을 attention의 query와 key에만 더한다 [13]. 〔근거: DETR [13] 6쪽, 22쪽. SAM 2의 memory attention도 sine 위치 인코딩을 쓴다 [1]〕 Head는 하나이다. 〔근거: PVT [12] 6쪽의 64채널 단계가 head 1개. head 하나의 크기 64는 Vaswani 외 [8] 5쪽과 같다〕

두 모델은 attention 부분층 하나만 다르고 나머지 부품과 설정은 같다. Attention의 출력 projection이 0이면 Transformer 모델은 MLP 모델과 같은 함수가 된다. 그러므로 두 모델의 비교는 공간 문맥의 효과를 보는 ablation이다. 다른 구조의 모델에서는 같은 위치의 특징이 같은 내용을 담지 않을 수 있다는 지적 [15]이 공간 문맥을 넣어 보는 동기이다. 〔근거: Lin 외 [15] 1–2쪽. 이 연구는 student를 학습하는 distillation에서의 논의이다. 반대로 Bansal 외 [3] 14쪽은 같은 구조의 두 망에서 stitching layer의 kernel을 키워도 차이가 거의 없다고 보고한다〕 공간 문맥이 실제로 필요한지는 본 연구가 실험으로 확인할 질문이며, 설계만으로는 주장하지 않는다.

각 부분층의 마지막 선형층은 0에서 시작한다 [11]. 〔근거: Fixup [11] 5쪽의 규칙 1. Goyal 외 [23] 6쪽도 residual 블록의 마지막 BN scale을 0으로 둔다〕 그러므로 학습 전의 번역기는 ridge로 구한 선형 map과 정확히 같다.

다음 값들은 조정하지 않았다. 블록은 가장 작은 구성인 1개를 쓴다. 〔근거: 학습된 모델의 특징을 Transformer 블록 하나로 보정한 예는 Denoising ViT [14] 3쪽〕 Feed-forward 확장 비율은 흔히 쓰는 4이고 [8, 9], key·value 축소 비율은 4이다. Pre-LN Transformer는 보통 출력 앞에 LayerNorm을 한 번 더 두지만 [10], 본 번역기는 두지 않는다. 〔근거: Xiong 외 [10] 2쪽〕 출력이 큰 모델이 읽는 메모리 특징이어서 그 크기(scale)를 유지해야 하기 때문이다. Stitching layer 뒤에 학습하는 블록을 두는 조합은 본 연구의 설계이며, 각 부분은 위의 선행 연구를 따른다.

### 3.4 객체 포인터

객체 포인터는 선형 map $\hat{p} = Ap + c$로 번역하며, $A$와 $c$도 ridge 회귀로 구한 값에서 시작한다. 따로 학습한 두 벡터 공간 사이를 쌍 데이터로 맞춘 선형 map은 널리 쓰여 왔다 [16, 17]. 〔근거: Mikolov 외 [16] 4쪽은 두 언어의 단어 벡터 공간 사이에서 제곱 오차를 줄이는 선형 변환을 학습한다. Lähner와 Moeller [17] 6쪽은 latent 벡터 정렬에서 선형 변환이 3층 MLP보다 시험 데이터에서 더 나았다고 보고한다. 두 연구의 대상은 단어·latent 벡터이며 객체 포인터가 아니다〕 포인터는 공간 메모리와 가중치를 공유하지 않는다. SAM 2는 포인터를 mask decoder의 출력 token에서 만들고 공간 메모리는 memory encoder에서 만들며, 둘의 크기(256, 64)도 다르기 때문이다 [1]. 〔근거: SAM 2 [1]. 전역 token과 patch token에 projector를 따로 둔 예는 UNIC [18] 4쪽〕

### 3.5 세 쌍에 하나의 구조

Small→Base+, Small→Large, Base+→Large의 세 쌍에 같은 구조와 같은 설정을 쓴다. 쌍마다 다른 것은 가중치와 ridge 해, 그리고 같은 절차가 고른 학습 설정뿐이다. 세 모델의 기록 모양이 같으므로 구조 안에 특정 쌍에 묶인 부분은 없다. 한 모델군의 여러 크기 사이에 같은 형태의 map을 쓴 선행 연구가 있다 [5, 24]. 〔근거: Pan 외 [5] 4쪽, 8쪽은 모든 stitch에 1×1 convolution을 쓴다. 다만 기본 설정에서는 이웃한 크기끼리만 잇고, DeiT-Ti와 DeiT-B처럼 이웃이 아닌 크기를 이으면 대체로 성능이 낮다고 보고한다. Heo 외 [24] 1쪽, 6쪽은 세 모델군의 여섯 쌍에 같은 map 설계를 쓰는데, 네 쌍은 잘 유지되고 두 쌍은 크게 떨어진다. Small→Large는 이웃이 아닌 쌍이다〕 따라서 세 쌍에서 같은 구조가 같은 정도로 작동한다고 가정하지 않으며, 쌍별 결과는 실험에서 따로 보고한다.

우리가 아는 범위에서, 한 영상 객체 분할 모델의 메모리 뱅크를 다른 모델이 쓰도록 번역하는 문제를 다룬 선행 연구는 없다. 가장 가까운 설정은 같은 모델군의 언어 모델 사이에서 key-value cache를 옮기는 연구이다 [24]. 〔근거: 영상 분할 분야에서는 문헌 검색에서 찾지 못함. 가까운 연구는 SAM 2를 작은 모델로 증류하는 EdgeTAM [19]이며, 실행 중에 모델을 바꾸지는 않는다. Heo 외 [24]는 arXiv 사전 공개 논문이다〕

---

## 참고문헌 (초안에서 쓴 것)

[1] N. Ravi, V. Gabeur, Y.-T. Hu, et al., "SAM 2: Segment Anything in Images and Videos," ICLR, 2025.
[2] K. Lenc and A. Vedaldi, "Understanding image representations by measuring their equivariance and equivalence," CVPR, 2015.
[3] Y. Bansal, P. Nakkiran, and B. Barak, "Revisiting Model Stitching to Compare Neural Representations," NeurIPS, 2021.
[4] A. Csiszárik, P. Kőrösi-Szabó, Á. K. Matszangosz, G. Papp, and D. Varga, "Similarity and Matching of Neural Network Representations," NeurIPS, 2021.
[5] Z. Pan, J. Cai, and B. Zhuang, "Stitchable Neural Networks," CVPR, 2023.
[6] A. E. Hoerl and R. W. Kennard, "Ridge Regression: Biased Estimation for Nonorthogonal Problems," Technometrics, vol. 12, no. 1, pp. 55–67, 1970.
[7] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," CVPR, 2016.
[8] A. Vaswani, N. Shazeer, N. Parmar, et al., "Attention Is All You Need," NeurIPS, 2017.
[9] A. Dosovitskiy, L. Beyer, A. Kolesnikov, et al., "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale," ICLR, 2021.
[10] R. Xiong, Y. Yang, D. He, et al., "On Layer Normalization in the Transformer Architecture," ICML, 2020.
[11] H. Zhang, Y. N. Dauphin, and T. Ma, "Fixup Initialization: Residual Learning Without Normalization," ICLR, 2019.
[12] W. Wang, E. Xie, X. Li, et al., "Pyramid Vision Transformer: A Versatile Backbone for Dense Prediction without Convolutions," ICCV, 2021.
[13] N. Carion, F. Massa, G. Synnaeve, et al., "End-to-End Object Detection with Transformers," ECCV, 2020.
[14] J. Yang, K. Z. Luo, J. Li, et al., "Denoising Vision Transformers," ECCV, 2024.
[15] S. Lin, H. Xie, B. Wang, et al., "Knowledge Distillation via the Target-aware Transformer," CVPR, 2022.
[16] T. Mikolov, Q. V. Le, and I. Sutskever, "Exploiting Similarities among Languages for Machine Translation," arXiv:1309.4168, 2013.
[17] Z. Lähner and M. Moeller, "On the Direct Alignment of Latent Spaces," UniReps Workshop, PMLR 243, 2024.
[18] M. B. Sariyildiz, P. Weinzaepfel, T. Lucas, D. Larlus, and Y. Kalantidis, "UNIC: Universal Classification Models via Multi-teacher Distillation," ECCV, 2024.
[19] C. Zhou, C. Zhu, Y. Xiong, et al., "EdgeTAM: On-Device Track Anything Model," CVPR, 2025.
[20] Y. Li, C.-Y. Wu, H. Fan, et al., "MViTv2: Improved Multiscale Vision Transformers for Classification and Detection," CVPR, 2022.
[21] D. Hendrycks and K. Gimpel, "Gaussian Error Linear Units (GELUs)," arXiv:1606.08415, 2016.
[22] J. L. Ba, J. R. Kiros, and G. E. Hinton, "Layer Normalization," arXiv:1607.06450, 2016.
[23] P. Goyal, P. Dollár, R. Girshick, et al., "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour," arXiv:1706.02677, 2017.
[24] T. Heo, R. Shafipour, R. Zhao, et al., "Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse," arXiv:2608.03893, 2026.

확인할 것: [24]는 사전 공개 논문이라 학회가 없다. [19], [20], [18]의 학회는 서지 기록으로 확인했고 PDF(arXiv 판)에는 적혀 있지 않다. 저자 이름의 머리글자는 제출 전에 한 번 더 본다.
