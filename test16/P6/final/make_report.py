"""Build the final report only after the two complete audits have produced their tables."""
import csv
from pathlib import Path
from statistics import mean, median

HERE=Path(__file__).resolve().parent
DISPLAY={"small":"Small 단독","base":"Base 단독","replay":"Base 전체 재생","direct":"직접 복사",
         "mask":"첫 프레임·최근 관측 마스크(O+LV)","mask_only":"직전 마스크 재시작","translator":"Translator v1"}


def load(name):
    with (HERE/name).open() as stream:
        return list(csv.DictReader(stream))


def make():
    external=load("external_summary.csv")
    davis=load("davis_summary.csv")
    cases=load("external_per_case.csv")
    assert len(external)==56 and len(davis)==7 and len(cases)==840
    replays=[r for r in cases if r["method"]=="replay"]
    translated=[r for r in cases if r["method"]=="translator"]
    assert len(replays)==len(translated)==120
    replay_reads=sum(int(r["historical_rgb"]) for r in replays)
    translated_reads=sum(int(r["historical_rgb"]) for r in translated)
    checked_labels=sum(int(r["n"])-int(r["cut"])-1 for r in replays)
    lines=["# Cutie-small → Cutie-base FIFO 최종 평가","",
           "**Cutie-small의 FIFO 메모리를 변환하면 과거 프레임 재생 없이 Cutie-base로 전환할 수 있었다.** 직접 복사 때의 품질 손실은 두 외부 표본 모두에서 회복했지만, Small을 계속 실행하는 것보다 분할 품질이 일관되게 좋아진다는 근거는 얻지 못했다. 전체 재생에 비해 처리량이 높았고, 전환 후 평균 J&F는 두 표본 모두에서 전체 재생 쪽이 높았다.",
           "", "DAVIS에서 선정한 epoch 36 체크포인트를 고정하고, 기존 Cutie 전환 실험에 포함되지 않은 LVOSv2 valid 20편·M3VOS val 20편에서 평가했다. 각 영상에 25%, 50%, 75% 전환을 적용했다. 네트워크 전송이나 재학습 없이 같은 GPU에서 같은 객체를 끝까지 추적하는 조건이다.",
           "", "## 외부 평가", "",
           "주 지표는 전환 다음 프레임부터 마지막까지의 영상 균등 J&F다. 같은 영상의 세 컷에 같은 가중치를 주었다. 처리량은 전체 입력 RGB 읽기부터 마지막 CPU 라벨까지 각 실행의 프레임 수 합을 시간 합으로 나눈 값이다.",
           "", "| 방법 | LVOSv2 J&F | LVOSv2 FPS | M3VOS J&F | M3VOS FPS |","|---|---:|---:|---:|---:|"]
    s={(r["dataset"],int(r["pct"]),r["method"]):r for r in external}
    for method,label in DISPLAY.items():
        lv,m3=s["lvos",0,method],s["m3vos",0,method]
        lines.append(f"| {label} | {float(lv['suffix_JF']):.2f} | {float(lv['fps']):.2f} | {float(m3['suffix_JF']):.2f} | {float(m3['fps']):.2f} |")
    lines.extend(["","| Translator − 비교군 | LVOSv2 평균 차이 [95% 구간] | M3VOS 평균 차이 [95% 구간] |",
                  "|---|---:|---:|"])
    for m in ("direct","small","replay","mask","mask_only"):
        def interval(ds):
            row=s[ds,0,m]
            return f"{float(row['delta_vs_baseline']):+.2f} [{float(row['lo95']):+.2f}, {float(row['hi95']):+.2f}]"
        lines.append(f"| {DISPLAY[m]} | {interval('lvos')} | {interval('m3vos')} |")
    lines+=["","구간은 같은 영상의 컷별 차이를 먼저 평균한 뒤 영상 단위 복원추출 10,000회로 계산했다. 각 데이터셋의 20편 표본과 고정된 가중치에 대한 불확실성이다.",
            "", "![전환 시점별 품질과 처리량](external_comparison.png)","",
            "## 언제 차이가 컸는가","",
            "| 데이터 | 전환 | Translator J&F | Small 대비 | 직접 복사 대비 | 전체 재생 대비 |",
            "|---|---:|---:|---:|---:|---:|"]
    for ds,name in (("lvos","LVOSv2"),("m3vos","M3VOS")):
        for pct in (25,50,75):
            tr=float(s[ds,pct,"translator"]["suffix_JF"])
            diff=[float(s[ds,pct,m]["delta_vs_baseline"]) for m in ("small","direct","replay")]
            lines.append(f"| {name} | {pct}% | {tr:.2f} | {diff[0]:+.2f} | {diff[1]:+.2f} | {diff[2]:+.2f} |")
    lines+=["","객체 균등 J&F, J·F 각각의 값, 첫 후속 프레임, 전체 영상 J&F(입력 프레임 0 제외), GPU 메모리와 영상별 결과를 함께 제공한다. [분할·컷별 전체 표](external_summary.csv) · [영상별 결과](external_per_case.csv) · [시점별 J&F](external_curve.csv) · [원본](external_raw/)"]
    bycase={(r["dataset"],r["video"],r["pct"],r["method"]):float(r["suffix_JF"]) for r in cases}
    for ds,label in (("lvos","LVOSv2"),("m3vos","M3VOS")):
        differences=sorted((v-bycase[d,vid,p,"small"],vid,p) for (d,vid,p,m),v in bycase.items() if d==ds and m=="translator")
        low,high=differences[0],differences[-1]
        lines+=["",f"{label}에서 Small 단독 대비 하락이 가장 큰 사례는 {low[1]}의 {low[2]}% 컷({low[0]:+.2f}점), 상승이 가장 큰 사례는 {high[1]}의 {high[2]}% 컷({high[0]:+.2f}점)이었다. 사례 선택은 평가 후 수행했다."]
    observations={(r["dataset"],r["method"],r["axis"],r["level"]):r for r in load("external_observations.csv")}
    lines+=["","| 데이터 | 관측 구간 | 해당 영상 | Translator J&F | Small 대비 | O+LV 대비 |",
            "|---|---|---:|---:|---:|---:|"]
    for ds,label in (("lvos","LVOSv2"),("m3vos","M3VOS")):
        for axis,level,group in (("offset","1-5","전환 후 1–5프레임"),("offset","101+","전환 후 101프레임 이후"),
                                 ("object_count","multiple","다중 객체 영상"),("visibility","reappeared","주석에서 객체가 다시 보인 첫 프레임")):
            if (ds,"translator",axis,level) not in observations:
                continue
            row=observations[ds,"translator",axis,level]
            tr=float(row["JF"])
            small,mask=(float(observations[ds,m,axis,level]["JF"]) for m in ("small","mask"))
            lines.append(f"| {label} | {group} | {row['videos']} | {tr:.2f} | {tr-small:+.2f} | {tr-mask:+.2f} |")
    lines+=["","각 행은 해당 관측이 있는 컷을 영상 안에서 평균한 뒤 영상을 균등 집계했다. 재등장은 제공된 인접 두 주석에서 해당 객체의 픽셀이 0개였다가 다시 생긴 경우다. 가림이나 화면 이탈의 원인은 따로 분류하지 않았다. 시간대별로 포함되는 영상과 프레임이 달라질 수 있다. [구간별 표와 표본 수](external_observations.csv)"]
    lines+=["","## DAVIS 기준 조건과 실행 비용","",
            "DAVIS val 30편에서 t=5 전환의 전체 영상 경로를 7방법 × 3회씩 다시 측정했다. 이 측정은 GPU 라벨 생성까지 포함하며, CPU 라벨을 반환하는 외부 측정과 분리했다.",
            "", "| 방법 | 전체 영상 J&F | 전환 이후 J&F | 전체 FPS | 총 활성 메모리 피크 중앙값(MiB) |","|---|---:|---:|---:|---:|"]
    for r in davis:
        lines.append(f"| {DISPLAY[r['method']]} | {float(r['mean_whole_JF']):.2f} | {float(r['video_suffix_JF']):.2f} | {float(r['fps']):.2f} | {float(r['median_peak_MiB']):.1f} |")
    stage=load("davis_stages.csv")
    stats=[median(float(row[f]) for row in stage) for f in ("snapshot_MiB","extract_ms","inject_ms","translate_ms")]
    lines+=["",f"DAVIS의 스냅샷 중앙값은 {stats[0]:.2f} MiB였다. 추출·주입·변환 단계의 영상별 3회 중앙값을 다시 30편에서 집계한 값은 각각 {stats[1]:.2f}, {stats[2]:.2f}, {stats[3]:.2f} ms다. 개별 단계에서 동기화하므로 합이 전체 시간과 일치할 필요는 없다.",
            "", "![DAVIS 처리량·메모리·첫 출력 비용](davis_cost.png)","",
            "![DAVIS 전환 직후 품질](davis_quality.png)","",
            "![DAVIS에서 관측된 두 영상의 분할 예](davis_examples.png)","",
            "## 표상과 종합 해석","",
            "별도 Base prefix를 계산해 DAVIS 검증 영상의 state와 첫 readout을 오프라인으로 비교했다. 각 영상 안에서 value의 객체별 통계를 평균한 뒤 영상을 균등 집계했다. 이 Base 상태는 온라인 Translator의 입력에서 제외했다.",
            "", "| 상태 | 직접 복사 MSE | Translator MSE | 직접 복사 R² | Translator R² | 직접 복사 코사인 | Translator 코사인 |","|---|---:|---:|---:|---:|---:|---:|"]
    rep={(r["field"],r["method"]):r for r in load("davis_representation_summary.csv")}
    for f in ("key","log_shrinkage","value","readout"):
        d,t=rep[f,"direct"],rep[f,"translator"]
        lines.append(f"| {f} | {float(d['mean_mse']):.4f} | {float(t['mean_mse']):.4f} | {float(d['mean_r2']):.3f} | {float(t['mean_r2']):.3f} | {float(d['mean_cosine']):.4f} | {float(t['mean_cosine']):.4f} |")
    lines+=["","DAVIS의 첫 후속 readout에서 Translator는 직접 복사보다 Base 기준 MSE가 낮았고 전환 후 분할도 회복됐다. P3의 오프라인 상태 교체에서는 130편·두 초기 컷 평균 J&F가 직접 복사 34.21, Base 주소만 교체 35.13, 값만 교체 24.90, 주소와 값 동시 교체 85.14였다. 주소와 값의 조합이 중요하다는 근거다. 개별 Translator 층의 인과 효과는 이 비교에서 식별할 수 없다. [P3 상태 교체 결과](../../P3/expanded/full2017-external20/RESULTS.md)",
            "","SAM2 test15의 O+LV와 논문 Translator J&F는 PUMaVOS에서 각각 71.45·64.66, M3VOS에서 64.55·59.09였다. SAM2에서 준비 시간 중앙값은 Translator 3.86 ms, O+LV 109.80 ms였다. Cutie의 DAVIS에서도 Translator의 첫 출력은 O+LV보다 빨랐다(23.13 대 33.96 ms). SAM2는 가시 프레임 중심 채점과 다른 전환 조건을 사용했고 시간 측정 종료 지점도 다르다. 두 모델 계열의 절대 수치나 속도 배수를 직접 비교하기 어렵다. [SAM2 품질](https://github.com/memorybridge-team/vos-memory-system/blob/main/test15/results/summary.md) · [SAM2 시간 측정](https://github.com/memorybridge-team/vos-memory-system/blob/main/test15/results/cost_v2_summary.md)",
            "", "## 최종 판단", "",
            f"외부 120개 전환에서 Translator의 과거 RGB 추가 읽기는 총 {translated_reads:,}회였다. 같은 조건의 전체 재생은 과거 RGB를 {replay_reads:,}회 다시 읽었다. 컷별 후속 라벨 {checked_labels:,}건의 해시가 Base 단독과 모두 일치했다. 같은 영상에서 겹치는 컷은 이 검증 횟수에 각각 포함된다. 따라서 Small 상태를 이용해 Base의 추론을 이어가는 FIFO 경로가 작동한다."]
    for ds,label in (("lvos","LVOSv2"),("m3vos","M3VOS")):
        direct,small,mask,tr=(s[ds,0,m] for m in ("direct","small","mask","translator"))
        interval_overlaps_zero=float(small["lo95"]) <= 0 <= float(small["hi95"])
        direction="증가" if float(small["delta_vs_baseline"])>0 else "감소"
        interpretation="Small을 계속 사용했을 때와의 차이에는 양쪽 방향이 모두 허용된다." if interval_overlaps_zero else f"영상 단위 95% 구간 전체가 Small 대비 {direction} 방향에 있다."
        lines+=["",f"{label}에서 Translator의 직접 복사 대비 차이는 {float(direct['delta_vs_baseline']):+.2f}점(영상별 평균 개선 {direct['wins']}/20편), Small 대비 {float(small['delta_vs_baseline']):+.2f}점, O+LV 대비 {float(mask['delta_vs_baseline']):+.2f}점이었다. {interpretation} 전체 처리량은 Small {float(small['fps']):.2f} FPS, Translator {float(tr['fps']):.2f} FPS였다."]
    lines+=["","DAVIS t=5에서 Translator는 전체 재생보다 첫 출력을 80.36 ms 앞당겼고, 직전 마스크만 쓰는 재시작보다 14.58 ms 더 걸렸다. 전환 중 추가 활성 GPU 메모리 중앙값은 Translator 275.75 MiB, O+LV 275.35 MiB였다. 이 조건에서 확인된 O+LV 대비 이점은 첫 출력 지연에 있다. [첫 출력 지연·메모리 비교](../DAVIS_t5_평가.md)",
            "", "이번 평가에서 확인하는 범위는 고정 체크포인트의 FIFO 전환과 첫 프레임에서 공식 대상 전체가 주어진 영상이다. 외부 전체 시간은 조건별 1회 측정이며 두 모델과 Translator가 상주한다. 모델 로딩, 네트워크 비용, 장기 메모리 압축 이후 전환, 학습 시드 간 변동 및 별도 ridge 모델 대비 MLP의 필요성은 이 실행에서 측정하지 않았다. P3의 주소·값 교체는 이미 계산한 Base 과거 상태를 쓰는 오프라인 개입이다.",
            "", "[프로토콜 및 실행법](프로토콜.md) · [후보 선정](candidates.json) · [주석 전수 감사](target_audit.json) · [DAVIS 세부 측정](davis_per_video.csv) · [표상 원자료](davis_representation.csv)"]
    (HERE/"최종_평가.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    make()
