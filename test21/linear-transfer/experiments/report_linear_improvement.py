"""Validate completed exploratory runs and write a concise Korean report."""
import argparse
from datetime import datetime
import json
from pathlib import Path

import torch

from linear_refinement import read_frozen_run
from linear_context import expanded_spatial, subset, ALPHAS
from linear_transfer.common import sha, write_json
from linear_transfer.data import load_pair
from linear_transfer.regression import Affine, Moments, metrics, solve


def run(source, refinement, context):
    r = json.loads((refinement / "results.json").read_text())
    c = json.loads((context / "results.json").read_text())
    if r["status"] != "complete" or c["status"] != "complete":
        raise ValueError("both searches must complete")
    for result in (r, c):
        for path, expected in {**result["input_sha256"], **result["code_sha256"]}.items():
            if sha(path) != expected:
                raise ValueError(f"input or code changed: {path}")
    original_audit = json.loads((source / "completion_audit.json").read_text())
    for path, expected in original_audit["files"].items():
        if sha(source / path) != expected:
            raise ValueError(f"original artifact changed: {path}")
    export_path = context / "exploratory_context_fp32.pt"
    exported = torch.load(export_path, weights_only=True, map_location="cpu")
    checks = []
    for dataset in ("lvos", "mose"):
        fixed, _, _ = read_frozen_run(source, dataset)
        fit_dir = source / f"{dataset}-fit"
        selection = json.loads((fit_dir / "selection/selection.json").read_text())
        for path, expected in selection["code_hashes"].items():
            if sha(path) != expected:
                raise ValueError(f"original implementation changed: {path}")
        joint = {s: Moments.from_payload(torch.load(context / "stats" / f"{dataset}-{s}.pt",
                    weights_only=True, map_location="cpu")["moments"]) for s in ("fit", "development")}
        cfg = json.loads((fit_dir / "protocol.json").read_text())["config"]
        catalog = json.loads((fit_dir / "data_manifest.json").read_text())
        # Real data verifies contraction, analytic SSE and exported coefficient shape.
        row = next(row for row in catalog["rows"] if row["split"] == "development")
        source_state, target_state, _ = load_pair(row, cfg)
        idx = tuple(source_state.validity.nonzero()[0].tolist())
        m = source_state.spatial_memory[idx].double().movedim(0, -1).reshape(-1, 64)
        y = target_state.spatial_memory[idx].double().movedim(0, -1).reshape(-1, 64)
        p = source_state.object_pointer[idx].double()
        pt = target_state.object_pointer[idx].double()
        mean = m.mean(0)
        for name, result in c["results"][dataset].items():
            head = name.split("_")[0]
            if head == "pointer":
                stats = {s: subset(joint[s], torch.arange(320), torch.arange(256)) for s in joint}
                x, target = torch.cat((p, mean))[None], pt[None]
            else:
                extra = name.split("_plus_")[1]
                stats = {s: expanded_spatial(fixed[s][head], joint[s], 256, extra) for s in joint}
                extra_vector = {"pointer": p, "mean": mean, "both": torch.cat((p, mean))}[extra]
                x, target = torch.cat((m, extra_vector[None].expand(len(m), -1)), 1), y
            selected = result["selected"]
            model = solve(stats["fit"], selected["alpha"])
            mse = metrics(stats["development"], model, stats["fit"].rms2())["mse"]
            if abs(mse - selected["development_mse"]) > 1e-10:
                raise ValueError("selected metric cannot be reproduced")
            best = min(v["development_mse"] for v in result["candidates"])
            if mse > best * (1 + 1e-8) + 1e-12:
                raise ValueError("incorrect selection")
            payload = exported["datasets"][dataset][name]
            torch.testing.assert_close(payload["weight"], model.weight.float(), rtol=0, atol=0)
            torch.testing.assert_close(payload["bias"], model.bias.float(), rtol=0, atol=0)
            sample = Moments(x.shape[1], target.shape[1])
            sample.update(x, target)
            actual = (model(x) - target).square().mean().item()
            analytical = metrics(sample, model, stats["fit"].rms2())["mse"]
            if abs(actual - analytical) > 1e-10:
                raise ValueError("real-observation SSE mismatch")
            if head == "spatial":
                folded = m @ model.weight[:64] + (extra_vector @ model.weight[64:] + model.bias)
                torch.testing.assert_close(folded, model(x), atol=1e-10, rtol=1e-10)
            checks.append(dict(dataset=dataset, variant=name, sample_pair_sha256=row["sha256"],
                               sample_record=list(idx), full_development_mse=mse,
                               real_record_sse_error=abs(actual - analytical)))
    audit = dict(status="passed", original_artifacts_and_source_unchanged=True,
                 full_metrics_and_exports_reproduced=True, real_record_checks=checks,
                 actual_vos=False, full_fp32_bf16_matmul_evaluation=False,
                 context_export_sha256=sha(export_path))
    write_json(context / "validation.json", audit)

    lines = ["# 선형 변환 개선 탐색 결과", "",
        f"작성: {datetime.now().astimezone().isoformat(timespec='seconds')}", "",
        "기존 affine의 계수 추정만 바꾸는 후보와, source 상태의 정보를 추가하는 선형 후보를 분리해 비교했다. "
        "원본 전체 fit/development와 record occurrence를 유지했다. LVOS와 MOSE는 별도 mapper다.", "",
        "모든 표는 전체 development 충분통계에서 구한 FP64 MSE다. 기존 실행의 FP64 값과 비교했다. "
        "이전 보고서의 BF16 handoff 표와 수치를 섞지 않는다. 감소율의 분모는 Direct Copy가 아니라 기존 선택 Ridge의 MSE다.", "",
        "## 입력과 구조를 유지한 결과", "",
        "| 방법 | LVOS 공간 감소율 | LVOS 포인터 감소율 | MOSE 공간 감소율 | MOSE 포인터 감소율 |",
        "|---|---:|---:|---:|---:|"]
    names = {"fine_ridge": "alpha 세분화", "standardized_ridge": "입력 표준화 Ridge", "pcr": "PCR",
             "reduced_rank_ridge": "Reduced-rank Ridge", "outputwise_ridge": "출력 좌표별 Ridge"}
    for family, label in names.items():
        values = [r["results"][d][h]["families"][family]["relative_mse_reduction_pct"]
                  for d in ("lvos", "mose") for h in ("spatial", "pointer")]
        lines.append("| " + label + " | " + " | ".join(f"{v:.6f}%" for v in values) + " |")
    lines += ["", "음수는 악화다. 공간의 개선은 매우 작다. 출력 좌표별 Ridge는 같은 development에서 최대 256개의 alpha를 선택하므로 선택 편향이 더 클 수 있다. 독립 test 개선으로 해석하지 않는다.",
              "", "## 선형 입력 확장 결과", "",
              "| 데이터 | 후보 | 기존 MSE | 후보 MSE | 상대 MSE 감소 | alpha |",
              "|---|---|---:|---:|---:|---:|"]
    labels = {"pointer_plus_mean_spatial": "포인터 + 공간 평균", "spatial_plus_pointer": "공간 + 포인터",
              "spatial_plus_mean": "공간 + 공간 평균", "spatial_plus_both": "공간 + 포인터 + 공간 평균"}
    for dataset, variants in c["results"].items():
        for name, v in variants.items():
            s = v["selected"]
            lines.append(f"| {dataset.upper()} | {labels[name]} | {v['baseline_mse']:.9f} | {s['development_mse']:.9f} | {v['relative_mse_reduction_pct']:.4f}% | {s['alpha']:g} |")
    lines += ["", "## 구조와 해석", "",
        "공간 평균을 추가하는 함수는 다음과 같다.", "",
        r"\[\bar M=\frac{1}{4096}\sum_{h,w}M_{h,w},\qquad\widehat M_{h,w}=M_{h,w}A+\bar M B+b.\]", "",
        "평균과 행렬 곱, 덧셈은 선형 연산이고 bias까지 포함해 전체 상태에 대한 affine이다. "
        "원래 위치별 64→64 mapper에 64차원 공간 평균을 추가한 128→64 mapper이므로 입력 범위가 늘었다. "
        "공간 계수는 4,160개에서 8,256개, 기존 포인터를 유지한 전체 계수는 69,952개에서 74,048개로 늘어난다. "
        "평균의 변환은 record당 한 번 계산해 모든 위치에 더할 수 있다. 온라인 속도는 아직 측정하지 않았다.", "",
        "기존 입력을 유지한 개선과 입력 확장의 개선은 다른 비교다. 선형 층을 여러 개 쌓는 것만으로는 제약 없는 단일 affine보다 함수 집합이 넓어지지 않는다. "
        "추가 탐색으로는 고정 3×3 이웃의 선형 결합을 고려할 수 있지만, 이번에는 측정하지 않았다.", "",
        "## 검증과 한계", "",
        "- 원본 충분통계 SHA, 원본 결과와 source code hash, 새 pair의 SHA·metadata·validity를 검사했다.",
        "- 새 record 통계의 pointer 평균·공분산·교차곱과 spatial 평균이 원본 전체 통계와 일치한다.",
        "- 수치 테스트 6개를 통과했다. 표준화·PCR·Reduced-rank 해를 직접 계산과 비교했고, 확장 충분통계를 전체 행렬과 비교했다.",
        "- 선택 alpha와 전체 development MSE, FP32 export를 다시 계산해 확인했다. 데이터셋마다 실제 development pair 1개에서 유효 record 1개를 골라 4개 확장 함수의 SSE와 공간 분해식을 검산했다.",
        "- FP32 계수는 저장했지만 전체 FP32 matmul·BF16 출력 평가와 SAM2 주입·VOS 평가는 수행하지 않았다.",
        "- Development를 반복해 후보 선택에 사용했다. 작은 개선을 일반화 성능이나 유의한 차이로 주장하지 않는다. 다음 확인은 영상 단위의 독립 평가가 필요하다.",
        "- 기존 pair의 역사적 모델 checkpoint hash 불명, 독립 rollout 이력 차이 가능성, MOSE 선택 manifest 범위라는 원래 한계가 유지된다.", "",
        "## 파일과 재현", "",
        f"- 입력 유지 탐색: `{refinement}` (`results.json`, `candidates.csv`, `exploratory_affine_fp32.pt`).",
        "- 입력 확장: `results.json`, `stats/`, `exploratory_context_fp32.pt`.",
        "- 검산: [validation.json](validation.json).",
        "- 설정·수식·명령: [LINEAR_METHODS.md](../../experiments/LINEAR_METHODS.md).",
        f"- 입력 유지 통계 탐색: {r['seconds']:.2f}초. 입력 확장 record 통계 읽기·계산 누적: {sum(c['costs'].values()):.2f}초. 원본 통계 생성 비용은 재사용했으므로 포함하지 않았다.", "",
        "## 참고", "",
        "출력별 penalty는 [Ridge 공식 문서](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)에 설명돼 있다. "
        "저차원 회귀는 [Mukherjee & Zhu (2011), 식 (9)~(10)](https://dept.stat.lsa.umich.edu/~jizhu/pubs/Mukherjee-SADM11.pdf)를 따랐다. "
        "공간 평균을 추가하는 구성은 이번 SAM2 상태에 맞춘 제안이다.", ""]
    (context / "REPORT.md").write_text("\n".join(lines))
    print(json.dumps(dict(status="passed", real_record_checks=len(checks), report=str(context / "REPORT.md"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--refinement", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.source.resolve(), args.refinement.resolve(), args.context.resolve())
