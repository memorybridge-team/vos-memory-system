"""Exact FP64 3x3 affine statistics with zero padding and optional global mean.

Patch order is dy, dx, channel; no activation or per-input normalization.
Shared lag products and exact border corrections avoid 45 full Gram products.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from linear_refinement import ROOT, read_frozen_run, score, choose
from linear_context import subset, ALPHAS
from linear_transfer.common import environment, save_torch, sha, write_json, digest, peak_memory_bytes
from linear_transfer.data import load_pair
from linear_transfer.regression import Affine, Moments, metrics, solve

OFFSETS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


def explicit_rows(m, include_mean=True):
    """Reference construction only, used for bounded numerical validation."""
    batch, channels, height, width = m.shape
    patches = F.unfold(m, 3, padding=1).reshape(batch, channels, 9, height * width)
    rows = patches.permute(0, 3, 2, 1).reshape(-1, 9 * channels)
    if include_mean:
        mean = m.mean((-1, -2))[:, None].expand(-1, height * width, -1).reshape(-1, channels)
        rows = torch.cat((rows, mean), 1)
    return rows


def spatial_moments(source, target):
    """All pixels, including the border, with the exact explicit-design weights."""
    if source.ndim != 4 or target.ndim != 4 or source.shape != target.shape:
        raise ValueError("matching [records, channels, height, width] required")
    m = source.double().permute(0, 2, 3, 1).contiguous()
    y = target.double().permute(0, 2, 3, 1).contiguous()
    batch, height, width, channels = m.shape
    if not batch or height < 3 or width < 3:
        raise ValueError("nonempty records and grid at least 3x3 required")
    if not torch.isfinite(m).all() or not torch.isfinite(y).all():
        raise ValueError("nonfinite observation")
    size = height * width
    n = batch * size
    result = Moments(channels * 10, channels)
    result.n = n
    raw_xx, raw_xy = result.xx, result.xy
    sums, lag_cache, box_cache = [], {}, {}

    def corr_box(dy, dx, box):
        y0, y1, x0, x1 = box
        if y0 == y1 or x0 == x1:
            return torch.zeros(channels, channels, dtype=torch.float64)
        key = (dy, dx, *box)
        if key not in box_cache:
            a = m[:, y0:y1, x0:x1].reshape(-1, channels)
            b = m[:, y0 + dy:y1 + dy, x0 + dx:x1 + dx].reshape(-1, channels)
            box_cache[key] = a.T @ b
        return box_cache[key]

    for i, (ay, ax) in enumerate(OFFSETS):
        # q = pixel + offset; zero-valued outside pixels contribute no raw sum.
        qy0, qy1 = max(0, ay), min(height, height + ay)
        qx0, qx1 = max(0, ax), min(width, width + ax)
        sums.append(m[:, qy0:qy1, qx0:qx1].sum((1, 2)))
        ma = m[:, qy0:qy1, qx0:qx1].reshape(-1, channels)
        ya = y[:, qy0 - ay:qy1 - ay, qx0 - ax:qx1 - ax].reshape(-1, channels)
        raw_xy[i * channels:(i + 1) * channels] = ma.T @ ya
        for j in range(i, 9):
            by, bx = OFFSETS[j]
            dy, dx = by - ay, bx - ax
            base = (max(0, -dy), min(height, height - dy),
                    max(0, -dx), min(width, width - dx))
            by0, by1, bx0, bx1 = base
            y0, y1 = max(by0, ay), min(by1, height + ay)
            x0, x1 = max(bx0, ax), min(bx1, width + ax)
            if (dy, dx) not in lag_cache:
                lag_cache[(dy, dx)] = corr_box(dy, dx, base)
            value = lag_cache[(dy, dx)].clone()
            # Disjoint border strips retain zero-padding semantics exactly.
            for box in ((by0, y0, bx0, bx1), (y1, by1, bx0, bx1),
                        (y0, y1, bx0, x0), (y0, y1, x1, bx1)):
                value -= corr_box(dy, dx, box)
            raw_xx[i * channels:(i + 1) * channels, j * channels:(j + 1) * channels] = value
            raw_xx[j * channels:(j + 1) * channels, i * channels:(i + 1) * channels] = value.T
    shifted_sums = torch.cat(sums, 1)
    mean = sums[4] / size
    cross_mean = shifted_sums.T @ mean
    raw_xx[:9 * channels, 9 * channels:] = cross_mean
    raw_xx[9 * channels:, :9 * channels] = cross_mean.T
    raw_xx[9 * channels:, 9 * channels:] = size * (mean.T @ mean)
    raw_xy[9 * channels:] = mean.T @ y.sum((1, 2))
    result.mx = torch.cat((shifted_sums.sum(0), size * mean.sum(0))) / n
    result.my = y.mean((0, 1, 2))
    result.yy = (y - result.my).square().sum((0, 1, 2))
    result.xx = raw_xx - n * torch.outer(result.mx, result.mx)
    result.xy = raw_xy - n * torch.outer(result.mx, result.my)
    return result


def maps_to_kernels(model, channels=64):
    kernel = model.weight[:9 * channels].reshape(3, 3, channels, channels).permute(3, 2, 0, 1).contiguous()
    mean_weight = model.weight[9 * channels:]
    return kernel, mean_weight, model.bias


def predict(source, model):
    """Equivalent convolution; coefficients converted to the input floating dtype."""
    kernel, mean_weight, bias = maps_to_kernels(model, source.shape[1])
    output = F.conv2d(source, kernel.to(source), bias.to(source), padding=1)
    if mean_weight.numel():
        offset = source.mean((-1, -2)) @ mean_weight.to(source)
        output += offset[:, :, None, None]
    return output


def _calculate(source, target):
    start = time.monotonic()
    return spatial_moments(source, target), time.monotonic() - start


def accumulate(rows, cfg, path, identity, workers=4):
    stats = Moments(640, 64)
    done, elapsed, io_seconds, worker_seconds = 0, 0., 0., 0.
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved["identity"] != identity or saved["total_pairs"] != len(rows):
            raise ValueError("resume identity mismatch")
        stats = Moments.from_payload(saved["moments"])
        done = saved["completed_pairs"]
        elapsed, io_seconds, worker_seconds = saved["wall_seconds"], saved["io_seconds"], saved["worker_seconds"]
        if stats.n != sum(r["expected_records"] for r in rows[:done]) * 4096:
            raise ValueError("checkpoint observation mismatch")
        if saved["status"] == "complete":
            if done != len(rows):
                raise ValueError("incomplete checkpoint marked complete")
            return stats, {k: saved[k] for k in ("wall_seconds", "io_seconds", "worker_seconds")}
    start = time.monotonic()
    pending = deque()

    def consume():
        nonlocal done, worker_seconds
        index, count, future = pending.popleft()
        batch, duration = future.result()
        if index != done + 1 or batch.n != count * 4096:
            raise ValueError("out-of-order batch or observation mismatch")
        stats.merge(batch)
        worker_seconds += duration
        done = index
        if done % 25 == 0 or done == len(rows):
            wall = elapsed + time.monotonic() - start
            payload = dict(identity=identity, moments=stats.payload(), completed_pairs=done,
                total_pairs=len(rows), observations=stats.n, wall_seconds=wall,
                io_seconds=io_seconds, worker_seconds=worker_seconds,
                status="complete" if done == len(rows) else "running")
            save_torch(path, payload)
            write_json(path.with_suffix(".progress.json"), {k: v for k, v in payload.items()
                                                          if k not in ("moments", "identity")})
        if done % 250 == 0 or done == len(rows):
            print(path.stem, done, "/", len(rows), "elapsed", round(elapsed + time.monotonic() - start, 1), flush=True)

    # Reader remains serial: safe_globals contexts in torch.load are process-wide.
    # Pure tensor statistics run concurrently; bounded queue limits memory use.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, row in enumerate(rows[done:], done + 1):
            io_start = time.monotonic()
            source, target, _ = load_pair(row, cfg)
            valid = source.validity
            x, y = source.spatial_memory[valid], target.spatial_memory[valid]
            io_seconds += time.monotonic() - io_start
            pending.append((index, row["expected_records"], pool.submit(_calculate, x, y)))
            if len(pending) >= 2 * workers:
                consume()
        while pending:
            consume()
    if stats.n != sum(r["expected_records"] for r in rows) * 4096:
        raise ValueError("full observation mismatch")
    return stats, dict(wall_seconds=elapsed + time.monotonic() - start,
                      io_seconds=io_seconds, worker_seconds=worker_seconds)


def verify_embedded_stats(expanded, original, prior_joint):
    from linear_context import expanded_spatial
    # Center position and center+mean must recover both previous experiments.
    checks = {}
    for name, ids, ref in (("center", torch.arange(256, 320), original),
                           ("center_mean", torch.cat((torch.arange(256, 320), torch.arange(576, 640))),
                            expanded_spatial(original, prior_joint, 256, "mean"))):
        actual = subset(expanded, ids, torch.arange(64))
        if actual.n != ref.n:
            raise ValueError("original observation mismatch")
        errors = {}
        for key in ("mx", "my", "xx", "xy", "yy"):
            a, b = getattr(actual, key), getattr(ref, key)
            relative = float(torch.linalg.vector_norm(a - b) / max(float(torch.linalg.vector_norm(b)), 1.))
            if relative > 1e-10:
                raise ValueError(f"original {name} {key} mismatch: {relative}")
            errors[key] = relative
        checks[name] = errors
    return checks


def validate_real_pair(cfg, rows, models):
    row = next(r for r in rows if r["split"] == "development")
    source, target, _ = load_pair(row, cfg)
    valid = source.validity
    count = min(2, int(valid.sum()))
    x, y = source.spatial_memory[valid][:count].double(), target.spatial_memory[valid][:count].double()
    all_stats = spatial_moments(x, y)
    checks = {}
    for name, model in models.items():
        d = model.weight.shape[0]
        rows_x = explicit_rows(x, include_mean=(d == 640))
        prediction = predict(x, model)
        expected = model(rows_x).reshape(count, 64, 64, 64).permute(0, 3, 1, 2)
        torch.testing.assert_close(prediction, expected, atol=1e-9, rtol=1e-9)
        sample = subset(all_stats, torch.arange(d), torch.arange(64))
        direct_mse = float((prediction - y).square().mean())
        stats_mse = metrics(sample, model, sample.rms2())["mse"]
        if abs(direct_mse - stats_mse) > 1e-9:
            raise ValueError("real convolution MSE mismatch")
        fp32_model = Affine(model.weight.float(), model.bias.float(), {})
        fp32_output = predict(x.float(), fp32_model).double()
        checks[name] = dict(pair_sha256=row["sha256"], records=count,
                           fp64_direct_mse=direct_mse, fp64_statistics_mse=stats_mse,
                           fp32_output_vs_fp64_mse=float((fp32_output - prediction).square().mean()),
                           sample_only=True)
    return checks


def write_report(destination, report):
    lines = ["# 3×3 선형 변환 비교", "", f"작성: {datetime.now().astimezone().isoformat(timespec='seconds')}", "",
        "기존 LVOS·MOSE 전체 선택 manifest를 그대로 사용했다. 모든 유효 record occurrence와 64×64 위치를 사용했다. "
        "두 데이터셋은 별도 mapper이며, 포인터는 기존 선택 Ridge를 유지한다. 새 비교는 공간 메모리에 대한 3×3과 3×3+전체 평균이다.", "",
        "## 전체 development FP64 MSE", "",
        "| 방법 | LVOS MSE | MOSE MSE | 공간 계수 |", "|---|---:|---:|---:|"]
    for label, name, count in (("기존 affine", "original_affine", 4160),
                               ("기존 affine+전체 평균", "original_plus_mean", 8256),
                               ("3×3", "conv3", 36928), ("3×3+전체 평균", "conv3_mean", 41024)):
        values = [report["results"][d][name]["development_mse"] for d in ("lvos", "mose")]
        lines.append(f"| {label} | {values[0]:.9f} | {values[1]:.9f} | {count:,} |")
    lines += ["", "| 데이터 | 후보 | 기존 affine 대비 MSE 감소 | 기존 affine+평균 대비 MSE 감소 | alpha |",
              "|---|---|---:|---:|---:|"]
    for dataset, results in report["results"].items():
        for name in ("conv3", "conv3_mean"):
            r = results[name]
            lines.append(f"| {dataset.upper()} | {name} | {r['improvement_over_original_pct']:.4f}% | {r['improvement_over_mean_pct']:.4f}% | {r['alpha']:g} |")
    lines += ["", "감소율은 해당 기존 모델의 남은 MSE를 분모로 한다. Direct Copy 대비 감소율이나 J&F point가 아니다. "
              "기존 실행의 FP64 값과 비교하며, BF16 handoff 결과와 섞지 않는다.", "",
              "## 고정 설정", "",
              "- 식: `sum(offset in 3×3) M[h+dy,w+dx] @ W[offset] + b`. 평균 추가 모델은 `mean(M) @ B`를 더한다.",
              "- 0 padding, stride 1, dilation 1, 64→64 channels. 테두리를 포함한 모든 출력 위치를 사용한다. 평균은 padding 전 64×64 source에서 계산한다.",
              "- 고정된 평균·곱·합만 사용한다. 활성화 함수, 입력별 gating, SAM2 가중치 변경은 없다.",
              "- 회귀 입력은 각각 576, 640차원이다. 기존 포인터를 포함한 전체 계수는 각각 102,720개와 106,816개다.",
              "- Fit 중심화, FP64 충분통계·solve, bias 복원, `lambda=alpha*trace(G)/d`. Alpha 후보는 0, 1e-8, 1e-6, 1e-4, 1e-2, 0.1, 1이다.",
              "- 각 후보의 alpha는 development MSE로 선택한다. 상대 동률 1e-8이면 작은 alpha를 선택한다. Development는 fit에 합치지 않는다.",
              "- Gram을 같은 lag의 교차곱과 정확한 테두리 보정으로 계산한다. 공간 위치 샘플링이나 근사 공분산은 사용하지 않는다.", "",
              "## 관측 수", "", "| 데이터 | Split | 영상 | Pairs | Records | 공간 관측 |",
              "|---|---|---:|---:|---:|---:|"]
    for dataset, splits in report["counts"].items():
        for split, counts in splits.items():
            lines.append(f"| {dataset.upper()} | {split} | {counts['videos']:,} | {counts['pairs']:,} | {counts['records']:,} | {counts['records'] * 4096:,} |")
    lines += ["", "## 검증과 한계", "",
              "- 원본 통계·이전 결과·코드 hash와 pair SHA·metadata·validity를 검사했다. Fit/development 영상 분리를 유지했다.",
              "- 새 충분통계에서 center와 center+mean을 꺼내 이전 두 실험의 평균·공분산·교차곱·target 분산과 비교했다.",
              "- 작은 명시적 행렬과의 충분통계 일치, 테두리 처리, streaming solve, convolution export를 수치 테스트로 확인했다.",
              "- 데이터셋별 실제 development pair의 유효 record 2개에서 convolution 출력과 명시적 행렬 결과 및 MSE를 비교했다. FP32 출력 오차도 이 소표본에서 확인했다.",
              "- 전체 결과는 FP64 충분통계의 분석적 MSE다. 전체 FP32/BF16 출력 평가와 실제 SAM2 주입·VOS 추론은 하지 않았다.",
              "- Development는 반복된 연구 선택에 사용했다. 독립 test 개선이나 통계적 유의성은 주장하지 않는다.",
              "- 기존 pair의 역사적 모델 checkpoint hash 불명, 독립 rollout 이력 차이 가능성, MOSE 선택 manifest 범위라는 기존 한계가 유지된다.", "",
              "## 계산 비용", "", "| 데이터·Split | 경과 초 | 읽기·검증 초 |", "|---|---:|---:|"]
    for key, cost in report["costs"].items():
        lines.append(f"| {key} | {cost['wall_seconds']:.2f} | {cost['io_seconds']:.2f} |")
    lines += ["", f"CPU worker {report['workers']}개, 각 Torch thread 1개. 충분통계 경과 시간 합계 {sum(v['wall_seconds'] for v in report['costs'].values()) / 60:.2f}분. "
              f"Process peak RSS {report['peak_memory_bytes'] / 2**20:.1f} MiB. 두 후보는 통계를 공유한다. 온라인 지연 시간은 측정하지 않았다.", "",
              "## 산출물", "", "- [전체 결과와 alpha 후보](results.json)",
              "- FP32 convolution·평균·포인터 계수: `models_fp32.pt`. FP64 해: `solutions_fp64.pt`.",
              "- 충분통계와 재개 지점: `stats/`. 고정 조건과 hash: `plan.json`.",
              "- 실행·재개: 프로젝트 상위에서 다음 명령을 사용한다.", "", "```sh",
              "sam2/.venv/bin/python linear-transfer/experiments/linear_spatial.py --source linear-transfer/runs/closed-form-full-20261026 --context linear-transfer/runs/linear-context-20261026 --output linear-transfer/runs/linear-spatial-20261027 --workers 4",
              "```", ""]
    (destination / "REPORT.md").write_text("\n".join(lines))


def run(source, context, destination, workers):
    destination.mkdir(parents=True, exist_ok=True)
    lock = (destination / "run.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    code_files = [Path(__file__), Path(__file__).with_name("linear_refinement.py"),
                  Path(__file__).with_name("linear_context.py"),
                  ROOT / "src/linear_transfer/regression.py", ROOT / "src/linear_transfer/data.py",
                  ROOT / "src/linear_transfer/common.py"]
    frozen_files = [context / "results.json"]
    for dataset in ("lvos", "mose"):
        fit_dir = source / f"{dataset}-fit"
        frozen_files.extend([fit_dir / "protocol.json", fit_dir / "data_manifest.json",
                             fit_dir / "selection/solutions_fp64.pt"])
        frozen_files.extend(fit_dir / "stats" / f"{s}.pt" for s in ("fit", "development"))
        frozen_files.extend(context / "stats" / f"{dataset}-{s}.pt" for s in ("fit", "development"))
    plan = dict(source=str(source), context=str(context), workers=workers, padding="zeros",
                alphas=ALPHAS, spatial_positions="all_4096", occurrences="preserved",
                code_sha256={str(p.resolve()): sha(p) for p in code_files},
                input_sha256={str(p.resolve()): sha(p) for p in frozen_files},
                environment=environment(), offsets=OFFSETS)
    # JSON normalization ensures tuple/list round trips have identical identities.
    plan = json.loads(json.dumps(plan))
    if (destination / "plan.json").exists():
        if json.loads((destination / "plan.json").read_text()) != plan:
            raise ValueError("fixed plan changed; use a new output directory")
    else:
        write_json(destination / "plan.json", plan)
    if (destination / "results.json").exists():
        previous = json.loads((destination / "results.json").read_text())
        if previous["status"] == "complete":
            for path, expected in previous["artifact_sha256"].items():
                if sha(destination / path) != expected:
                    raise ValueError("completed artifact changed")
            print("already complete; no data reread", flush=True)
            return
    context_results = json.loads((context / "results.json").read_text())
    if context_results["status"] != "complete":
        raise ValueError("prior context experiment is incomplete")
    for path, expected in {**context_results["code_sha256"], **context_results["input_sha256"]}.items():
        if sha(path) != expected:
            raise ValueError("prior context input or implementation changed")
    report = dict(status="running", scope="full_selected_manifest", selection="exploratory_development",
                  workers=workers, counts={}, results={}, costs={}, audits={},
                  actual_vos=False, full_fp32_bf16_output_evaluation=False)
    all_fp64, all_fp32 = {}, {}
    for dataset in ("lvos", "mose"):
        fixed, baselines, _ = read_frozen_run(source, dataset)
        fit_dir = source / f"{dataset}-fit"
        protocol = json.loads((fit_dir / "protocol.json").read_text())
        cfg = protocol["config"]
        for path, expected in protocol["code_hashes"].items():
            if sha(path) != expected:
                raise ValueError("original code changed")
        catalog = json.loads((fit_dir / "data_manifest.json").read_text())
        videos = {s: {r["video_id"] for r in catalog["rows"] if r["split"] == s} for s in ("fit", "development")}
        if videos["fit"] & videos["development"]:
            raise ValueError("video split overlap")
        report["counts"][dataset] = catalog["counts"]
        stats, checks = {}, {}
        for split in ("fit", "development"):
            rows = [r for r in catalog["rows"] if r["split"] == split]
            identity = digest(dict(plan=plan, dataset=dataset, split=split, fingerprint=catalog["fingerprint"]))
            path = destination / "stats" / f"{dataset}-{split}.pt"
            stats[split], cost = accumulate(rows, cfg, path, identity, workers)
            report["costs"][f"{dataset}-{split}"] = cost
            prior = Moments.from_payload(torch.load(context / "stats" / f"{dataset}-{split}.pt",
                                                   map_location="cpu", weights_only=True)["moments"])
            checks[split] = verify_embedded_stats(stats[split], fixed[split]["spatial"], prior)
            write_json(destination / "results.json", report)
        base_model = Affine(**baselines["spatial"], diagnostics={})
        bm = metrics(fixed["development"]["spatial"], base_model, fixed["fit"]["spatial"].rms2())["mse"]
        mean_mse = context_results["results"][dataset]["spatial_plus_mean"]["selected"]["development_mse"]
        results = {"original_affine": dict(development_mse=bm), "original_plus_mean": dict(development_mse=mean_mse)}
        models = {}
        all_fp64[dataset], all_fp32[dataset] = {}, {}
        for name, dim in (("conv3", 576), ("conv3_mean", 640)):
            fit, dev = [subset(stats[s], torch.arange(dim), torch.arange(64)) for s in ("fit", "development")]
            candidates = [(score(fit, dev, model, name), model) for model in (solve(fit, a) for a in ALPHAS)]
            row, model = choose(candidates)
            models[name] = model
            exported = Affine(model.weight.float().double(), model.bias.float().double(), {})
            results[name] = dict(row, candidates=[r for r, _ in candidates],
                improvement_over_original_pct=100 * (1 - row["development_mse"] / bm),
                improvement_over_mean_pct=100 * (1 - row["development_mse"] / mean_mse),
                fp32_coefficients_fp64_arithmetic_mse=metrics(dev, exported, fit.rms2())["mse"])
            all_fp64[dataset][name] = dict(weight=model.weight, bias=model.bias, alpha=row["alpha"])
            kernel, mean_weight, bias = maps_to_kernels(model)
            all_fp32[dataset][name] = dict(weight=model.weight.float(), bias=bias.float(),
                conv2d_weight=kernel.float(), mean_weight=mean_weight.float(), alpha=row["alpha"],
                pointer_weight=baselines["pointer"]["weight"].float(),
                pointer_bias=baselines["pointer"]["bias"].float(), optimizer_steps=0,
                fit_method="closed_form_ols" if row["alpha"] == 0 else "closed_form_ridge")
            print(dataset, name, "MSE", row["development_mse"], "improvement", results[name]["improvement_over_original_pct"], flush=True)
        report["results"][dataset] = results
        report["audits"][dataset] = dict(embedded_statistics=checks,
            real_pair=validate_real_pair(cfg, catalog["rows"], models), video_disjoint=True)
        save_torch(destination / "solutions_fp64.pt", all_fp64)
        save_torch(destination / "models_fp32.pt", dict(schema="linear_transfer.spatial_affine.v1", datasets=all_fp32,
                   padding="zeros", offsets=OFFSETS, stride=1, dilation=1,
                   mean_policy="source_grid_before_padding", orientation="row_vectors: y=x@W+b"))
        write_json(destination / "results.json", report)
    for path, expected in {**plan["code_sha256"], **plan["input_sha256"]}.items():
        if sha(path) != expected:
            raise ValueError("frozen input/code changed during execution")
    report.update(peak_memory_bytes=peak_memory_bytes())
    write_report(destination, report)
    paths = [destination / n for n in ("REPORT.md", "solutions_fp64.pt", "models_fp32.pt")]
    paths.extend(sorted((destination / "stats").glob("*.pt")))
    report.update(status="complete", completed_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                  artifact_sha256={str(p.relative_to(destination)): sha(p) for p in paths})
    write_json(destination / "results.json", report)
    print("complete", destination, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--context", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.source.resolve(), args.context.resolve(), args.output.resolve(), args.workers)
