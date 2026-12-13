"""Real SAM2 continuation evaluation for fixed closed-form mappers.

CPU uses FP32 SAM2 computation, BF16 stored spatial memory and FP32 pointers.
CUDA uses the original BF16 autocast predictor contract. Never mixes devices in
one report. A lazy frame bank prohibits any pre-switch RGB access after handoff.
"""
import argparse
from collections import OrderedDict
import contextlib
import copy
import fcntl
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "sam2", ROOT / "vos-memory-translator-nonlinear/src",
             ROOT / "linear-transfer/src", ROOT / "vos-memory-system/test10"):
    sys.path.insert(0, str(path))
from linear_transfer.common import sha, digest, write_json, environment, peak_memory_bytes
from vos_memory_inspector.sam2_state import canonicalize_sam2_inference_state, inject_sam2_canonical_state
from vos_memory_inspector.vos_metrics import evaluate_case, load_official_metrics, region_jaccard
from vos_memory_inspector.upstream import verify_sam2_checkout
from state_pairs import active_state

METHODS = ["small_only", "base_native", "direct", "affine", "affine_mean", "conv3", "conv3_mean"]
MASK_METHODS = METHODS[2:]


def tensor_digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def snapshot_digest(state):
    return digest({name: tensor_digest(getattr(state, name)) for name in (
        "spatial_memory", "object_pointer", "presence_logits", "frame_indices", "slot_order", "validity", "is_conditioning")})


class FrameBank:
    def __init__(self, paths, image_size, device, allowed_start=0):
        self.paths, self.image_size, self.device = paths, image_size, device
        self.allowed_start, self.accessed = allowed_start, []
        self.last, self.value = None, None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        index = int(index)
        if not self.allowed_start <= index < len(self.paths):
            raise RuntimeError(f"past RGB access prohibited: {index} < {self.allowed_start}")
        self.accessed.append(index)
        if self.last != index:
            from sam2.utils.misc import _load_img_as_tensor
            image, _, _ = _load_img_as_tensor(str(self.paths[index]), self.image_size)
            image = image.float()
            image -= torch.tensor([.485, .456, .406])[:, None, None]
            image /= torch.tensor([.229, .224, .225])[:, None, None]
            self.value, self.last = image.to(self.device), index
        return self.value


def fresh_state(predictor, frames, height, width):
    # Same pinned predictor state schema, with zero warmup and guarded lazy RGB.
    device = predictor.device
    return dict(images=frames, num_frames=len(frames), offload_video_to_cpu=False,
        offload_state_to_cpu=True, video_height=height, video_width=width,
        device=device, storage_device=torch.device("cpu"), point_inputs_per_obj={},
        mask_inputs_per_obj={}, cached_features={}, constants={},
        obj_id_to_idx=OrderedDict(), obj_idx_to_id=OrderedDict(), obj_ids=[],
        output_dict_per_obj={}, temp_output_dict_per_obj={}, frames_tracked_per_obj={})


class Counter:
    def __init__(self, predictor):
        self.predictor, self.frames, self.current = predictor, [], None

    def __enter__(self):
        self.old_feature = self.predictor._get_image_feature
        self.old_forward = self.predictor.forward_image
        def feature(inference_state, frame_idx, batch_size):
            self.current = int(frame_idx)
            return self.old_feature(inference_state, frame_idx, batch_size)
        def forward(image):
            self.frames.append(self.current)
            return self.old_forward(image)
        self.predictor._get_image_feature, self.predictor.forward_image = feature, forward
        return self

    def __exit__(self, *args):
        self.predictor._get_image_feature = self.old_feature
        self.predictor.forward_image = self.old_forward


class Mapper:
    def __init__(self, name, weights, pointer):
        self.name, self.weights, self.pointer = name, weights, pointer

    def translate(self, source):
        result = copy.deepcopy(source)
        valid = source.validity
        if self.name != "direct":
            x = source.spatial_memory[valid].float()
            w, b = self.weights["weight"].to(x), self.weights["bias"].to(x)
            if self.name.startswith("conv3"):
                kernel = w[:576].reshape(3, 3, 64, 64).permute(3, 2, 0, 1).contiguous()
                out = F.conv2d(x, kernel, b, padding=1)
                if len(w) == 640:
                    out += (x.mean((-1, -2)) @ w[576:])[:, :, None, None]
            else:
                out = F.conv2d(x, w[:64].T[:, :, None, None], b)
                if len(w) == 128:
                    out += (x.mean((-1, -2)) @ w[64:])[:, :, None, None]
            result.spatial_memory[valid] = out.to(source.spatial_memory.dtype)
            pw, pb = self.pointer
            p = source.object_pointer[valid].float()
            result.object_pointer[valid] = (p @ pw.to(p) + pb.to(p)).to(source.object_pointer.dtype)
        result.positional_information = {"policy": "regenerate_at_target"}
        return result.validate()


def load_mappers(dataset):
    base = ROOT / f"linear-transfer/runs/closed-form-full-20261026/{dataset}-fit/selection/mapper/ridge.pt"
    mean = ROOT / "linear-transfer/runs/linear-context-20261026/exploratory_context_fp32.pt"
    conv = ROOT / "linear-transfer/runs/linear-spatial-20261027/models_fp32.pt"
    b = torch.load(base, weights_only=True, map_location="cpu")["state_dict"]
    pointer = (b["pointer.weight"].T.contiguous(), b["pointer.bias"])
    context = torch.load(mean, weights_only=True, map_location="cpu")["datasets"][dataset]["spatial_plus_mean"]
    convolutions = torch.load(conv, weights_only=True, map_location="cpu")["datasets"][dataset]
    models = {"direct": Mapper("direct", None, None),
              "affine": Mapper("affine", dict(weight=b["feature.weight"].T.contiguous(), bias=b["feature.bias"]), pointer),
              "affine_mean": Mapper("affine_mean", context, pointer)}
    for name in ("conv3", "conv3_mean"):
        if not torch.equal(convolutions[name]["pointer_weight"], pointer[0]):
            raise ValueError("pointer contract differs across spatial variants")
        models[name] = Mapper(name, convolutions[name], pointer)
    return models, [base, mean, conv]


def logits_mask(logits):
    array = logits[0, 0].detach().float().cpu().numpy().copy()
    if not np.isfinite(array).all():
        raise ValueError("nonfinite SAM2 logits")
    return array, array > 0


def summarize(predictions, annotations, voids, switch, native=None):
    report = evaluate_case(predictions, annotations, voids=voids, switch_frame=switch,
                           checkpoints=tuple(range(1, 11)) + (30,))
    for name, frames in (("first30", range(switch + 1, min(max(predictions), switch + 30) + 1)),
                         ("last10", range(max(switch + 1, max(predictions) - 9), max(predictions) + 1))):
        selected = [r for r in report["frames"] if r["frame"] in frames and r["annotated"]]
        report[name] = dict(frames=len(selected), J_and_F=float(np.mean([r["J_and_F"] for r in selected])) if selected else None)
    report["native_prediction_mask_iou"] = None if native is None else float(np.mean(
        [region_jaccard(native[p], mask) for p, mask in predictions.items()]))
    # Missing annotations remain unknown, and never become an absent observation.
    visible = {r["frame"]: r for r in report["frames"] if r["annotated"] and r["gt_present"]}
    events = report["reappearance"]["events"]
    for event in events:
        start = event.get("reappearance_frame")
        if start is not None:
            initial = [visible[p]["J_and_F"] for p in range(start, start + 3) if p in visible]
            event["first3_visible_J_and_F"] = float(np.mean(initial)) if initial else None
    return report


def progress(output, case, phase, frame=None):
    write_json(output / "progress.json", dict(case=case, phase=phase, frame=frame, unix_time=time.time()))
    if frame is None or frame % 20 == 0:
        print(case, phase, frame, flush=True)


def run_case(case, predictors, mappers, output, device):
    case_out = output / "cases" / case["video_id"]
    case_out.mkdir(parents=True, exist_ok=True)
    paths = [Path(p) for p in case["images"]]
    switch, end = case["switch"], len(paths) - 1
    with Image.open(paths[0]) as im:
        width, height = im.size
    annotation_paths = [None if p is None else Path(p) for p in case["annotations"]]
    labels = {}
    for i, p in enumerate(annotation_paths):
        if p is not None:
            with Image.open(p) as image:
                labels[i] = np.array(image)
    obj = case["object_id"]
    prompt = labels[0] == obj
    if not prompt.any():
        raise ValueError("object absent from first prompt")
    annotations = {i: a == obj for i, a in labels.items()}
    voids = {i: a == 255 for i, a in labels.items()}
    reports, native_masks, snapshots, runtimes = {}, {}, {}, {}
    autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else contextlib.nullcontext()
    for name, predictor in (("small_only", predictors["small"]), ("base_native", predictors["base"])):
        progress(output, case["video_id"], name)
        frames = FrameBank(paths, predictor.image_size, device)
        state = fresh_state(predictor, frames, height, width)
        masks = {}
        start = time.monotonic()
        logdir = case_out / "native_logits"
        if name == "base_native":
            logdir.mkdir(exist_ok=True)
        with Counter(predictor) as counter, torch.inference_mode(), autocast():
            predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=prompt)
            for pos, ids, logits in predictor.propagate_in_video(state, start_frame_idx=0, max_frame_num_to_track=end):
                pos = int(pos)
                if pos == switch:
                    snapshots[name] = active_state(canonicalize_sam2_inference_state(state, switch_frame=switch, strict=True),
                        num_maskmem=predictor.num_maskmem, max_obj_ptrs=predictor.max_obj_ptrs_in_encoder)
                if pos > switch:
                    array, masks[pos] = logits_mask(logits)
                    if name == "base_native":
                        np.save(logdir / f"{pos:06d}.npy", array)
                progress(output, case["video_id"], name, pos)
            if counter.frames != list(range(end + 1)):
                raise RuntimeError("native backbone timeline differs")
        if set(masks) != set(range(switch + 1, end + 1)):
            raise RuntimeError("native prediction coverage differs")
        reports[name] = summarize(masks, annotations, voids, switch)
        runtimes[name] = dict(seconds=time.monotonic() - start, backbone_frames=counter.frames)
        if name == "base_native":
            native_masks = masks
        del state, frames
        gc.collect()
    source, native = snapshots["small_only"], snapshots["base_native"]
    source_hash = snapshot_digest(source)
    if source.spatial_memory.dtype != torch.bfloat16 or source.object_pointer.dtype != torch.float32:
        raise ValueError("runtime handoff dtype differs from fit contract")
    state_metrics = {}
    # Gate is a full-logit equality comparison with true uninterrupted Base+.
    for name in ("self_injection", *MASK_METHODS):
        progress(output, case["video_id"], name)
        start = time.monotonic()
        original = native if name == "self_injection" else source
        translated = copy.deepcopy(original) if name == "self_injection" else mappers[name].translate(original)
        translated.positional_information = {"policy": "regenerate_at_target"}
        if name != "self_injection":
            if not torch.equal(source.frame_indices, native.frame_indices) or not torch.equal(source.validity, native.validity):
                raise ValueError("paired fresh native state record correspondence differs")
            valid = source.validity
            state_metrics[name] = {head: float((getattr(translated, field)[valid].double() - getattr(native, field)[valid].double()).square().mean())
                for head, field in (("spatial", "spatial_memory"), ("pointer", "object_pointer"))}
        frames = FrameBank(paths, predictors["base"].image_size, device, allowed_start=switch + 1)
        state = fresh_state(predictors["base"], frames, height, width)
        masks, max_error = {}, 0.
        with Counter(predictors["base"]) as counter, torch.inference_mode(), autocast():
            inject_sam2_canonical_state(translated, predictor=predictors["base"], inference_state=state)
            if counter.frames or frames.accessed:
                raise RuntimeError("injection touched RGB/backbone")
            for pos, ids, logits in predictors["base"].propagate_in_video(state, start_frame_idx=switch + 1,
                                                        max_frame_num_to_track=end - switch - 1):
                pos = int(pos)
                array, masks[pos] = logits_mask(logits)
                if name == "self_injection":
                    ref = np.load(case_out / "native_logits" / f"{pos:06d}.npy")
                    max_error = max(max_error, float(np.max(np.abs(array - ref))))
                    if not np.array_equal(array, ref):
                        raise RuntimeError(f"full-logit self-injection failed at {pos}: error={max_error}")
                else:
                    directory = case_out / "predictions" / name
                    directory.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(masks[pos].astype(np.uint8) * 255).save(directory / f"{paths[pos].stem}.png")
                progress(output, case["video_id"], name, pos)
        if counter.frames != list(range(switch + 1, end + 1)) or set(masks) != set(range(switch + 1, end + 1)):
            raise RuntimeError("continuation backbone/prediction timeline differs")
        if snapshot_digest(source) != source_hash:
            raise RuntimeError("source snapshot mutated across methods")
        runtimes[name] = dict(seconds=time.monotonic() - start, backbone_frames=counter.frames,
            rgb_accesses=frames.accessed, past_backbone_calls=0, past_rgb_accesses=0,
            independent_source_clone=True, max_logit_error=max_error if name == "self_injection" else None)
        if name == "self_injection":
            reports[name] = dict(gate_passed=True, full_logits_exact=True, max_logit_error=max_error)
        else:
            reports[name] = summarize(masks, annotations, voids, switch, native=native_masks)
        del state, translated, frames
        gc.collect()
    result = dict(status="complete", case=case, reports=reports, runtimes=runtimes,
        fresh_state_reconstruction_mse=state_metrics, source_snapshot_unchanged=True,
        self_injection_passed=True, peak_memory_bytes=peak_memory_bytes())
    write_json(case_out / "result.json", result)
    return result


def make_cases(data, videos, limit, dataset):
    cases = []
    for video in videos:
        images = sorted((data / "JPEGImages" / video).glob("*.jpg"), key=lambda p: int(p.stem))
        if limit is not None:
            images = images[:limit]
        if len(images) < 4:
            raise ValueError("insufficient prefix/suffix; switch is never adjusted")
        annotations = [data / "Annotations" / video / f"{p.stem}.png" for p in images]
        with Image.open(annotations[0]) as image:
            objects = sorted(set(np.unique(np.array(image)).tolist()) - {0, 255})
        if not objects:
            raise ValueError("no first-frame foreground object")
        cases.append(dict(dataset=dataset, video_id=video, object_id=objects[0],
            object_policy="smallest label present in first annotation; one object per video pilot",
            images=[str(p.resolve()) for p in images],
            annotations=[str(p.resolve()) if p.exists() else None for p in annotations],
            switch=len(images) // 2, switch_convention="last source frame; target starts switch+1",
            full_provided_video=(limit is None)))
    return cases


def aggregate(results, output, cohort):
    rows = {}
    for name in METHODS:
        values = [r["reports"][name]["post_switch"]["J_and_F"] * 100 for r in results]
        visible_values = [r["reports"][name]["gt_visible"]["J_and_F"] * 100 for r in results
                          if r["reports"][name]["gt_visible"]["J_and_F"] is not None]
        rows[name] = dict(videos=len(values), J_and_F_points=float(np.mean(values)),
                         gt_visible_J_and_F_points=float(np.mean(visible_values)) if visible_values else None)
    intervals = {}
    rng = np.random.default_rng(7)
    for name in MASK_METHODS:
        differences = np.array([(r["reports"][name]["post_switch"]["J_and_F"] - r["reports"]["affine"]["post_switch"]["J_and_F"]) * 100 for r in results])
        samples = differences[rng.integers(0, len(results), size=(5000, len(results)))].mean(1)
        intervals[name] = dict(delta_vs_affine_points=float(differences.mean()),
            paired_video_bootstrap_95_CI=np.quantile(samples, [.025, .975]).tolist(),
            note="exploratory pilot interval; only two selected videos, no noninferiority claim")
    summary = dict(status="complete", cohort=cohort, scope="pilot; not official benchmark or two-domain confirmation",
        expected_cases=len(results), completed_cases=len(results), failures=0, completion_rate=1.,
        methods=rows, comparisons=intervals, actual_sam2_injection=True,
        metric="video-equal post-switch annotated suffix J&F", cases=[r["case"]["video_id"] for r in results])
    write_json(output / "summary.json", summary)
    lines = ["# 실제 SAM2 주입 및 VOS pilot", "", f"집합: {cohort}. 전체 suffix의 annotated frame에서 영상 균등 평균을 계산했다.", "",
        "| 방법 | J&F point | GT-visible J&F point |", "|---|---:|---:|"]
    for name, row in rows.items():
        visible = row['gt_visible_J_and_F_points']
        lines.append(f"| {name} | {row['J_and_F_points']:.4f} | {visible:.4f} |" if visible is not None else
                     f"| {name} | {row['J_and_F_points']:.4f} | NA |")
    lines += ["", "## 범위와 검증", "", f"- 완료 {len(results)}/{len(results)} videos; 실패 0.",
        "- Small은 0..s, Base+는 s+1..끝. s=floor(N/2)이며 첫 프레임 GT mask만 입력했다.",
        "- Base+-native는 처음부터 끝까지 실행했다. Self-injection은 전체 suffix의 full logits가 native와 정확히 일치해야 통과한다.",
        "- 전달 경로는 과거 RGB 접근을 금지하는 loader와 backbone frame counter로 검사했다. 각 방법은 독립 source snapshot 복제로 시작했다.",
        "- CPU 결과는 predictor FP32 계산, 공간 handoff BF16, 포인터 FP32다. GPU BF16 inference와 같은 실행 환경으로 취급하지 않는다.",
        "- 로컬 CPU 환경에는 SAM2 CUDA extension이 없어 upstream의 hole-filling 후처리가 자동으로 생략됐다. 모든 방법에 같은 조건을 사용했다. GPU 원래 실행과의 재현성은 별도로 확인해야 한다.",
        "- 모델 계수는 기존 fit/development 선택 결과로 고정했다. 새 GT를 이용한 재적합·후보 선택은 하지 않았다.",
        "- 독립성은 calibration 영상과 확인 가능한 과거 결과의 video ID 제외에 근거한다. 과거 기록의 완전성은 보장할 수 없다.",
        "- 짧은 영상 2개·각 첫 객체 1개의 pilot이다. 독립 test 전체 일반화, 통계적 유의성, 비열등성이나 MOSE 성능을 주장하지 않는다.",
        "- per-case result.json에 visible/absent, reappearance, +1..+10/+30, first30/last10, native mask IoU, 관측 수를 저장했다.",
        "- Fresh Small/Base+ state의 복원 MSE도 case별로 저장했다. 이것은 J&F와 다른 지표다.",
        "- plan.json에 데이터·계수·실제 checkpoint·코드 hash와 환경이 있다. 모델을 만들 때 사용한 과거 SAM checkpoint hash는 여전히 확인되지 않았다.", ""]
    (output / "REPORT.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", choices=["integration_smoke", "independent_short_video_pilot"], required=True)
    parser.add_argument("--dataset", choices=["LVOSv2", "DAVIS2017"], default="LVOSv2")
    parser.add_argument("--limit-frames", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.cohort.startswith("independent") and args.limit_frames is not None:
        parser.error("independent pilot must use the full provided videos")
    torch.set_num_threads(4)
    torch.manual_seed(7)
    np.random.seed(7)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "run.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cases = make_cases(args.data_root.resolve(), args.videos, args.limit_frames, args.dataset)
    sam_commit = verify_sam2_checkout(ROOT / "sam2")
    mappers, mapper_paths = load_mappers("lvos")
    metrics, reason = load_official_metrics()
    if metrics is None:
        raise RuntimeError(reason)
    if args.cohort.startswith("independent"):
        selection = json.loads((args.data_root.parent / "independent_selection.json").read_text())
        if selection["video_ids"] != args.videos:
            raise ValueError("independent selection differs")
        downloaded = json.loads((args.data_root / "download_manifest.json").read_text())
        if downloaded["status"] != "complete":
            raise ValueError("independent download incomplete")
        for entry in downloaded["files"]:
            path = args.data_root / entry["path"]
            if path.stat().st_size != entry["bytes"] or sha(path) != entry["sha256"]:
                raise ValueError("independent download checksum mismatch")
        for case in cases:
            if len(case["images"]) != selection["expected_frames"][case["video_id"]]:
                raise ValueError("full independent video coverage differs")
        for ds in ("lvos", "mose"):
            fit = json.loads((ROOT / f"linear-transfer/runs/closed-form-full-20261026/{ds}-fit/data_manifest.json").read_text())
            if set(args.videos) & {r["video_id"] for r in fit["rows"]}:
                raise ValueError("calibration video overlap")
    checkpoints = {name: ROOT / f"sam2/checkpoints/sam2.1_hiera_{suffix}.pt" for name, suffix in (("small", "small"), ("base", "base_plus"))}
    files = mapper_paths + list(checkpoints.values()) + [Path(__file__), ROOT / "vos-memory-translator-nonlinear/src/vos_memory_inspector/sam2_state.py",
        ROOT / "vos-memory-translator-nonlinear/src/vos_memory_inspector/state_schema.py", ROOT / "vos-memory-translator-nonlinear/src/vos_memory_inspector/vos_metrics.py",
        ROOT / "vos-memory-system/test10/state_pairs.py"]
    files += sorted((ROOT / "sam2/sam2").rglob("*.py"))
    if args.cohort.startswith("independent"):
        files += [args.data_root.parent / "independent_selection.json", args.data_root / "download_manifest.json"]
    files += [Path(p) for c in cases for p in (*c["images"], *c["annotations"]) if p is not None]
    plan = dict(cohort=args.cohort, cases=cases, device=args.device, environment=environment(), mapper_fit_dataset="lvos",
        sam2_cuda_extension_available=importlib.util.find_spec("sam2._C") is not None,
        method_names=METHODS, sam2_commit=sam_commit, metrics=metrics.to_dict(),
        input_sha256={str(p.resolve()): sha(p) for p in files})
    plan_path = output / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("evaluation plan changed; use a new output folder")
    write_json(plan_path, plan)
    from sam2.build_sam import build_sam2_video_predictor
    predictors = {name: build_sam2_video_predictor(config, str(checkpoints[name]), device=args.device)
        for name, config in (("small", "configs/sam2.1/sam2.1_hiera_s.yaml"), ("base", "configs/sam2.1/sam2.1_hiera_b+.yaml"))}
    results = []
    for case in cases:
        saved = output / "cases" / case["video_id"] / "result.json"
        if saved.exists():
            result = json.loads(saved.read_text())
            if result["status"] != "complete" or result["case"] != case:
                raise ValueError("cached case contract differs")
        else:
            result = run_case(case, predictors, mappers, output, args.device)
        results.append(result)
    for path, h in plan["input_sha256"].items():
        if sha(path) != h:
            raise ValueError("input changed during inference")
    aggregate(results, output, args.cohort)
    progress(output, "all", "complete")
    print("VOS evaluation complete", output, flush=True)


if __name__ == "__main__":
    main()
