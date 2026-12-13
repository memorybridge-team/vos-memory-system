"""Run the SAM 2.1 state ablation against the original six-direction evaluator."""

import argparse
from itertools import combinations
import json
from pathlib import Path
from time import monotonic

import torch

from jf_eval import Sources, assemble
from sam2.build_sam import build_sam2_video_predictor
from unseen_eval import CHECKPOINTS, Video, continuations, rollout, summarize
from vos_memory_inspector.vos_metrics import load_official_metrics


CASES = {
    "paper-puma": (("vlog", 2), ("half_face_1", 1), ("chair", 1)),
    "full-m3": (
        ("0152_solidify_water_4", 1),
        ("0255_heat_corns_2", 1),
        ("0005_open_cup_7", 1),
    ),
}
DATASETS = {"paper-puma": "pumavos", "full-m3": "m3vos"}
COMPONENTS = {"conditioning_spatial": (0,), "recent_spatial": (1,), "pointer": (2, 3)}


class CaseSources:
    def __init__(self, backend):
        self.backend = backend
        self.device = backend.device
        self.cache = {}

    def resolve(self, name, source, target):
        if name not in self.cache:
            self.cache[name] = self.backend.resolve(name, source, target)
        return self.cache[name]


def interventions(source, target, backend):
    sources = CaseSources(backend)
    for count in range(len(COMPONENTS) + 1):
        for selected in combinations(COMPONENTS, count):
            method = "+".join(selected) or "translator"
            spec = ["tf"] * 4
            for component in selected:
                for index in COMPONENTS[component]:
                    spec[index] = "target"
            yield method, assemble(method, spec, sources, source, target), []
    yield "target_reinjected", target, []


def load_predictor(model, config):
    return build_sam2_video_predictor(
        f"configs/sam2.1/sam2.1_hiera_{config}.yaml",
        str(CHECKPOINTS / f"sam2.1_hiera_{model}.pt"),
        device="cuda",
    )


def check_score(label, observed, reference):
    if observed["n"] != reference["n"] or any(
        abs(observed[key] - reference[key]) > 1e-9 for key in ("J", "F", "JF")
    ):
        raise ValueError(f"{label} reproduction mismatch: {observed} != {reference}")


def run_case(reference, dataset, small, large, sources, metrics):
    started = monotonic()
    name, obj = reference["video"], reference["object"]
    start, end = reference["start"], reference["end"]
    original = reference["switches"]["50"]
    switch = original["switch"]
    video = Video(dataset, name)
    if (obj, start, end) not in video.objects():
        raise ValueError(f"Case boundaries changed for {name}/{obj}")
    source_scores, source_states, _ = rollout(small, video, obj, start, end, {switch}, metrics)
    target_scores, target_states, _ = rollout(large, video, obj, start, end, {switch}, metrics)
    source, target = source_states[switch], target_states[switch]
    for field in ("validity", "frame_indices", "is_conditioning"):
        if not torch.equal(getattr(source, field), getattr(target, field)):
            raise ValueError(f"Mismatched {field} for {name}/{obj}")

    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        variants = list(interventions(source, target, sources))
    scores = continuations(large, video, variants, switch, obj, end, metrics)
    frames = list(range(switch + 1, end + 1))
    scored = {"small": source_scores, "base": target_scores, **scores}
    result = {method: summarize(values, frames) for method, values in scored.items()}
    for label in ("small", "base", "translator"):
        original_label = "transformer" if label == "translator" else label
        check_score(label, result[label], original[original_label])
    if target_scores.keys() & set(frames) != scores["target_reinjected"].keys() or any(
        target_scores[frame] != score for frame, score in scores["target_reinjected"].items()
    ):
        raise ValueError(f"Target reinjection differs from native propagation for {name}/{obj}")
    if any(score["n"] != original["base"]["n"] for score in result.values()):
        raise ValueError(f"Scored-frame counts differ for {name}/{obj}")
    return {
        "dataset": dataset,
        "video": name,
        "object": obj,
        "start": start,
        "end": end,
        "switch": switch,
        "scores": result,
        "scores_first30": {
            method: summarize(values, frames[:30]) for method, values in scored.items()
        },
        "scored_frames": [frame for frame in frames if frame in target_scores and target_scores[frame][2]],
        "per_frame_jf": {
            method: [
                (values[frame][0] + values[frame][1]) / 2
                for frame in frames if frame in target_scores and target_scores[frame][2]
            ]
            for method, values in scored.items()
        },
        "seconds": monotonic() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(0.90)
    device = torch.device("cuda")
    small = load_predictor("small", "s")
    large = load_predictor("large", "l")
    sources = Sources(device)
    metrics, error = load_official_metrics()
    if metrics is None:
        raise RuntimeError(error)

    for cohort, cases in CASES.items():
        for video, obj in cases:
            source_file = args.reference / cohort / "small-to-large" / "cases" / f"{video}_{obj}.json"
            output_file = args.output / f"{cohort}-{video}_{obj}.json"
            if output_file.exists():
                continue
            print(f"Starting {cohort} {video} object {obj}", flush=True)
            row = run_case(json.loads(source_file.read_text()), DATASETS[cohort], small, large, sources, metrics)
            temporary = output_file.with_suffix(".tmp")
            temporary.write_text(json.dumps(row, indent=2) + "\n")
            temporary.replace(output_file)
            values = {name: round(100 * score["JF"], 2) for name, score in row["scores"].items()}
            print(f"{cohort} {video} object {obj}, {row['seconds']:.1f}s {values}", flush=True)


if __name__ == "__main__":
    main()
