"""Bounded reader for existing prepared_handoff_case.v2 caches."""
import importlib
import io
import math
from pathlib import Path
import sys

import torch

from .common import ROOT, digest, read_json, sha, signature

DATASETS = {"lvos": "LVOSv2", "mose": "MOSEv2"}
HEADS = {"spatial": 64, "pointer": 256}


def path_from_root(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def load_config(path):
    cfg = read_json(path)
    required = {"dataset", "data_root", "download_manifest", "translator_repo", "test10_dir",
                "alphas", "rank_rtol", "chunk_rows", "threads", "checkpoint_pairs"}
    if not required <= cfg.keys():
        raise ValueError(f"missing config fields: {sorted(required - cfg.keys())}")
    if cfg["dataset"] not in DATASETS:
        raise ValueError("dataset must be lvos or mose")
    for name in ("chunk_rows", "threads", "checkpoint_pairs"):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    alphas = cfg["alphas"]
    if not alphas or 0 not in alphas or any(not math.isfinite(a) or a < 0 for a in alphas):
        raise ValueError("alphas must include OLS (0) and be finite/nonnegative")
    if len(set(alphas)) != len(alphas) or not 0 < cfg["rank_rtol"] < 1:
        raise ValueError("duplicate alphas or invalid rank_rtol")
    for key in ("data_root", "download_manifest", "translator_repo", "test10_dir", "index"):
        if cfg.get(key):
            cfg[key] = str(path_from_root(cfg[key]))
    return cfg


def external(cfg):
    paths = [Path(cfg["translator_repo"]) / "src", Path(cfg["test10_dir"])]
    for path in paths:
        if not path.is_dir():
            raise ValueError(f"missing local dependency: {path}")
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    schema = importlib.import_module("vos_memory_inspector.state_schema")
    pairs = importlib.import_module("state_pairs")
    return schema, pairs


def catalog(cfg, smoke_videos=None, seed=7):
    """Manifest membership fixes the dataset; directory globbing never adds cases."""
    download = Path(cfg["download_manifest"])
    original_sha = sha(download)
    manifest = read_json(download)
    prefix = f"/production/{cfg['dataset']}/cache/"
    expected = {}
    for item in manifest["objects"]:
        if prefix in item["Key"]:
            relative = item["Key"].split(prefix, 1)[1]
            if Path(relative).is_absolute() or ".." in Path(relative).parts:
                raise ValueError("invalid manifest path")
            if relative in expected:
                raise ValueError("duplicate manifest key")
            expected[relative] = item["Size"]
    if not expected:
        raise ValueError("no selected pairs for this dataset")
    index_entries, index_sha, reference_rms = {}, None, None
    if cfg["dataset"] == "lvos":
        index_sha = sha(cfg["index"])
        if index_sha != cfg["index_sha256"]:
            raise ValueError("original LVOS index hash mismatch")
        doc = read_json(cfg["index"])
        if doc.get("state") != "tensor_validated" or doc.get("schema_version") != "cmmt.lvos_operational_cache_index.v1":
            raise ValueError("invalid original LVOS index")
        if doc["identity"]["scope"] not in ("full_frozen_fit_development", "full_frozen_fit_development_with_exclusions"):
            raise ValueError("full frozen index required")
        exclusion = doc["identity"].get("exclusion_plan")
        if exclusion and not (exclusion.get("approved_by") and exclusion.get("recorded_at")):
            raise ValueError("unapproved index exclusion")
        index_entries = {e["case"]["paired_split"] + "/" + Path(e["path"]).name: e for e in doc["entries"]}
        if len(index_entries) != len(doc["entries"]):
            raise ValueError("duplicate index entry")
        if set(index_entries) != {k for k in expected if k.endswith(".pt")}:
            raise ValueError("download selection differs from original LVOS index")
        if doc["normalization"]["scope"] != "fit_only":
            raise ValueError("fit-only reference normalization required")
        reference_rms = doc["normalization"]["scales"]
    root = Path(cfg["data_root"])
    rows, missing, checksums = [], [], set()
    # LVOS case order is part of the seeded AdamW schedule in the original reader.
    ordered_keys = list(index_entries) if index_entries else sorted(k for k in expected if k.endswith(".pt"))
    for key in ordered_keys:
        split = Path(key).parts[0]
        if split not in ("fit", "development"):
            raise ValueError("unexpected split")
        p = root / key
        files = [p, p.with_suffix(".prepare.json"), p.with_suffix(".pt.sha256")]
        if any(not f.is_file() or f.stat().st_size != expected.get(f.relative_to(root).as_posix()) for f in files):
            missing.append(key)
            continue
        stamps = [signature(f) for f in files]
        parts = files[2].read_text().split()
        prep = read_json(files[1])
        if len(parts) != 2 or len(parts[0]) != 64 or parts[1] != p.name:
            raise ValueError(f"invalid checksum sidecar: {p}")
        checksum = parts[0]
        if checksum in checksums:
            raise ValueError(f"duplicate pair content: {p}")
        checksums.add(checksum)
        cache = prep.get("cache", {})
        if cache.get("sha256") != checksum or cache.get("bytes") != expected[key] or cache.get("schema_version") != "cmmt.prepared_handoff_case.v2":
            raise ValueError(f"prepare/checksum mismatch: {p}")
        if prep.get("source_model_id") != "sam2.1-small" or prep.get("target_model_id") != "sam2.1-base-plus":
            raise ValueError(f"model identity mismatch: {p}")
        e = index_entries.get(key)
        if e and (e["sha256"] != checksum or e["case"]["video_id"] != prep["video_id"] or
                  int(e["case"]["object_id"]) != int(prep["object_id"]) or e["runtime_switch_frame"] != prep["switch_frame"]):
            raise ValueError(f"original index/prepare mismatch: {p}")
        row = dict(dataset=DATASETS[cfg["dataset"]], split=split, path=str(p), sha256=checksum,
            video_id=prep["video_id"], object_id=int(prep["object_id"]), switch_frame=prep["switch_frame"],
            expected_records=prep["source_contract"]["valid_record_count"],
            valid_indices=e["valid_indices"] if e else None, file_signatures=stamps,
            prepare_sha256=sha(files[1]), checksum_sidecar_sha256=sha(files[2]))
        if e and e["records"] != row["expected_records"]:
            raise ValueError("index record count mismatch")
        if stamps != [signature(f) for f in files]:
            raise ValueError("pair sidecars changed during catalog")
        rows.append(row)
    if missing:
        raise ValueError(f"dataset download incomplete: {len(missing)} pairs, examples: {missing[:3]}")
    videos = {s: {r["video_id"] for r in rows if r["split"] == s} for s in ("fit", "development")}
    if not all(videos.values()) or videos["fit"] & videos["development"]:
        raise ValueError("nonempty video-disjoint fit/development required")
    if smoke_videos is not None:
        if smoke_videos < 1:
            raise ValueError("smoke-videos must be positive")
        selected = {s: set(sorted(v, key=lambda x: digest([seed, s, x]))[:smoke_videos]) for s, v in videos.items()}
        rows = [r for r in rows if r["video_id"] in selected[r["split"]]]
        reference_rms = None
    if sha(download) != original_sha or (index_sha and sha(cfg["index"]) != index_sha):
        raise ValueError("input index changed during catalog")
    ledger = [{k: r[k] for k in ("dataset", "split", "sha256", "video_id", "object_id", "switch_frame", "valid_indices")} for r in rows]
    counts = {s: dict(pairs=sum(r["split"] == s for r in rows),
        videos=len({r["video_id"] for r in rows if r["split"] == s}),
        records=sum(r["expected_records"] for r in rows if r["split"] == s)) for s in videos}
    return dict(schema="linear_transfer.collection.v1", rows=rows, fingerprint=digest(ledger), counts=counts,
        source_index_sha256=index_sha, download_manifest_sha256=original_sha, reference_rms=reference_rms,
        scope="smoke" if smoke_videos else "full_selected_manifest",
        smoke_videos_per_split=smoke_videos, seed=seed,
        provenance_status="historical_model_checkpoint_hashes_unknown",
        dataset_scope="selected download manifest; not necessarily the full official dataset")


def load_pair(row, cfg):
    schema, pairs = external(cfg)
    p = Path(row["path"])
    files = [p, p.with_suffix(".prepare.json"), p.with_suffix(".pt.sha256")]
    if [signature(f) for f in files] != row["file_signatures"]:
        raise ValueError(f"input changed since manifest was frozen: {p}")
    if sha(files[1]) != row["prepare_sha256"] or sha(files[2]) != row["checksum_sidecar_sha256"]:
        raise ValueError("sidecar bytes changed")
    raw = p.read_bytes()
    import hashlib
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError(f"pair checksum mismatch: {p}")
    with torch.serialization.safe_globals([schema.CanonicalState, schema.StateSpec]):
        payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    source, target, meta = pairs.validate_pair(payload)
    if meta["num_maskmem"] != 7 or meta["max_obj_ptrs_in_encoder"] != 16:
        raise ValueError("memory selection policy differs from comparison")
    for key in ("video_id", "object_id", "switch_frame"):
        if str(meta[key]) != str(row[key]):
            raise ValueError(f"metadata mismatch: {key}")
    prep = read_json(files[1])
    for key in ("source_model_id", "target_model_id", "video_id", "object_id", "switch_frame", "num_frames", "upstream_commit"):
        if prep.get(key) != meta.get(key):
            raise ValueError(f"prepare/payload mismatch: {key}")
    indices = source.validity.nonzero().tolist()
    if len(indices) != row["expected_records"] or (row["valid_indices"] is not None and indices != row["valid_indices"]):
        raise ValueError("valid record count/index mismatch")
    if [signature(f) for f in files] != row["file_signatures"]:
        raise ValueError("input changed while reading")
    return source, target, meta


def chunks(source, target, chunk_rows):
    # 관측 축을 유지하며 padding을 제외한다. 포인터는 record당 한 번이다.
    valid = source.validity
    yield "pointer", source.object_pointer[valid], target.object_pointer[valid]
    for b, o, k in valid.nonzero().tolist():
        x = source.spatial_memory[b, o, k].movedim(0, -1).reshape(-1, 64)
        y = target.spatial_memory[b, o, k].movedim(0, -1).reshape(-1, 64)
        for start in range(0, len(x), chunk_rows):
            yield "spatial", x[start:start + chunk_rows], y[start:start + chunk_rows]


def legacy_fingerprint(collection):
    if any(r["valid_indices"] is None for r in collection["rows"]):
        return None
    ledger = [dict(dataset=r["dataset"], video_id=r["video_id"],
        split="train" if r["split"] == "fit" else "validation", sha256=r["sha256"],
        valid_indices=r["valid_indices"]) for r in collection["rows"]]
    ledger.sort(key=lambda r: (r["split"], r["video_id"], r["sha256"]))
    # test10.core.digest uses compact JSON separators.
    import hashlib, json
    return hashlib.sha256(json.dumps(ledger, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
