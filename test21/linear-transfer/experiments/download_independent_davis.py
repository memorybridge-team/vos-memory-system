"""Read the official DAVIS archive and fetch the fixed two-video pilot only."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "test7/scripts"))
from download_lvos_v2_subset import RemoteZipFile

URL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"


class DAVISZip(RemoteZipFile):
    def _download_url(self):
        return URL


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    out = ROOT / "linear-transfer/runs/vos-eval-20261027/davis-pilot"
    inventory = json.loads((out / "archive_inventory.json").read_text())
    chosen = sorted(inventory["unmatched_candidates"].items(), key=lambda item: (item[1]["frames"], item[0]))[:2]
    calibration = set()
    for ds in ("lvos", "mose"):
        path = ROOT / f"linear-transfer/runs/closed-form-full-20261026/{ds}-fit/data_manifest.json"
        calibration.update(r["video_id"] for r in json.loads(path.read_text())["rows"])
    if set(v for v, _ in chosen) & calibration:
        raise ValueError("calibration overlap")
    selection = dict(dataset="DAVIS2017 validation", mapper_fit_dataset="LVOSv2",
        video_ids=[v for v, _ in chosen], expected_frames={v: m["frames"] for v, m in chosen},
        policy="two shortest full official validation videos (minimum 32 frames), excluding available historical runs and all already-local DAVIS videos",
        inventory_sha256=sha(out / "archive_inventory.json"),
        calibration_video_overlap=False, known_historical_run_overlap=False,
        history_completeness="available local artifacts only; no claim of complete prior researcher exposure",
        suffix_GT_and_new_scores_used_for_selection=False, domain="external to translator fit and development")
    path = out / "independent_selection.json"
    if path.exists() and json.loads(path.read_text()) != selection:
        raise ValueError("fixed selection changed")
    path.write_text(json.dumps(selection, indent=2) + "\n")
    print("fixed selection", selection["expected_frames"], flush=True)
    data_root = out / "independent-data"
    records = []
    remote = DAVISZip("official-davis")
    with zipfile.ZipFile(remote) as archive:
        val = archive.read("DAVIS/ImageSets/2017/val.txt").decode().split()
        if not set(selection["video_ids"]) <= set(val):
            raise ValueError("selected videos not in official validation")
        entries = []
        for info in archive.infolist():
            parts = Path(info.filename).parts
            if len(parts) != 5 or parts[0] != "DAVIS":
                continue
            _, kind, resolution, video, name = parts
            if kind in ("JPEGImages", "Annotations") and resolution == "480p" and video in selection["video_ids"]:
                entries.append((video, kind, name, info))
        for video in selection["video_ids"]:
            ids = {kind: {Path(name).stem for v, k, name, _ in entries if v == video and k == kind}
                   for kind in ("JPEGImages", "Annotations")}
            if ids["JPEGImages"] != ids["Annotations"] or len(ids["JPEGImages"]) != selection["expected_frames"][video]:
                raise ValueError("full video coverage differs")
        for video, kind, name, info in sorted(entries, key=lambda e: e[3].header_offset):
            path = data_root / kind / video / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                data = path.read_bytes()
                if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
                    raise ValueError("existing file differs from archive")
            else:
                data = archive.read(info)
                tmp = path.with_suffix(path.suffix + ".partial")
                tmp.write_bytes(data)
                tmp.replace(path)
            records.append(dict(video_id=video, kind=kind, path=str(path.relative_to(data_root)),
                                bytes=info.file_size, crc32=info.CRC, sha256=sha(path)))
            if len(records) % 25 == 0:
                print("downloaded", len(records), "/", len(entries), flush=True)
    (data_root / "download_manifest.json").write_text(json.dumps(dict(source=URL,
        source_page="https://davischallenge.org/davis2017/code.html", archive_bytes=remote.length,
        selection=selection, files=records, status="complete"), indent=2) + "\n")
    print("download complete", len(records), flush=True)


if __name__ == "__main__":
    main()
