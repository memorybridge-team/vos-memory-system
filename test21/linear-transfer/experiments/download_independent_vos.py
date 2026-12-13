"""Fetch two full LVOS validation videos selected before observing new scores."""
import json
from pathlib import Path, PurePosixPath
import sys
import zipfile
import hashlib
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "test7/scripts"))
from download_lvos_v2_subset import RemoteZipFile, FILE_ID


class UncachedRemoteZip(RemoteZipFile):
    def _request_range(self, start, end):
        # Public Drive/proxy caches can reuse a response for another Range.
        # Distinct URLs retain strict bounded reads; a 200 full-body is refused.
        last_error = None
        for attempt in range(3):
            url = self.url + f"&cmmt_range={start}-{end}&cmmt_nonce={time.time_ns()}"
            request = urllib.request.Request(url, headers={
                "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
                "Cache-Control": "no-cache", "Pragma": "no-cache", "User-Agent": "cmmt-independent-pilot/1"})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    cr = response.headers.get("Content-Range", "")
                    if response.status != 206 or not cr.startswith(f"bytes {start}-{end}/"):
                        raise RuntimeError(f"refused unbounded response: status={response.status}, Content-Range={cr}, type={response.headers.get('Content-Type')}")
                    data = response.read(end - start + 2)
                    if len(data) != end - start + 1:
                        raise RuntimeError("partial HTTP range")
                    return data, cr
            except Exception as exc:
                last_error = exc
                if attempt < 2:
                    self.url = self._download_url()
                    time.sleep(attempt + 1)
        raise RuntimeError("three bounded HTTP range attempts failed") from last_error


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    run = ROOT / "linear-transfer/runs/vos-eval-20261027"
    history = json.loads((run / "history_video_audit.json").read_text())
    available = history["unmatched_validation_videos"]
    calibration = set()
    for ds in ("lvos", "mose"):
        p = ROOT / f"linear-transfer/runs/closed-form-full-20261026/{ds}-fit/data_manifest.json"
        calibration.update(r["video_id"] for r in json.loads(p.read_text())["rows"])
    candidates = [(v, m) for v, m in available.items() if v not in calibration and m["frames"] >= 32]
    selected = sorted(candidates, key=lambda item: (item[1]["frames"], item[0]))[:2]
    selection = dict(dataset="LVOSv2 validation", video_ids=[v for v, _ in selected],
        policy="two shortest full validation videos absent from calibration and available historical run artifacts; minimum 32 frames",
        expected_frames={v: m["frames"] for v, m in selected},
        history_audit_sha256=sha(run / "history_video_audit.json"),
        no_known_calibration_or_historical_run_overlap=True,
        history_completeness="available local artifacts only; not a proof of all historical researcher exposure",
        selected_without_new_model_or_GT_suffix_scores=True)
    selection_path = run / "independent_selection.json"
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError("selection changed")
    selection_path.write_text(json.dumps(selection, indent=2) + "\n")
    print("fixed selection", selection["expected_frames"], flush=True)
    output = run / "independent-data"
    remote = UncachedRemoteZip(FILE_ID)
    records = []
    with zipfile.ZipFile(remote) as archive:
        selected_set = set(selection["video_ids"])
        entries = []
        for info in archive.infolist():
            parts = PurePosixPath(info.filename).parts
            if len(parts) < 3 or info.is_dir():
                continue
            kind, video, name = parts[-3:]
            if video in selected_set and kind in ("JPEGImages", "Annotations") and Path(name).stem.isdigit():
                entries.append((video, kind, name, info))
        for video in selected_set:
            ids = {kind: {Path(name).stem for v, k, name, _ in entries if v == video and k == kind}
                   for kind in ("JPEGImages", "Annotations")}
            if ids["JPEGImages"] != ids["Annotations"] or len(ids["JPEGImages"]) != selection["expected_frames"][video]:
                raise ValueError("full archive frame/annotation inventory differs")
        for video, kind, name, info in sorted(entries, key=lambda e: e[3].header_offset):
            path = output / kind / video / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                import zlib
                data = path.read_bytes()
                if len(data) != info.file_size or (zlib.crc32(data) & 0xffffffff) != info.CRC:
                    raise ValueError(f"existing download differs: {path}")
            else:
                data = archive.read(info)  # zipfile verifies the member CRC.
                tmp = path.with_suffix(path.suffix + ".partial")
                tmp.write_bytes(data)
                tmp.replace(path)
            records.append(dict(video_id=video, kind=kind, path=str(path.relative_to(output)),
                                bytes=info.file_size, crc32=info.CRC, sha256=sha(path)))
            if len(records) % 50 == 0:
                print("downloaded", len(records), "/", len(entries), flush=True)
    (output / "download_manifest.json").write_text(json.dumps(dict(
        source_file_id=FILE_ID, archive_bytes=remote.length, selection=selection,
        files=records, status="complete"), indent=2) + "\n")
    print("download complete", len(records), flush=True)


if __name__ == "__main__":
    main()
