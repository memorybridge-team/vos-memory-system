"""Read-only GPU0 suite status, with atomic durable snapshots."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

TOTALS = {"d17-val":60,"d17-train":120,"lvos":40,"m3vos":40}
METHODS = {"base", "small", "restore_base", "restore_small", "direct", "replay", "mask",
           "oracle_kv", "oracle_address", "oracle_value", "oracle_sensory", "oracle_summary",
           "oracle_mask", "zero_value", "zero_sensory", "zero_summary", "zero_mask"}


def main():
    root = Path(sys.argv[1])
    phase_path = root/"phase.txt"
    phase = phase_path.read_text().strip() if phase_path.exists() else "initializing"
    complete = Counter()
    method_count = Counter()
    for path in (root/"results").glob("*/*/t*/case.json"):
        present = {p.stem for p in path.parent.glob("*.json")}
        names = present & METHODS
        dataset = path.parents[2].name
        method_count[dataset] += len(names)
        complete[dataset] += names == METHODS
    assets = root/"assets"
    archive = assets/"DAVIS-2017-trainval-480p.zip"
    bytes_done = archive.stat().st_size if archive.exists() else sum(
        p.stat().st_size for p in assets.glob("offset-*.part"))
    row = dict(time=datetime.now(timezone.utc).isoformat(timespec="seconds"), phase=phase,
               completed_cases=sum(complete.values()), expected_cases=sum(TOTALS.values()),
               datasets={name:{"complete":complete[name], "expected":count, "methods":method_count[name]}
                         for name,count in TOTALS.items()}, davis_archive_bytes=bytes_done)
    if len(sys.argv) > 2 and sys.argv[2] == "--print":
        print(json.dumps(row,indent=2))
        return
    tmp = root/"status.new"
    tmp.write_text(json.dumps(row,indent=2)+"\n")
    tmp.replace(root/"status.json")
    with (root/"monitor.tsv").open("a") as out:
        print(row["time"],row["phase"],row["completed_cases"],row["expected_cases"],
              bytes_done,sum(method_count.values()),sep="\t",file=out)


if __name__ == "__main__":
    main()
