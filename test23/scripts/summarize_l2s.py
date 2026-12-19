import json
import glob
import random
import sys
from pathlib import Path
from statistics import mean

M = ["small", "base", "transformer", "ridge", "direct", "original_last_visible"]
NAME = {"small": "Source alone", "base": "Target alone", "transformer": "Transformer", "ridge": "Ridge",
        "direct": "Direct copy", "original_last_visible": "Last-mask restart"}
root = Path(sys.argv[1])
direction = sys.argv[2] if len(sys.argv) > 2 else "large-to-small"
out = {}
for ds in ("pumavos", "vost"):
    rows = {}
    for f in sorted(glob.glob(str(root / ds / f"{direction}/cases/*.json"))):
        d = json.load(open(f))
        for sw, r in d["switches"].items():
            if any(r.get(m) is None or r[m].get("JF") is None for m in M):
                continue
            rows.setdefault(sw, []).append((d["video"], r))
    for sw, rs in sorted(rows.items(), key=lambda kv: int(kv[0])):
        st = {m: {v: 100 * mean(r[m][v] for _, r in rs) for v in ("J", "F", "JF")} for m in M}

        def ci(a, b):
            by = {}
            for v, r in rs:
                by.setdefault(v, []).append(100 * (r[a]["JF"] - r[b]["JF"]))
            cl = list(by.values())
            rng = random.Random(7)
            bs = sorted(mean(x for g in rng.choices(cl, k=len(cl)) for x in g) for _ in range(10000))
            return mean(x for g in cl for x in g), bs[250], bs[9749]

        dd = {f"{a}-{b}": ci(a, b) for a, b in (("transformer", "base"), ("transformer", "ridge"),
                                                ("transformer", "small"))}
        out[f"{ds}/{sw}"] = dict(n=len(rs), videos=len({v for v, _ in rs}), scores=st, delta=dd)
(root.parent.parent / f"{direction.replace('-', '_')}_summary.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(f"## {k}  videos={v['videos']} cases={v['n']}")
    for m in M:
        s = v["scores"][m]
        print(f"  {NAME[m]:<18} J={s['J']:.2f} F={s['F']:.2f} JF={s['JF']:.2f}")
    for n, (a, lo, hi) in v["delta"].items():
        print(f"  {n}: {a:+.2f} [{lo:+.2f}, {hi:+.2f}]")
