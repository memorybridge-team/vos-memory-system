#!/usr/bin/env python3
"""Markdown tables of the Small -> Base+ strip run, straight from its JSON outputs (no hand-copied numbers).

Usage: python experiments/report_sb_tables.py RUN_FOLDER [PLAIN_GAIN_JSON] > tables.md
RUN_FOLDER holds measure.json, results_strip.json, state_eval.json, variance_gain_strip.json.
PLAIN_GAIN_JSON (default: ../../vos/variance_gain.json of the 2026-11-08 run, if given) is the gain report of the plain maps.
"""
import json
from pathlib import Path
import sys

SPLITS = [("development", "LVOS val (dev)"), ("mose_validation", "MOSE val"), ("m3vos", "M3-VOS"), ("pumavos", "PUMaVOS"), ("vost", "VOST")]
NAMES = [("direct", "direct"), ("plain_affine", "affine"), ("plain_conv", "conv3_mean"), ("strip_affine", "affine + strip"),
         ("strip_conv", "conv3_mean + strip")]


def load(path):
    return json.loads(Path(path).read_text())


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def f3(v):
    return "–" if v is None else f"{v:.3f}"


def measure_tables(m):
    out = ["### Fit 표본의 no-object 판정 (hash 순서 %d case, %d 영상)\n" % (m["cases"], m["videos"])]
    rows = []
    for g, label in (("cond", "conditioning"), ("rest", "recent")):
        a = m["agreement"][g]
        s_flag, b_flag = a["small_only"] + a["both"], a["base_only"] + a["both"]
        rows.append([label, str(a["records"]), str(a["neither"]), str(a["base_only"]), str(a["small_only"]), str(a["both"]),
                     "%.1f%%" % (100 * s_flag / a["records"]), "%.1f%%" % (100 * b_flag / a["records"]),
                     "%.1f%%" % (100 * a["both"] / s_flag) if s_flag else "–", "%.1f%%" % (100 * a["both"] / b_flag) if b_flag else "–"])
    out.append(table(["record", "수", "둘 다 아님", "Base+만", "Small만", "둘 다", "Small 판정률", "Base+ 판정률", "Small 판정 중 Base+도", "Base+ 판정 중 Small도"], rows))
    out.append("### Embedding이 실제로 들어 있는가\n")
    rows = []
    for model, label in (("S", "Small"), ("B", "Base+")):
        for g, gl in (("cond", "conditioning"), ("rest", "recent")):
            e = m["embedding"][model][g]
            rows.append([label, gl, str(e["flagged"]), str(e["unflagged"]), f3(e.get("scale")), f3(e.get("cosine")),
                         "%.3f ± %.3f" % tuple(e["projection_flagged"]) if "projection_flagged" in e else "–",
                         "%.3f ± %.3f" % tuple(e["projection_unflagged"]) if "projection_unflagged" in e else "–",
                         "제거" if m["decisions"][f"{model}_{g}"] else "유지"])
    out.append(table(["모델", "record", "판정", "미판정", "차이 벡터의 embedding 배율", "코사인", "판정 record 평균의 투영", "미판정 투영", "strip"], rows))
    return "\n".join(out)


def r2_tables(ev):
    out = []
    for key, title in (("r2_raw_all", "공간 R² (원래 target, 추론 규칙 적용)"), ("r2_content_all", "공간 R² (embedding을 뺀 target 기준)"),
                       ("r2_ptr_all", "Pointer R² (원래 target)")):
        rows = []
        for name, label in NAMES:
            rows.append([label] + [f3(ev["splits"][s]["predictors"][name].get(key)) for s, _ in SPLITS])
        out.append(f"### {title}\n\n" + table(["map"] + [l for _, l in SPLITS], rows))
    rows = []
    for name, label in NAMES[1:]:
        cells = []
        for s, _ in SPLITS:
            p = ev["splits"][s]["predictors"][name]
            cells.append(f"{f3(p.get('r2_raw_cond'))} / {f3(p.get('r2_raw_rest'))}")
        rows.append([label] + cells)
    out.append("### 공간 R² by record 그룹 (conditioning / recent, 원래 target)\n\n" + table(["map"] + [l for _, l in SPLITS], rows))
    return "\n".join(out)


def agreement_by_split(ev):
    rows = []
    for s, label in SPLITS:
        f = ev["splits"][s]["flags"]["agreement"]
        for g, gl in (("cond", "cond"), ("rest", "recent")):
            a = f[g]
            sf, bf = a["small_only"] + a["both"], a["base_only"] + a["both"]
            rows.append([label, gl, str(a["records"]), "%.1f%%" % (100 * sf / a["records"]), "%.1f%%" % (100 * bf / a["records"]),
                         "%.1f%%" % (100 * a["both"] / sf) if sf else "–"])
    return table(["split", "record", "수", "Small 판정률", "Base+ 판정률", "Small 판정 중 Base+도"], rows)


def sweep_table(ev, res):
    rows = []
    for n in ("200", "1000", "5000"):
        s = res["sweep"].get(n)
        if s is None:
            continue
        name = f"strip_conv_n{n}"
        cells = [f3(ev["splits"][sp]["predictors"][name].get("r2_raw_all")) for sp, _ in SPLITS]
        rows.append([n, str(s["videos"]), str(s["records"]["cond"] + s["records"]["rest"]), "%.0f" % s["accumulate_seconds"],
                     "%.1f" % s["solve_seconds"]] + cells)
    full = res["fit"]
    rows.append([f"{full['cases']} (전체)", str(full["videos"]), str(full["records"]["cond"] + full["records"]["rest"]), "%.0f" % full["seconds"],
                 "%.1f" % res["solve_seconds"]] + [f3(ev["splits"][sp]["predictors"]["strip_conv"].get("r2_raw_all")) for sp, _ in SPLITS])
    return table(["fit case", "영상", "record", "누적 초 (GPU 0)", "풀이 초"] + [l for _, l in SPLITS], rows)


def gain_table(strip, plain):
    rows = []
    for key, label in (("S2B:conv3_mean", "conv3_mean"), ("S2B:affine", "affine")):
        for tag, g in (("plain", plain), ("strip", strip)):
            if g is None or key not in g["maps"]:
                continue
            r = g["maps"][key]
            inc = lambda s: "%+.1f%%" % (100 * (r[s]["mse_gain"] / r[s]["mse"] - 1))
            rows.append([label, tag, "%.2f [%.2f, %.2f]" % (r["gain_median"], r["gain_min"], r["gain_max"]),
                         "%.2f" % r["within_record_variance_ratio"], " / ".join(inc(s) for s in ("development", "m3vos", "pumavos"))])
    return table(["map", "fit", "gain 중앙값 [범위]", "분산비", "MSE 증가 (dev / M3-VOS / PUMaVOS)"], rows)


def main():
    run = Path(sys.argv[1])
    plain_gain = load(sys.argv[2]) if len(sys.argv) > 2 else None
    m, ev, res = load(run / "measure.json"), load(run / "state_eval.json"), load(run / "results_strip.json")
    gain = load(run / "variance_gain_strip.json")
    print("## 측정\n\n" + measure_tables(m))
    print("### 판정 일치율 (평가 split 전체)\n\n" + agreement_by_split(ev))
    print("## 상태 복원\n\n" + r2_tables(ev))
    print("## Calibration 크기\n\n" + sweep_table(ev, res))
    print("## 대비 보정 (strip map)\n\n" + gain_table(gain, plain_gain))


if __name__ == "__main__":
    main()
