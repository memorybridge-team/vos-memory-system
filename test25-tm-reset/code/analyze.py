"""Aggregate per_frame.csv into summary CSVs and plots.

Windows (frame 0 is the given prompt; the last frame is skipped, as in the official
DAVIS/SA-V protocol):
  full       frames 1 .. N-2
  post       frames R .. N-2      (R = first frame after the reset)
  first10    frames R .. R+9
  pre        frames 1 .. R-1      (identical for both conditions; sanity check)
Per-object means first, then averaged over objects of a dataset.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required=True)
a = ap.parse_args()
pf = pd.read_csv(f"{a.dir}/per_frame.csv")
vd = pd.read_csv(f"{a.dir}/videos.csv")
pf = pf.merge(vd[["dataset", "video", "num_frames", "reset_frame"]], on=["dataset", "video"])
pf = pf[pf.frame <= pf.num_frames - 2]  # drop last frame
key = ["dataset", "video", "obj_id", "seed_empty"]

WIN = {
    "full": lambda d: d,
    "pre": lambda d: d[d.rel_frame < 0],
    "post": lambda d: d[d.rel_frame >= 0],
    "first10": lambda d: d[(d.rel_frame >= 0) & (d.rel_frame < 10)],
}
rows = []
for w, fn in WIN.items():
    g = fn(pf).groupby(key + ["condition"])[["J", "F", "JF"]].mean().reset_index()
    g["window"] = w
    rows.append(g)
obj = pd.concat(rows)
obj.to_csv(f"{a.dir}/per_object_scores.csv", index=False)

piv = obj.pivot_table(index=key + ["window"], columns="condition", values=["J", "F", "JF"]).reset_index()
piv.columns = [c[0] if not c[1] else f"{c[0]}_{c[1]}" for c in piv.columns]
piv["dJF"] = piv["JF_clear"] - piv["JF_keep"]


def summarize(df, label):
    out = []
    for (ds, w), g in list(df.groupby(["dataset", "window"])) + [(("ALL", w), g) for w, g in df.groupby("window")]:
        n = len(g)
        d = g["dJF"].values
        out.append(dict(subset=label, dataset=ds, window=w, n_objects=n, n_videos=g.video.nunique(),
                        J_keep=g.J_keep.mean(), F_keep=g.F_keep.mean(), JF_keep=g.JF_keep.mean(),
                        J_clear=g.J_clear.mean(), F_clear=g.F_clear.mean(), JF_clear=g.JF_clear.mean(),
                        dJF=d.mean(), dJF_sem=d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                        frac_objs_worse=(d < -0.5).mean(), frac_objs_better=(d > 0.5).mean()))
    return out


s = pd.DataFrame(summarize(piv, "all_objects") + summarize(piv[piv.seed_empty == 0], "nonempty_seed_only"))
order = {"full": 0, "pre": 1, "post": 2, "first10": 3}
s = s.sort_values(["subset", "dataset", "window"], key=lambda c: c.map(order) if c.name == "window" else c)
s.round(3).to_csv(f"{a.dir}/summary.csv", index=False)
print(s.round(2).to_string(index=False))

# ---- frame-by-frame curves aligned at the reset ----
LO, HI = -40, 120
curves = pf[(pf.rel_frame >= LO) & (pf.rel_frame <= HI)].groupby(["dataset", "condition", "rel_frame"]).agg(
    JF=("JF", "mean"), n=("JF", "size")).reset_index()
curves_all = pf[(pf.rel_frame >= LO) & (pf.rel_frame <= HI)].groupby(["condition", "rel_frame"]).agg(
    JF=("JF", "mean"), n=("JF", "size")).reset_index()
curves_all.insert(0, "dataset", "ALL")
cc = pd.concat([curves, curves_all])
cc.round(3).to_csv(f"{a.dir}/curve_by_rel_frame.csv", index=False)

C = {"keep": "#1f77b4", "clear": "#d62728"}
dsets = list(pf.dataset.unique()) + ["ALL"]
fig, ax = plt.subplots(2, len(dsets), figsize=(3.4 * len(dsets), 6.4), sharex=True)
for i, ds in enumerate(dsets):
    c = cc[cc.dataset == ds]
    k = c[c.condition == "keep"].set_index("rel_frame")
    r = c[c.condition == "clear"].set_index("rel_frame")
    nobj = pf[pf.dataset == ds].groupby(["video", "obj_id"]).ngroups if ds != "ALL" else pf.groupby(["dataset", "video", "obj_id"]).ngroups
    ax[0, i].plot(k.index, k.JF, color=C["keep"], label="Keep")
    ax[0, i].plot(r.index, r.JF, color=C["clear"], label="Clear")
    ax[0, i].axvline(0, color="k", ls="--", lw=0.8)
    ax[0, i].axvspan(0, 9, color="gray", alpha=0.15)
    ax[0, i].set_title(f"{ds} ({nobj} obj)", fontsize=10)
    ax[1, i].plot(k.index, r.JF - k.JF, color="k")
    ax[1, i].axhline(0, color="gray", lw=0.8)
    ax[1, i].axvline(0, color="k", ls="--", lw=0.8)
    ax[1, i].axvspan(0, 9, color="gray", alpha=0.15)
    ax[1, i].set_xlabel("frames since reset")
ax[0, 0].set_ylabel("J&F")
ax[1, 0].set_ylabel("Clear - Keep (J&F)")
ax[0, 0].legend()
fig.suptitle("SAM 2.1 Base+: frame-by-frame J&F around the memory reset (gray = first 10 frames)")
fig.tight_layout()
fig.savefig(f"{a.dir}/jf_curve_by_dataset.png", dpi=140)

# bar chart of the three windows
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
sub = s[(s.subset == "all_objects")]
for j, w in enumerate(["full", "post", "first10"]):
    t = sub[sub.window == w].set_index("dataset")
    x = np.arange(len(t))
    ax[j].bar(x - 0.2, t.JF_keep, 0.4, color=C["keep"], label="Keep")
    ax[j].bar(x + 0.2, t.JF_clear, 0.4, color=C["clear"], label="Clear")
    ax[j].set_xticks(x)
    ax[j].set_xticklabels(t.index, rotation=30)
    ax[j].set_title({"full": "Full video", "post": "After reset", "first10": "First 10 frames after reset"}[w])
ax[0].set_ylabel("J&F")
ax[0].legend()
fig.tight_layout()
fig.savefig(f"{a.dir}/jf_windows_bar.png", dpi=140)
print("saved to", a.dir)
