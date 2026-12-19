"""Where is the 25% that R^2 says is missing?  figures/<case>_7_residual.png

Top: residual r = L - T(S) drawn with ITS OWN PCA-RGB (what structure the error has),
     next to its norm.  Bottom-left: per-PC recovery R^2_k = 1 - var(<r,v_k>) / var(<L,v_k>)
     over Large's 64 principal axes (fit on all records of the case).
"""
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from viz import load, tokens, PCA3, to_img, contour, pick, OUT

plt.rcParams.update({"font.family": "AppleGothic", "axes.unicode_minus": False, "font.size": 9})

def main():
    for path in sys.argv[1:]:
        d = load(path); name = Path(path).stem
        L = d["L_mem"]
        X = tokens(L); mu = X.mean(0)
        _, s, vt = np.linalg.svd(X - mu, full_matrices=False)
        var_L = (s ** 2) / len(X)
        rows = pick(d)
        fig = plt.figure(figsize=(15, 7.2))
        gs = fig.add_gridspec(3, 5, height_ratios=[1, 1, 1.3])
        res = {k: L - d[f"{k}_mem"] for k in ("tf", "conv")}
        rp = PCA3(res["tf"])
        for r, (i, kind) in enumerate(rows):
            img = d["img"][i]; size = (img.shape[1], img.shape[0])
            ax = fig.add_subplot(gs[r, 0]); ax.imshow(img); contour(ax, d["gt"][i]); ax.set_ylabel(f"{kind}\nframe {d['frames_idx'][i]}")
            ax = fig.add_subplot(gs[r, 1]); ax.imshow(to_img(PCA3(L).rgb(L[i]), size)); contour(ax, d["gt"][i])
            if r == 0: ax.set_title("Large (Large PCA-RGB)")
            ax = fig.add_subplot(gs[r, 2]); ax.imshow(to_img(PCA3(L).rgb(d["tf_mem"][i]), size)); contour(ax, d["gt"][i])
            if r == 0: ax.set_title("Transformer (같은 기저)")
            ax = fig.add_subplot(gs[r, 3]); ax.imshow(to_img(rp.rgb(res["tf"][i]), size)); contour(ax, d["gt"][i])
            if r == 0: ax.set_title("차이 L - T(S)\n(차이 자체의 PCA-RGB)")
            ax = fig.add_subplot(gs[r, 4]); n = np.linalg.norm(res["tf"][i], axis=0) / np.linalg.norm(L[i] - mu[:, None, None], axis=0).mean()
            im = ax.imshow(to_img(n, size), cmap="magma", vmin=0, vmax=1.5); contour(ax, d["gt"][i]); fig.colorbar(im, ax=ax, fraction=0.04)
            if r == 0: ax.set_title("차이 크기 ‖L - T(S)‖\n(Large 평균 크기 대비)")
        for ax in fig.axes: ax.set_xticks([]); ax.set_yticks([])
        ax = fig.add_subplot(gs[2, :3])
        k = np.arange(1, 65)
        ax.bar(k, var_L / var_L.sum(), color="0.8", label="Large 분산 비율(축별)")
        ax2 = ax.twinx()
        for key, lab, c in (("tf", "Transformer", "tab:green"), ("conv", "닫힌형 선형", "tab:red")):
            P = (tokens(res[key]) @ vt.T).var(0)
            ax2.plot(k, 1 - P / var_L, c=c, marker="o", ms=2.5, label=f"{lab} 축별 복원 R²")
        ax2.set_ylim(-0.2, 1.0); ax2.axhline(0, c="k", lw=0.5); ax2.set_ylabel("축별 R²")
        ax.set_xlabel("Large 주성분 번호 (왼쪽일수록 분산 큼, RGB 그림은 1–3번만 보임)"); ax.set_ylabel("분산 비율")
        ax.axvspan(0.5, 3.5, color="gold", alpha=0.25)
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax2.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
        # residual energy share by PC band
        ax = fig.add_subplot(gs[2, 3:])
        P = (tokens(res["tf"]) @ vt.T).var(0)
        bands = [(0, 3), (3, 10), (10, 30), (30, 64)]
        labs = ["1–3", "4–10", "11–30", "31–64"]
        ax.bar(labs, [var_L[a:b].sum() / var_L.sum() for a, b in bands], width=0.4, align="edge", color="0.7", label="Large 분산")
        ax.bar(labs, [P[a:b].sum() / P.sum() for a, b in bands], width=-0.4, align="edge", color="tab:green", label="Transformer 오차")
        ax.set_xlabel("Large 주성분 구간"); ax.set_ylabel("비율"); ax.legend(fontsize=8)
        ax.set_title("오차가 어느 축에 있나", fontsize=9)
        fig.suptitle(f"{d['case']} — 보이는 3축 밖에서 무엇이 틀렸나", fontsize=10)
        fig.tight_layout(); fig.savefig(OUT / f"{name}_7_residual.png", dpi=150); plt.close(fig)
        print(name, "tf R2 by band:", [round(1 - P[a:b].sum() / var_L[a:b].sum(), 2) for a, b in bands],
              "err share:", [round(P[a:b].sum() / P.sum(), 2) for a, b in bands])
main()
