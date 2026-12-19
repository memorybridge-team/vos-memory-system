"""Draw the memory dumps made by server_dump.py.

  .venv/bin/python viz.py cache/<case>.npz [more.npz ...]   ->  figures/<case>_*.png

Figures
  1 stages   PCA-RGB of each stage in the TARGET (Large) basis, cond record + newest record
  2 error    per-position error map ||y_hat - y||^2 / per-position variance of y
  3 records  R^2 and cosine per record (frame) for every stage, spatial and pointer
  4 scatter  positions of the cond record on Large's PC1-PC2, object vs background
  5 attn     the Transformer translator's own attention from an object / background query
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

plt.rcParams.update({"font.family": "AppleGothic", "axes.unicode_minus": False, "font.size": 9})

STAGES = [  # key, label
    ("S", "직접 복사\n(Small 그대로)"),
    ("stitch", "Transformer\n① stitch(선형)"),
    ("tf", "Transformer\n② 최종 출력"),
    ("conv", "닫힌형 선형\n(conv3×3+평균)"),
    ("L", "정답: Large\n자기 메모리"),
]
OUT = Path(__file__).parent / "figures"


def load(path):
    d = dict(np.load(path, allow_pickle=True))
    for k in list(d):
        if k.endswith("_mem"):
            d[k] = d[k].astype(np.float32)  # [N,C,H,W]
    return d


def tokens(m):  # [N,C,H,W] -> [N*H*W, C]
    return m.transpose(0, 2, 3, 1).reshape(-1, m.shape[1])


class PCA3:
    """PCA fit on Large memory of this case; colours = PC1..3 clipped at Large's 1-99%."""

    def __init__(self, ref):
        x = tokens(ref)
        self.mu = x.mean(0)
        _, s, vt = np.linalg.svd(x - self.mu, full_matrices=False)
        self.v = vt[:3]
        self.evr = (s[:3] ** 2) / (s**2).sum()
        p = (x - self.mu) @ self.v.T
        self.lo, self.hi = np.percentile(p, 1, 0), np.percentile(p, 99, 0)

    def proj(self, m):  # [C,H,W] -> [H,W,3] raw
        c, h, w = m.shape
        return ((m.reshape(c, -1).T - self.mu) @ self.v.T).reshape(h, w, 3)

    def rgb(self, m):
        return np.clip((self.proj(m) - self.lo) / (self.hi - self.lo), 0, 1)


def to_img(a, size):  # [h,w] or [h,w,3] float -> resized to image (w,h)
    if a.ndim == 2:
        return np.array(Image.fromarray(a.astype(np.float32)).resize(size, Image.BILINEAR))
    return np.stack([to_img(a[..., i], size) for i in range(3)], -1)


def r2(yhat, y):
    return 1 - ((yhat - y) ** 2).sum() / ((y - y.mean(axis=tuple(range(y.ndim - 1)), keepdims=True)) ** 2).sum()


def cos(a, b, axis=-1):
    return (a * b).sum(axis) / (np.linalg.norm(a, axis=axis) * np.linalg.norm(b, axis=axis) + 1e-8)


def pick(d):
    """cond record + newest record."""
    cond = int(np.flatnonzero(d["is_cond"])[0])
    newest = int(np.argmax(np.where(d["is_cond"], -1, d["frames_idx"])))
    return [(cond, "conditioning"), (newest, "최근")]


def contour(ax, mask):
    if mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors="w", linewidths=1.0)


def fig_stages(d, name, title):
    pca = PCA3(d["L_mem"])
    S_own = PCA3(d["S_mem"])
    rows = pick(d)
    stages = [s for s in STAGES if f"{s[0]}_mem" in d]
    n = 2 + len(stages)
    fig, axes = plt.subplots(len(rows), n, figsize=(2.3 * n, 1.55 * len(rows) + 1.3))
    for r, (i, kind) in enumerate(rows):
        img = d["img"][i]
        size = (img.shape[1], img.shape[0])
        ax = axes[r, 0]
        ax.imshow(img)
        contour(ax, d["gt"][i])
        ax.set_ylabel(f"{kind}\nframe {d['frames_idx'][i]}")
        ax = axes[r, 1]
        ax.imshow(to_img(S_own.rgb(d["S_mem"][i]), size))
        contour(ax, d["gt"][i])
        for c, (k, lab) in enumerate(stages, start=2):
            ax = axes[r, c]
            ax.imshow(to_img(pca.rgb(d[f"{k}_mem"][i]), size))
            contour(ax, d["gt"][i])
            if k != "L":
                ax.set_xlabel(f"R²={r2(tokens(d[f'{k}_mem'][i:i+1]), tokens(d['L_mem'][i:i+1])):.2f}", fontsize=8)
        if r == 0:
            axes[0, 0].set_title("입력 프레임\n(흰선: GT)")
            axes[0, 1].set_title("Small 메모리\n(Small 자체 PCA)")
            for c, (k, lab) in enumerate(stages, start=2):
                axes[0, c].set_title(lab)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(
        f"{title} — 메모리(64ch) → Large 메모리 PCA 3축을 RGB로 (설명분산 {pca.evr.sum():.0%}). "
        "2열만 Small 자체 기저, 3열부터는 모두 같은 Large 기저",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_1_stages.png", dpi=150)
    plt.close(fig)


def fig_error(d, name, title):
    rows = pick(d)
    stages = [s for s in STAGES if f"{s[0]}_mem" in d and s[0] != "L"]
    L = d["L_mem"]
    var = ((L - L.mean((0, 2, 3), keepdims=True)) ** 2).sum(1).mean()  # mean per-position variance
    fig, axes = plt.subplots(2 * len(rows), len(stages) + 1, figsize=(2.3 * (len(stages) + 1), 3.2 * len(rows) + 0.8))
    for r, (i, kind) in enumerate(rows):
        img = d["img"][i]
        size = (img.shape[1], img.shape[0])
        for rr, metric in enumerate(("err", "cos")):
            row = 2 * r + rr
            ax = axes[row, 0]
            ax.imshow(img)
            contour(ax, d["gt"][i])
            ax.set_ylabel(f"{kind} f{d['frames_idx'][i]}\n" + ("오차/분산" if metric == "err" else "코사인"))
            for c, (k, lab) in enumerate(stages, start=1):
                y_hat, y = d[f"{k}_mem"][i], L[i]
                if metric == "err":
                    m = ((y_hat - y) ** 2).sum(0) / var
                    im = axes[row, c].imshow(to_img(m, size), cmap="magma", vmin=0, vmax=2)
                else:
                    m = cos(y_hat, y, axis=0)
                    im = axes[row, c].imshow(to_img(m, size), cmap="RdBu", vmin=-1, vmax=1)
                contour(axes[row, c], d["gt"][i])
                axes[row, c].set_xlabel(f"평균 {m.mean():.2f}", fontsize=8)
                if row == 0:
                    axes[row, c].set_title(lab)
            fig.colorbar(im, ax=axes[row, -1], fraction=0.04)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"{title} — 위치별 오차(||pred-y||² ÷ Large의 위치당 분산, 1이면 평균값 수준) 및 코사인", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_2_error.png", dpi=150)
    plt.close(fig)


def fig_records(d, name, title):
    order = np.argsort(d["frames_idx"])
    fr = d["frames_idx"][order]
    xlab = [("P" if d["is_cond"][i] else "") + str(f) for i, f in zip(order, fr)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
    for k, lab in STAGES[:-1]:
        if f"{k}_mem" not in d:
            continue
        lab = lab.replace("\n", " ")
        rs = [r2(tokens(d[f"{k}_mem"][i:i+1]), tokens(d["L_mem"][i:i+1])) for i in order]
        axes[0].plot(range(len(order)), np.maximum(rs, -1), marker="o", ms=3, label=lab)
        if f"{k}_ptr" in d:
            axes[1].plot(range(len(order)), cos(d[f"{k}_ptr"][order], d["L_ptr"][order]), marker="o", ms=3, label=lab)
    axes[0].set_title("공간 메모리 R² (record별, -1에서 자름)")
    axes[1].set_title("객체 포인터 코사인 (record별)")
    for ax in axes:
        ax.set_xticks(range(len(order)), xlab, rotation=60, fontsize=7)
        ax.axhline(0, c="k", lw=0.5)
        ax.grid(alpha=0.3)
        ax.set_xlabel("record 프레임 (P = conditioning)")
    axes[0].legend(fontsize=7, loc="lower right")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_3_records.png", dpi=150)
    plt.close(fig)


def fig_scatter(d, name, title):
    i = int(np.flatnonzero(d["is_cond"])[0])
    gt = d["gt"][i]
    if not gt.any():
        return
    fg = np.array(Image.fromarray(gt.astype(np.uint8) * 255).resize((64, 64), Image.BILINEAR)) > 0
    fg = fg.reshape(-1)
    pca = PCA3(d["L_mem"][i : i + 1])
    stages = [s for s in STAGES if f"{s[0]}_mem" in d]
    fig, axes = plt.subplots(1, len(stages) + 1, figsize=(2.6 * (len(stages) + 1), 2.9), sharex=True, sharey=True)
    s_own = PCA3(d["S_mem"][i : i + 1])
    # one scale for every panel in the Large basis (Large's own spread); Small's own basis uses its own
    l_scale = pca.proj(d["L_mem"][i]).reshape(-1, 3)[:, :2].std(0).mean()
    s_scale = s_own.proj(d["S_mem"][i]).reshape(-1, 3)[:, :2].std(0).mean()
    panels = [("Small (자체 기저)", s_own.proj(d["S_mem"][i]) / s_scale)] + [
        (lab.replace("\n", " "), pca.proj(d[f"{k}_mem"][i]) / l_scale) for k, lab in stages
    ]
    for ax, (lab, p) in zip(axes, panels):
        p = p.reshape(-1, 3)
        ax.scatter(p[~fg, 0], p[~fg, 1], s=1, c="0.7", alpha=0.3, rasterized=True, label="배경")
        ax.scatter(p[fg, 0], p[fg, 1], s=6, c="crimson", label="객체(GT)")
        ax.set_title(lab, fontsize=8)
        ax.set_xlim(-4, 4), ax.set_ylim(-4, 4)
    axes[0].legend(fontsize=7, markerscale=3)
    fig.suptitle(f"{title} — conditioning record의 4096개 위치를 Large PC1–PC2에 투영 (객체 {fg.sum()}개 위치)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_4_scatter.png", dpi=150)
    plt.close(fig)


def fig_object_axis(d, name, title):
    """Project every position on Large's object direction w = mean(fg) - mean(bg) (cond record, GT).

    Shows whether the object signal the target reads survives the translation,
    which R^2 over all 4096 positions does not isolate.
    """
    i = int(np.flatnonzero(d["is_cond"])[0])
    gt = d["gt"][i]
    if not gt.any():
        return
    fg = (np.array(Image.fromarray(gt.astype(np.uint8) * 255).resize((64, 64), Image.BILINEAR)) > 0).reshape(-1)
    L = tokens(d["L_mem"][i : i + 1])
    w = L[fg].mean(0) - L[~fg].mean(0)
    w /= np.linalg.norm(w)
    ref_bg, ref_fg = (L[~fg] @ w).mean(), (L[fg] @ w).mean()

    def score(m):  # 0 = Large background mean, 1 = Large object mean
        return ((m.transpose(1, 2, 0) @ w) - ref_bg) / (ref_fg - ref_bg)

    rows = pick(d)
    stages = [s for s in STAGES if f"{s[0]}_mem" in d]
    fig, axes = plt.subplots(len(rows) + 1, len(stages) + 1, figsize=(2.3 * (len(stages) + 1), 1.6 * len(rows) + 3.0),
                             gridspec_kw={"height_ratios": [1] * len(rows) + [1.1]})
    for r, (j, kind) in enumerate(rows):
        img = d["img"][j]
        size = (img.shape[1], img.shape[0])
        axes[r, 0].imshow(img)
        contour(axes[r, 0], d["gt"][j])
        axes[r, 0].set_ylabel(f"{kind}\nframe {d['frames_idx'][j]}")
        for c, (k, lab) in enumerate(stages, start=1):
            im = axes[r, c].imshow(to_img(score(d[f"{k}_mem"][j]), size), cmap="coolwarm", vmin=-1, vmax=2)
            contour(axes[r, c], d["gt"][j])
            if r == 0:
                axes[r, c].set_title(lab)
        for ax in axes[r]:
            ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(im, ax=axes[: len(rows), -1], fraction=0.05, label="객체 점수")
    # histograms for the cond record
    axes[-1, 0].axis("off")
    axes[-1, 0].text(0, 0.5, "conditioning record\n객체 점수 분포\n(빨강 객체, 회색 배경)\nd' = 분리도", fontsize=8, va="center")
    for c, (k, lab) in enumerate(stages, start=1):
        s = score(d[f"{k}_mem"][i]).reshape(-1)
        ax = axes[-1, c]
        bins = np.linspace(-2, 3, 60)
        ax.hist(s[~fg], bins, color="0.6", density=True)
        ax.hist(s[fg], bins, color="crimson", alpha=0.7, density=True)
        dp = (s[fg].mean() - s[~fg].mean()) / np.sqrt(0.5 * (s[fg].var() + s[~fg].var()))
        ax.set_title(f"d'={dp:.2f}  객체 평균 {s[fg].mean():.2f}", fontsize=8)
        ax.set_yticks([])
    fig.suptitle(f"{title} — Large의 '객체 방향'(객체 평균-배경 평균)으로 투영한 점수. 0=Large 배경, 1=Large 객체", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_6_object_axis.png", dpi=150)
    plt.close(fig)


def fig_attn(d, name, title):
    if "tf_attn" not in d:
        return
    i = int(np.flatnonzero(d["is_cond"])[0])
    gt = d["gt"][i]
    gh, gw = d["tf_attn_grid"]
    img = d["img"][i]
    size = (img.shape[1], img.shape[0])
    fg = np.array(Image.fromarray(gt.astype(np.uint8) * 255).resize((64, 64), Image.NEAREST)) > 0
    queries = []
    if fg.any():
        ys, xs = np.nonzero(fg)
        queries.append(("객체 위치", int(np.median(ys)), int(np.median(xs))))
    queries.append(("배경 위치", 8, 8))
    attn = d["tf_attn"][i].astype(np.float32)
    fig, axes = plt.subplots(1, len(queries), figsize=(4 * len(queries), 2.8))
    axes = np.atleast_1d(axes)
    for ax, (lab, y, x) in zip(axes, queries):
        a = attn[y * 64 + x].reshape(gh, gw)
        ax.imshow(img)
        ax.imshow(to_img(a / a.max(), size), cmap="jet", alpha=0.5)
        contour(ax, gt)
        ax.plot(x / 64 * size[0], y / 64 * size[1], "w*", ms=12, mec="k")
        ax.set_title(f"query = {lab} (★)")
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(f"{title} — Transformer translator 내부 attention (conditioning record, head 평균)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_5_attn.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    for path in sys.argv[1:]:
        d = load(path)
        name = Path(path).stem
        title = f"{d['case']}  ({d['direction']}, switch {d['switch']})"
        for f in (fig_stages, fig_error, fig_records, fig_scatter, fig_object_axis, fig_attn):
            f(d, name, title)
        print("done", name)


if __name__ == "__main__":
    main()
