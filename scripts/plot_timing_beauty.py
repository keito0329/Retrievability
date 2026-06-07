"""
Beauty データセット: 学習時間・推論時間の棒グラフ（論文用）
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ── データ定義 (単位: 分) ─────────────────────────────────────────────────────
# 実測値 (✓) vs 推定値 (est)
data = {
    # label               train_min   infer_min   train_est  infer_est
    "SASRec":            ( 8.0,        4/60,        False,    False),
    "BSARec":            ( 8.0,        4/60,        False,    False),
    "SASRec\n+DL":       (10.0,       20/60,        True,     True ),
    "BSARec\n+DL":       (10.0,       25/60,        True,     True ),
    "TIGER":             (57.0,       191.0,        False,    False),
    "LIGER":             (477.0,       4.0,         False,    True ),
    "GLoSS-1B":          (300.0,      420.0,        True,     True ),
}

labels      = list(data.keys())
train_vals  = np.array([v[0] for v in data.values()])
infer_vals  = np.array([v[1] for v in data.values()])
train_est   = [v[2] for v in data.values()]
infer_est   = [v[3] for v in data.values()]

n = len(labels)
x = np.arange(n)
width = 0.35

# ── スタイル設定 ───────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "serif",
    "font.size":        11,
    "axes.titlesize":   12,
    "axes.labelsize":   12,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
    "legend.fontsize":  10,
    "figure.dpi":       150,
    "axes.spines.top":  False,
    "axes.spines.right":False,
})

# 論文向け2色 (colorblind-safe)
C_TRAIN = "#2166ac"   # blue
C_INFER = "#d6604d"   # red-orange

fig, ax = plt.subplots(figsize=(7.5, 4.2))

# ── 棒グラフ描画 ───────────────────────────────────────────────────────────────
def draw_bars(ax, positions, values, color, is_estimated, label, width):
    """確認済みはソリッド、推定値はハッチで区別"""
    bars_solid = []
    bars_est   = []
    for i, (pos, val, est) in enumerate(zip(positions, values, is_estimated)):
        if est:
            b = ax.bar(pos, val, width,
                       color=color, alpha=0.55,
                       hatch="//", edgecolor=color, linewidth=0.8)
            bars_est.append(b)
        else:
            b = ax.bar(pos, val, width,
                       color=color, alpha=0.88,
                       edgecolor="white", linewidth=0.5)
            bars_solid.append(b)
    return bars_solid, bars_est

draw_bars(ax, x - width/2, train_vals, C_TRAIN, train_est, "Training",   width)
draw_bars(ax, x + width/2, infer_vals, C_INFER, infer_est, "Inference",  width)

# ── 線形スケール ──────────────────────────────────────────────────────────────
ax.set_ylim(0, 560)

yticks = [0, 60, 120, 180, 240, 300, 360, 420, 480, 540]
ylabels = ["0", "1 h", "2 h", "3 h", "4 h", "5 h", "6 h", "7 h", "8 h", "9 h"]
ax.set_yticks(yticks)
ax.set_yticklabels(ylabels)
ax.yaxis.grid(True, which="major", color="gray", linewidth=0.4, alpha=0.5)
ax.set_axisbelow(True)

# ── x 軸 ───────────────────────────────────────────────────────────────────────
ax.set_xticks(x)
ax.set_xticklabels(labels, ha="center")

ax.set_ylabel("Time (linear scale)", labelpad=8)
ax.set_title("Computational Cost — Beauty", pad=10)

# ── 凡例 ───────────────────────────────────────────────────────────────────────
legend_handles = [
    mpatches.Patch(facecolor=C_TRAIN, alpha=0.88, label="Training (measured)"),
    mpatches.Patch(facecolor=C_INFER, alpha=0.88, label="Inference (measured)"),
    mpatches.Patch(facecolor=C_TRAIN, alpha=0.55, hatch="//",
                   edgecolor=C_TRAIN, label="Training (estimated)"),
    mpatches.Patch(facecolor=C_INFER, alpha=0.55, hatch="//",
                   edgecolor=C_INFER, label="Inference (estimated)"),
]
ax.legend(handles=legend_handles, loc="upper left",
          framealpha=0.9, edgecolor="gray", fontsize=9)

# ── 値ラベル (棒の上) ──────────────────────────────────────────────────────────
def fmt_min(v):
    if v < 1/60:
        return f"{v*3600:.0f}s"
    if v < 1:
        return f"{v*60:.0f}s"
    if v < 60:
        return f"{v:.0f}m"
    return f"{v/60:.1f}h"

for i, (tv, iv) in enumerate(zip(train_vals, infer_vals)):
    ax.text(i - width/2, tv + 6, fmt_min(tv),
            ha="center", va="bottom", fontsize=7.5, color=C_TRAIN, fontweight="bold")
    ax.text(i + width/2, iv + 6, fmt_min(iv),
            ha="center", va="bottom", fontsize=7.5, color=C_INFER, fontweight="bold")

# ── GLoSS に "est." 注釈 ───────────────────────────────────────────────────────
ax.annotate("* estimated", xy=(1, 0), xycoords="axes fraction",
            xytext=(-4, 4), textcoords="offset points",
            ha="right", va="bottom", fontsize=8, color="gray",
            style="italic")

plt.tight_layout()
out = "figures/timing_beauty_linear.pdf"
plt.savefig(out, bbox_inches="tight")
plt.savefig(out.replace(".pdf", ".png"), bbox_inches="tight", dpi=200)
print(f"Saved: {out}")
