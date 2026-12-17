import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import rcParams
rcParams.update({
    "font.size": 18,
    "font.family": "Times New Roman",
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
})
METHODS = ["Alg 1", "Alg 2", r"$\ell_1$", "TV", "Y"]
COLOR = {"Alg 2": "#D55E00", "Alg 1": "#E69F00", r"$\ell_1$": "#0072B2",
         "TV": "#009E73", "Y": "#8C8C8C"}
LW    = {"Alg 1": 2.2, "Alg 2": 2.2, r"$\ell_1$": 1.4, "TV": 1.4, "Y": 1.2}
LS    = {"Alg 2": "-",  "Alg 1": "--", r"$\ell_1$": "--", "TV": "-.", "Y": (0, (1, 2))}
# 绘制顺序：先画"最不重要"的，本文方法最后画 → 永远在最上层
DEG = [r"Bt/Bw=4.1", r"Bt/Bw=8.3", r"Bt/Bw=12.5", r"Bt/Bw=16.6"]
snr = np.array([5, 10, 15, 20, 25, 30])
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharex=True, sharey=True)

data_path = "F:/sar/doc/Manuscript/signal on fsar/distribute_all/distribute_sim"


mertics = ["coherence_results", "psnr_results", "ssim_results"]
matric_labels = ["Coherence", "PSNR (dB)", "SSIM"]
N_ele = [12, 24, 36, 48]

res = {}

metric = mertics[1]
ylabel = matric_labels[mertics.index(metric)]

csv_col = ["proposed_ac", "proposed", "l1", "tv", "y"]

for s in snr:
    for N in N_ele:
        results = pd.read_csv(f"{data_path}/{metric}_{s}_{N}.csv")
        for col in csv_col:
            res[(s, N, METHODS[csv_col.index(col)])] = np.mean(results[col].values)
            print(f"snr={s}, N_ele={N}, method={METHODS[csv_col.index(col)]}, {metric} std ={np.std(results[col].values):.4f}")

for ax, N_ele in zip(axes, N_ele):
    for m in METHODS:
        ax.tick_params(axis="y", which="both", labelleft=True, left=True)
        ax.minorticks_on()
        ax.tick_params(axis="both",  which = "both",direction="in")
        ax.plot(snr, [res[(s, N_ele, m)] for s in snr], color=COLOR[m], lw=LW[m], ls=LS[m],
                marker="o", ms=3.2, mfc="white", mew=1.0,
                label=m, zorder=5 if m == "Proposed" else 3)
        # ax.set_title(DEG[N_ele//12-1], loc="left", fontsize=10, pad=8)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.22)
        ax.text(0.035, 0.95, DEG[N_ele//12-1], transform=ax.transAxes, ha="left", va="top", fontsize=12, color="0.15", zorder=10, fontweight="bold")
h, l = axes[0].get_legend_handles_labels()
order = [l.index(m) for m in METHODS]          # 图例按性能排序，不按绘制序
fig.legend([h[i] for i in order], [l[i] for i in order],
           loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.1))
plt.tight_layout()
plt.savefig(f"{metric}.pdf", bbox_inches="tight", dpi = 1000)