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
# METHODS = ["Alg 1", "Alg 2", r"$\ell_1$", "TV", "Y"]
METHODS = [r"$i$", r"$1$", r"$i^{\frac{1}{2}}$", r"$i^2$", r"$i^{-\frac{1}{2}}$", r"$i^{-1}$", "Y"]
COLOR = {METHODS[1]: "#D55E00", METHODS[0]: "#E69F00", METHODS[2]: "#0072B2",
         METHODS[3]: "#009E73", METHODS[4]: "#CC79A7", METHODS[5]: "#56B4E9", METHODS[6]: "#8C8C8C"}
LW    = {METHODS[1]: 1.2, METHODS[0]: 1.2, METHODS[2]: 1.2, METHODS[3]: 1.2, METHODS[4]: 1.4, METHODS[5]: 1.2, METHODS[6]: 1.2}
LS    = {METHODS[1]: (0, (1, 2)),  METHODS[0]: "--", METHODS[2]: "--", METHODS[3]: "-.", METHODS[4]: "-", METHODS[5]: (0, (1, 2)), METHODS[6]: (0, (1, 2))}



# 绘制顺序：先画"最不重要"的，本文方法最后画 → 永远在最上层
DEG = [r"Bt/Bw=4.1", r"Bt/Bw=8.3", r"Bt/Bw=12.5", r"Bt/Bw=16.6"]
snr = np.array([5, 10, 15, 20, 25, 30])
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharex=True)

data_path = "F:/sar/doc/Manuscript/signal on fsar/distribute_weight"


mertics = ["coherence_results", "psnr_results", "ssim_results"]
matric_labels = ["Coherence", "PSNR (dB)", "SSIM"]
N_ele = [24]

res = {}


csv_col = [ "linear", "proposed", "sqrt", "square", "neg_sqrt", "neg_linear", "y"]

for s in snr:
    for N in N_ele:
        for metric in mertics:
            results = pd.read_csv(f"{data_path}/{metric}_{s}_{N}.csv")
            for col in csv_col:
                res[(s, N, METHODS[csv_col.index(col)], metric)] = np.mean(results[col].values)
                print(f"snr={s}, N_ele={N}, method={METHODS[csv_col.index(col)]}, {metric}: mean ={np.mean(results[col].values):.4f}, std ={np.std(results[col].values):.4f}")

N_ele = 24
for ax, metric in zip(axes, mertics):
    for m in METHODS:
        ax.tick_params(axis="y", which="both", labelleft=True, left=True)
        ax.minorticks_on()
        ax.tick_params(axis="both",  which = "both",direction="in")
        ax.plot(snr, [res[(s, N_ele, m, metric)] for s in snr], color=COLOR[m], lw=LW[m], ls=LS[m],
                marker="o", ms=3.2, mfc="white", mew=1.0,
                label=m, zorder=5 if m == "Proposed" else 3)
        # ax.set_title(DEG[N_ele//12-1], loc="left", fontsize=10, pad=8)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel(matric_labels[mertics.index(metric)])
        ax.grid(True, alpha=0.22)
        ax.text(0.035, 0.95, DEG[N_ele//12-1], transform=ax.transAxes, ha="left", va="top", fontsize=12, color="0.15", zorder=10, fontweight="bold")
h, l = axes[0].get_legend_handles_labels()
order = [l.index(m) for m in METHODS]          # 图例按性能排序，不按绘制序
fig.legend([h[i] for i in order], [l[i] for i in order],
           loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.1))
plt.tight_layout()
plt.savefig(f"{mertics[1]}_weight.pdf", bbox_inches="tight", dpi = 1000)