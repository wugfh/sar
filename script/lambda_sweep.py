# =============================================================================
#  lambda_star_map.py
#  -------------------------------------------------------------------------
#  Only the argmax-PSNR regularisation parameter is kept:
#
#       lambda*(SNR, N_ele) = argmax_lambda  PSNR( X~_lambda , X )
#
#  PSNR is evaluated internally only to select the argmax; no PSNR / SSIM /
#  coherence / IRW values are stored or plotted.
#
#  Outputs (OUT_DIR):
#       lambda_star_N{n_ele}.csv   one file per N_ele (resume checkpoint)
#       lambda_star.csv            long table  (n_ele, snr, lam_star)
#       lambda_star_matrix.csv     pivot table, rows = SNR, cols = N_ele
#       lambda_star_fit.csv        lambda* = C * SNR^(-a) fit per N_ele
#       fig_lambda_star.pdf/png    lambda*(SNR) / lambda*(Bt/Bw) / exponent a
#       fig_lambda_star_map.pdf/png heat-map of log10 lambda* over (SNR, N_ele)
# =============================================================================

import os
import time
import warnings

import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import cupy as cp

from image_entropy import compute_psnr
from spectrum_recovery import (
    solve_c_based_cg_approximate,
    build_annihilating_filter,
    antenna_pattern_pr,
)

plt.rc("font", family="Times New Roman")
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['font.size'] = 14
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelsize'] = 18
warnings.filterwarnings('ignore')

cp.cuda.Device(0).use()

# =============================================================================
# 0. grids and system parameters
# =============================================================================
c0       = 3e8
BETA     = cp.deg2rad(45)
PHI      = BETA + cp.deg2rad(14.3)

B        = 2e9
Fs       = 2.5e9
Tp       = 10e-7
Kr       = B / Tp
f0       = 35e9

Nr       = 1000
df       = Fs / Nr
FREQ     = f0 + (cp.arange(Nr) - Nr // 2) * df
W_BAND   = cp.abs(FREQ - f0) < B / 2

DATA_PATH = "../fig/afscan/focus_all_100_single.mat"
OUT_DIR   = "../doc/lambda_star_map"

# ---------------------------- grids -----------------------------------------
SNR_LIST    = np.arange(5, 30.5, 5)          # 0,2,...,30 dB  (16 points)
N_ELE_LIST  = np.arange(24, 25, 2)               # 12,16,...,48   (10 points)
LAMBDA_LIST = [1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1]  # 11 points

# ---------------------------- solver ----------------------------------------
MM_TOL      = 1e-1
MM_MAX_ITER = 20
RESUME      = True          # skip N_ele already finished


# =============================================================================
# 1. helpers
# =============================================================================
_FRAME = None


def get_frame():
    """Single representative frame  x = data[H//2, :Nr]  (frequency domain)."""
    global _FRAME
    if _FRAME is None:
        raw = sio.loadmat(DATA_PATH)["focus_all"]
        row = cp.array(raw[raw.shape[0] // 2, :], dtype=cp.complex128)
        row = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(row)))
        _FRAME = row[:Nr]
    return _FRAME


def build_window(n_ele):
    """Frequency-scanning window W (normalised power pattern inside the band)."""
    a       = 0.004871409163516
    lam     = c0 / f0
    lam_g   = lam / np.sqrt(1 - (lam / (2 * a)) ** 2)
    shift_d = 2 / 3.717054305989132
    d       = lam_g / 2 + shift_d * lam_g

    P = antenna_pattern_pr(FREQ, PHI - BETA, a, d, n_ele)
    P = P ** 2
    P = P * W_BAND
    P = P / cp.sqrt(cp.sum(P ** 2))
    return P, W_BAND


def effective_bandwidth(P):
    """Eq. (3):  Bw = int|W|^2 df / |W_max|^2  (discrete sum, scale invariant)."""
    p = cp.asnumpy(cp.abs(P))
    return float(df * np.sum(p ** 2) / np.max(p) ** 2)


def make_observation(x_true, Pmat, snr_db, seed=0):
    """Y = W*X + noise, noise level defined by the median of |y_t|."""
    rng       = cp.random.default_rng(seed)
    y_clean_f = Pmat * x_true
    y_clean_t = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(y_clean_f)))
    noise_rms = cp.median(cp.abs(y_clean_t)) / (10 ** (snr_db / 20.0))
    n_t       = (rng.standard_normal(Nr) + 1j * rng.standard_normal(Nr)) \
                * (noise_rms / cp.sqrt(2.0))
    noise_f   = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(n_t)))
    return y_clean_f + noise_f


def recover_af(y, Puse, lam, lam1, order, filter_cnt,
               tol=MM_TOL, max_iter=MM_MAX_ITER):
    """Algorithm 2 (relaxed MM + PCG) for one lambda -> recovered spectrum."""
    xt, x_af = y.copy(), y.copy()
    rel, n_iter = cp.inf, 0

    while (n_iter == 0 or rel > tol) and n_iter < max_iter:
        x_pre = xt

        hy, _ = build_annihilating_filter(xt, order, 0, filter_cnt=filter_cnt)

        # (42): relaxed annihilating filter
        h_pad = cp.zeros((hy.shape[0], Nr), dtype=cp.complex128)
        h_len = min(hy.shape[1], Nr)
        h_pad[:, :h_len] = hy[:, :h_len]
        hy_fft = cp.fft.fft(h_pad, axis=1)
        hy_fft = cp.sum(cp.abs(hy_fft) ** 2 * lam1[:, None], axis=0)
        hy_fft = cp.sqrt(hy_fft)
        hy_fft = hy_fft / cp.sqrt(cp.sum(hy_fft ** 2))
        hy_relax = cp.fft.ifft(hy_fft)

        # (40): PCG sub-problem
        x_af = solve_c_based_cg_approximate(
            y, Puse, hy_relax[None, :],
            lam=cp.array([lam]), eps=0, tol=1e-8, warm_start=xt)

        xt = x_af
        n_iter += 1
        rel = cp.sqrt(cp.sum(cp.abs(xt - x_pre) ** 2)) / \
              cp.sqrt(cp.sum(cp.abs(x_pre) ** 2))

    return x_af


def psnr_of(x_est, x_ref, W):
    """PSNR used only for the argmax (out-of-band spectrum truncated)."""
    return float(cp.asarray(compute_psnr(x_est * W, x_ref)).get())


# =============================================================================
# 2. sweep one N_ele -> lambda*(SNR)
# =============================================================================
def sweep_n_ele(n_ele, t_start, n_done):
    path = os.path.join(OUT_DIR, f"lambda_star_N{int(n_ele)}.csv")
    if RESUME and os.path.exists(path):
        d = pd.read_csv(path)
        if len(d) == len(SNR_LIST):
            print(f"[skip] N_ele = {n_ele:3d} (cached, {len(d)} SNR points)")
            return d

    Puse, W = build_window(n_ele)
    bw      = effective_bandwidth(Puse)
    WEIGHT = "equal"

    x_true  = get_frame() * W

    order, filter_cnt = Nr // 2 - 1, Nr // 2
    if WEIGHT == "linear":
        lam1 = cp.arange(0, filter_cnt)
    elif WEIGHT == "sqrt":
        lam1 = cp.sqrt(cp.arange(0, filter_cnt))
    elif WEIGHT == "equal":
        lam1 = cp.ones(filter_cnt)
    lam1[0] = 0
    lam1 = cp.cumsum(lam1)
    lam1 = lam1/cp.sqrt(cp.sum(lam1**2))

    print(f"\n---- N_ele = {n_ele:3d}   Bt/Bw = {B / bw:5.2f} ----")
    rows = []
    for snr in SNR_LIST:
        # one noise realisation per SNR, identical for all lambda
        y = make_observation(x_true, Puse, snr, seed=int(97 * n_ele + 13 * snr))

        psnr = np.empty(len(LAMBDA_LIST))
        for k, lam in enumerate(LAMBDA_LIST):
            x_af = recover_af(y, Puse, lam, lam1, order, filter_cnt)
            psnr[k] = psnr_of(x_af, x_true, W)

        i    = int(np.argmax(psnr))
        edge = i in (0, len(LAMBDA_LIST) - 1)

        rows.append(dict(n_ele=int(n_ele), snr=float(snr),
                         lam_star=LAMBDA_LIST[i],
                         bt_over_bw=B / bw,
                         at_grid_edge=bool(edge)))
        pd.DataFrame(rows).to_csv(path, index=False)     # checkpoint every SNR

        flag = "  <-- grid edge" if edge else ""
        print(f"  SNR = {snr:4.0f} dB | lam* = {LAMBDA_LIST[i]:<7.1e}"
              f" PSNR* = {psnr[i]:5.2f} dB{flag}")

        n_done += 1
        el = time.time() - t_start
        if n_done > 1:
            print(f"     [ETA {el / n_done * (len(SNR_LIST) * len(N_ELE_LIST) - n_done) / 60:.1f} min]")

    return pd.DataFrame(rows)


# =============================================================================
# 3. figures
# =============================================================================
def plot_lambda_star(df, out_dir):
    n_eles = sorted(df["n_ele"].unique())
    snrs   = sorted(df["snr"].unique())
    cmap   = plt.get_cmap("viridis")
    col    = {n: cmap(i / max(1, len(n_eles) - 1)) for i, n in enumerate(n_eles)}

    fig = plt.figure(figsize=(17, 5.6))
    gs  = GridSpec(1, 3, figure=fig, wspace=0.32)
    ax1, ax2, ax3 = (fig.add_subplot(gs[0, i]) for i in range(3))

    # (a) lambda* vs SNR -----------------------------------------------------
    for n in n_eles:
        d = df[df["n_ele"] == n].sort_values("snr")
        ax1.semilogy(d["snr"], d["lam_star"], "o-", ms=4, lw=1.3,
                     color=col[n], label=f"{n}")
    ax1.set_xlabel("SNR (dB)")
    ax1.set_ylabel("$\\lambda^*$")
    ax1.set_title("(a) Optimal $\\lambda$ vs SNR")
    ax1.grid(alpha=0.3, ls="--")
    ax1.legend(fontsize=8, ncol=2, title="$N_{ele}$", title_fontsize=9)

    # (b) lambda* vs Bt/Bw ---------------------------------------------------
    show = [s for s in snrs if s in (5.0, 10.0, 15.0, 20.0, 25.0, 30.0)]
    cm2  = plt.get_cmap("plasma")
    for i, s in enumerate(show):
        d = df[df["snr"] == s].sort_values("bt_over_bw")
        ax2.semilogy(d["bt_over_bw"], d["lam_star"], "s-", ms=5, lw=1.4,
                     color=cm2(i / max(1, len(show) - 1)), label=f"{s:.0f} dB")
    ax2.set_xlabel("$B_t/B_w$")
    ax2.set_ylabel("$\\lambda^*$")
    ax2.set_title("(b) Optimal $\\lambda$ vs $B_t/B_w$")
    ax2.grid(alpha=0.3, ls="--")
    ax2.legend(fontsize=9, title="SNR", title_fontsize=9)

    # (c) exponent of lambda* ~ C * SNR^(-a) --------------------------------
    fits = []
    for n in n_eles:
        d = df[df["n_ele"] == n].sort_values("snr")
        snr_lin = 10 ** (d["snr"].values / 10.0)          # linear power ratio
        p = np.polyfit(np.log10(snr_lin), np.log10(d["lam_star"].values), 1)
        fits.append(dict(n_ele=int(n), bt_over_bw=float(d["bt_over_bw"].iloc[0]),
                         C=float(10 ** p[1]), a=float(-p[0])))
    fit_df = pd.DataFrame(fits)
    fit_df.to_csv(os.path.join(out_dir, "lambda_star_fit.csv"), index=False)

    ax3.plot(fit_df["bt_over_bw"], fit_df["a"], "kd-", ms=7, lw=1.4)
    ax3.set_xlabel("$B_t/B_w$")
    ax3.set_ylabel("exponent $a$")
    ax3.set_title("(c) $\\lambda^*\\propto$ SNR$^{-a}$")
    ax3.grid(alpha=0.3, ls="--")

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig_lambda_star.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)
    return fit_df


def plot_lambda_map(df, out_dir):
    piv = df.pivot_table(index="snr", columns="n_ele", values="lam_star")
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    x = piv.columns.values.astype(float)
    y = piv.index.values.astype(float)
    im = ax.pcolormesh(x, y, np.log10(piv.values), shading="nearest", cmap="viridis")
    for i in range(len(y)):
        for j in range(len(x)):
            ax.text(x[j], y[i], f"{piv.values[i, j]:.0e}",
                    ha="center", va="center", fontsize=7, color="w")
    ax.set_xticks(x)
    ax.set_yticks(y)
    ax.set_xlabel("$N_{ele}$")
    ax.set_ylabel("SNR (dB)")
    ax.set_title("Optimal $\\lambda^*$")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("$\\log_{10}\\lambda^*$")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig_lambda_star_map.{ext}"),
                    bbox_inches="tight", dpi=300)
    plt.close(fig)


# =============================================================================
# 4. main
# =============================================================================
def main():
    cp.cuda.Device(0).use()
    os.makedirs(OUT_DIR, exist_ok=True)

    t_start, n_done, frames = time.time(), 0, []

    for n_ele in N_ELE_LIST:
        frames.append(sweep_n_ele(n_ele, t_start, n_done))
        n_done = len(frames) * len(SNR_LIST)

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(os.path.join(OUT_DIR, "lambda_star.csv"), index=False)

    piv = df.pivot_table(index="snr", columns="n_ele", values="lam_star")
    piv.to_csv(os.path.join(OUT_DIR, "lambda_star_matrix.csv"))

    print("\n================= lambda* matrix (rows = SNR, cols = N_ele) =================")
    print(piv.to_string(float_format=lambda v: f"{v:.0e}"))

    print("\n================= edge points (argmax on the grid boundary) =================")
    edge = df[df["at_grid_edge"]]
    print("none" if edge.empty else edge.to_string(index=False))

    fit_df = plot_lambda_star(df, OUT_DIR)
    plot_lambda_map(df, OUT_DIR)

    print("\n================= lambda* = C * SNR^(-a) ===================")
    print(fit_df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))

    print(f"\nSaved to {os.path.abspath(OUT_DIR)}")
    print(f"Total elapsed: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()