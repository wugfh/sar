import numpy as np
import cupy as cp
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import warnings
import scipy.interpolate as interpolate
import pandas as pd
import tv
import time
import scipy.io as sio
from image_entropy import compute_psnr, ssim_1d, coherence

plt.rc("font", family="Times New Roman")
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['font.size'] = 14
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelsize'] = 18
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
warnings.filterwarnings('ignore')
cp.cuda.Device(0).use()

def hankel_to_signal(H):
    """
    反对角线平均：Hankel 矩阵 (R, C) -> 一维信号 (N = R+C-1)
    """
    R, C = H.shape
    N = R + C - 1
    # 1) 每条反对角线上的元素个数：cnt[n] = min(n+1, R, C, N-n)
    n = cp.arange(N)
    cnt = cp.minimum(cp.minimum(n + 1, R), cp.minimum(C, N - n))
    cnt = cnt.astype(H.real.dtype, copy=False)
    # 2) 反对角线编号 i+j（和构造 H 时用的是同一个 idx）
    idx = (cp.arange(R, dtype=cp.int64)[:, None] +
           cp.arange(C, dtype=cp.int64)[None, :]).ravel()
    # 3) 一次性分段求和（GPU 上很快）
    flat = H.ravel()
    if cp.iscomplexobj(flat):
        s = (cp.bincount(idx, weights=flat.real, minlength=N) +
             1j * cp.bincount(idx, weights=flat.imag, minlength=N))
    else:
        s = cp.bincount(idx, weights=flat, minlength=N)
    return (s / cnt).astype(H.dtype, copy=False)

def shrink(signal, M, k_start, k_end):
    N = len(signal)
    signal_pad = signal
    # signal_pad = cp.zeros(N+M, dtype=complex)
    # off = (N + M) // 2 - N // 2
    # signal_pad[off:off + N] = signal
    H_rows = N-M
    # ---------- 向量化 Hankel：
    idx = cp.arange(H_rows)[:, None] + cp.arange(M + 1)[None, :]   # (H_rows, M+1)
    # idx = (idx-M)*(idx>=M)+idx*(idx<M)  # 防止索引越界
    H_mat = signal_pad[idx]                                   


    U, S, Vh = cp.linalg.svd(H_mat, full_matrices=False)
    S[k_start:k_end] = 0
    H_mat_new = U @ cp.diag(S) @ Vh
    return hankel_to_signal(H_mat_new)





def build_annihilating_filter(signal, M, thresh, filter_cnt = None, return_raw = False):
    N = len(signal)
    signal_pad = signal
    # signal_pad = cp.zeros(N+M, dtype=complex)
    # off = (N + M) // 2 - N // 2
    # signal_pad[off:off + N] = signal
    H_rows = N-M
    # ---------- 向量化 Hankel：
    idx = cp.arange(H_rows)[:, None] + cp.arange(M + 1)[None, :]   # (H_rows, M+1)
    # idx = (idx-M)*(idx>=M)+idx*(idx<M)  # 防止索引越界
    H_mat = signal_pad[idx]                                   


    U, S, Vh = cp.linalg.svd(H_mat, full_matrices=False)
    if return_raw == False:
        S = S/cp.max(S)
    S = 20 * cp.log10(S)
    h1 = Vh[-1, :]
    h2 = Vh[-2, :]

    if filter_cnt is None:
        return Vh[S < thresh, :], S
    else:
        return Vh[-filter_cnt:, :], S

def antenna_pattern_pr(f, doa, a, d, N_elem):
    c0 = 3e8
    lam_now = c0 / f
    # waveguide wavelength
    sin_arg = lam_now / (2 * a)
    sin_arg = cp.clip(sin_arg, 0, 0.999)        # stay below cutoff
    lam_g = lam_now / cp.sqrt(1 - sin_arg**2)

    # inter‑element phase progression
    u1 = (2 * cp.pi / lam_now) * d * cp.sin(doa) \
    - (2 * cp.pi / lam_g) * (d - lam_g / 2)

    # Dirichlet kernel (15 elements)
    pr = cp.sin(N_elem * u1 / 2) / (N_elem * cp.sin(u1 / 2))
    pr = cp.nan_to_num(pr, nan=1.0)             # lim_{u1→0} = 1
    return pr

def spec2ir(spec):
    return cp.abs(cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(spec))))
def n3db(spec):
    """|IFFT| 主峰 -3dB 宽度（采样点数），只数主峰所在的一段"""
    a = spec2ir(spec); a = a/cp.max(a)

    idx = int(cp.argmax(a))
    m   = cp.asnumpy(a > 1/cp.sqrt(2))
    lo = hi = idx
    while lo > 0       and m[lo-1]: lo -= 1
    while hi < m.size-1 and m[hi+1]: hi += 1
    return float(hi - lo + 1)

def win_enbw(spec, freq_up):
    energy_spec = cp.trapz(cp.abs(spec)**2, freq_up)
    max_energy = cp.max(cp.abs(W))
    return energy_spec/max_energy

def win_3db_bw(spec, freq_up):
    """3dB 带宽"""
    spec = cp.abs(spec)
    spec = spec/cp.max(spec)
    idx = cp.where(spec > 1/cp.sqrt(2))[0]
    if len(idx) == 0:
        return 0
    else:
        return float(freq_up[idx[-1]] - freq_up[idx[0]])

if __name__ == "__main__":
    c0 = 3e8
    # --- Geometry (from fscan.py) ---
    beta     = cp.deg2rad(45)         # antenna mounting angle
    phi      = beta + cp.deg2rad(14.3)  # swath centre look angle
    H_plat   = 3e3                    # platform height [m]
    theta_c  = cp.deg2rad(0)          # squint angle

    # --- Waveform (from fscan.py) ---
    B        = 2e9                    # bandwidth [Hz]
    Fs       = 2.5e9                # sampling rate
    Tp       = 10e-7                  # pulse width [s] (from BeamScan)
    Kr       = B / Tp                 # chirp rate [Hz/s]
    f0       = 35e9 
    # --- Derived ---
    Nr       = int(cp.ceil(Fs * Tp))   
    Nr       = 3000
    print("Nr:{}".format(Nr))
    Tr       = Nr / Fs                     # pulse duration [s]
    df       = Fs / Nr                      # frequency resolution
    freq     = f0 + (cp.arange(Nr) - Nr // 2) * df   # frequency axis [Hz]
    N_inband = int(cp.ceil(B / df))         # samples inside bandwidth



    a = 0.004871409163516
    lambda_ = c0/f0
    lambda_g=lambda_/np.sqrt(1-(lambda_/(2*a))**2)
    shift_d = 2/3.717054305989132
    d = lambda_g/2 +shift_d* lambda_g
    print("d:{}".format(d))
    P2 = antenna_pattern_pr(freq, phi-beta, 0.004871409163516, d, 24)**2
    # P2 = P2 ** 2
    W = cp.abs(freq - f0) < Fs/2
    P2 = P2 * W
    P2 = P2/cp.sqrt(cp.sum(P2**2))

    N_ele = 48
    uprate = 1/0.2896
    freq_up = f0 + (cp.arange(Nr*uprate) - Nr*uprate // 2) * df
    P2_up = antenna_pattern_pr(freq_up, phi-beta, 0.004871409163516, d, N_ele)**2
    P2_up = (P2_up)/cp.max(cp.abs(P2_up))
    Bw_p2 = win_enbw(P2_up, freq_up)
    Bw_ref = win_enbw(cp.abs(freq_up - f0) < B/2, freq_up)
    print("Bw of P2: {:.3f}".format(Bw_p2/1e9))
    print("Bw of reference: {:.3f}".format(Bw_ref/1e9))
    print("ratio of B: {:.3f}".format(Bw_ref/Bw_p2))


    
    uprate = 100
    freq_up = f0 + (cp.arange(Nr*uprate) - Nr*uprate // 2) * df
    P2_up = antenna_pattern_pr(freq_up, phi-beta, 0.004871409163516, d, N_ele)**2
    P2_up = (P2_up)/cp.max(cp.abs(P2_up))
    P2_up = P2_up*(cp.abs(freq_up - f0) < B/2)
    width = n3db(P2_up)
    ref_width = n3db(cp.abs(freq_up - f0) < B/2)
    print("ratio of width: {:.3f}".format(width/ref_width))

    freq_up = f0 + (cp.arange(Nr*uprate) - Nr*uprate // 2) * (df/uprate)
    P2_up = antenna_pattern_pr(freq_up, phi-beta, 0.004871409163516, d, N_ele)**2
    P2_up = (P2_up)/cp.max(cp.abs(P2_up))
    P2_up = P2_up*(cp.abs(freq_up - f0) < B/2)
    bw_3db = win_3db_bw(P2_up, freq_up)
    ref_3db = win_3db_bw(cp.abs(freq_up - f0) < B/2, freq_up)
    print("3dB Bw of P2: {:.3f}".format(bw_3db/1e9))
    print("3dB Bw of reference: {:.3f}".format(ref_3db/1e9))
    print("ratio of B: {:.3f}".format(ref_3db/bw_3db))

            

    P_dB = 20 * cp.log10(cp.abs(P2) + 1e-30)

    rng = cp.random.default_rng(42)

    # 4.2  Point targets  (sinusoids in frequency domain)
    n_pts =  1
    tau_pts = cp.linspace(-Nr/Fs/2.5, Nr/Fs/2.5, n_pts)  
    # tau_pts = cp.array([-6/B, 0, 8/B])
    tau = cp.arange(-Nr/2, Nr/2)*1/Fs  # time axis [s]
    Kr = B / Tp
    amp_pts = cp.ones(n_pts, dtype=complex)
    x_sparse = cp.zeros(Nr, dtype=complex)
    W = cp.abs(freq - f0) < B/2

    match_chirp = False
    real_data = False

    for k in range(n_pts):
        if match_chirp:
            x_sparse += amp_pts[k] * cp.exp(-1j * cp.pi * Kr * (tau - tau_pts[k])**2)
        else:
            x_sparse += amp_pts[k] * cp.exp(-1j * 2 * cp.pi * freq * tau_pts[k])

    if match_chirp:
        x_true = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(x_sparse)))
    else:
        x_true = x_sparse

    x_clean = x_true

    y_clean_f = P2 * x_true
    x_clean_f = x_clean.copy()

    if match_chirp:
        Hm = cp.exp(-1j * cp.pi * (freq - f0) ** 2 / Kr)
    else:
        Hm = None

    y_clean_final = y_clean_f * Hm if Hm is not None else y_clean_f
    y_clean_t = cp.fft.ifftshift(
        cp.fft.ifft(cp.fft.ifftshift(y_clean_final))
    )

    y = y_clean_f



    if match_chirp:
        y = y * Hm
        x_true = x_true * Hm
        y_clean = y_clean_f * Hm
        x_clean = x_clean_f * Hm
    else:
        y_clean = y_clean_f
        x_clean = x_clean_f
    # 最终频域噪声，后面 noise_floor 会用到
    noise = y - y_clean

    order = Nr//2-1
    filter_order = order

    shrink_num = 3

    x_shrink = cp.zeros((shrink_num, Nr), dtype=complex)

    for i in range(shrink_num):
        left = i*n_pts
        right = (i+1)*n_pts
        if left > n_pts//2:
            x_shrink[i, :] = shrink(y, filter_order, 0, left)
        else:
            x_shrink[i, :] = y
        x_shrink[i, :] = shrink(x_shrink[i, :], filter_order, right, filter_order+1)
        print("max:{}, left: {}, right: {}".format(cp.max(cp.abs(x_shrink[i, :])), left, right))

    x_af = shrink(y, filter_order, 2*n_pts, filter_order+1)

    _, Sy = build_annihilating_filter(y, order, 0)

    _, Saf = build_annihilating_filter(x_af, order, 0)

    _, S_xt = build_annihilating_filter(x_true, order, 0)
    
    plt.figure(figsize=(10, 3))
    # plt.plot(((Saf).get()), label = "Alg 2")
    plt.plot(((10**(Sy[:12]/20)).get()), label = r"Y", marker = "o", markersize = 5)
    plt.plot(((10**(S_xt[:12]/20)).get()), label = r"X", marker = "s", markersize = 5)
    # plt.plot(20*np.log10((S_clean).get()), label = "singular values of y_clean")
    plt.legend(loc="best")
    plt.xlabel('Singular value index'); plt.ylabel('Magnitude')
    plt.grid(alpha=0.3)
    # plt.ylim([-50, 0])
    plt.savefig("../fig/spectrum_recovery/singular_values.svg", dpi=300)

    f_GHz = (freq/1e9)

    Pshow = cp.abs(antenna_pattern_pr(freq, phi-beta, 0.004871409163516, d, 13))
    # Pshow = Pshow ** 2
    Pshow = Pshow/cp.max(cp.abs(Pshow))

    P2 = P2/cp.max(cp.abs(P2))
    fig = plt.figure(figsize=(10, 3))
    ax = fig.gca()
    # plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(y)/cp.max(cp.abs(y))+1e-30).get(), label='Y')
    # plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(P2)+1e-30).get(), label=f'$N = 24$')
    plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(x_af)/cp.max(cp.abs(x_af))+1e-30).get(), label='Truncated  Y')
    plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(Pshow)+1e-30).get(), label=f'$N = 13$')
    ax.minorticks_on()
    ax.tick_params(which='major', direction='in')
    ax.tick_params(which='minor', direction='in')
    plt.legend(loc = "upper right")
    plt.xlabel('Frequency / GHz', fontsize=18); plt.ylabel('Magnitude (dB)', fontsize=18)
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # plt.subplot(3,1,2)
    # plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(x_af)/cp.max(cp.abs(x_af))+1e-30).get(), label='Shrinked Y')
    # plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(Pshow)+1e-30).get(), label=f'$N = 13$')
    # plt.legend()
    # plt.xlabel('Frequency / GHz', fontsize=27); plt.ylabel('Magnitude (dB)', fontsize=27)
    # plt.ylim([-60, 0])
    # plt.grid(alpha=0.3)

    # plt.subplot(3,1,3)
    # x_true = x_true/cp.max(cp.abs(x_true))
    # plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(x_true)+1e-30).get(), label='X')
    # plt.legend(loc = "upper right", prop={'size': 21})
    # plt.xlabel('Frequency / GHz', fontsize=27); plt.ylabel('Magnitude (dB)', fontsize=27)
    # plt.ylim([-60, 0])
    # plt.grid(alpha=0.3)
    # plt.tight_layout()
    plt.savefig("../fig/spectrum_recovery/spectrum_recovery_freq.pdf", dpi=300)





    upsample = 16
    pad_y = cp.zeros(Nr*upsample, dtype=complex)
    pad_y[Nr*upsample//2-Nr//2:Nr*upsample//2+Nr//2] = y

    pad_xaf = cp.zeros(Nr*upsample, dtype=complex)
    pad_xaf[Nr*upsample//2-Nr//2:Nr*upsample//2+Nr//2] = x_af

    pad_x_true = cp.zeros(Nr*upsample, dtype=complex)
    pad_x_true[Nr*upsample//2-Nr//2:Nr*upsample//2+Nr//2] = x_true

    pad_x_shrink = cp.zeros((shrink_num, Nr*upsample), dtype=complex)

    for i in range(shrink_num):
        pad_x_shrink[i, Nr*upsample//2-Nr//2:Nr*upsample//2+Nr//2] = x_shrink[i]

    y = pad_y
    x_af = pad_xaf
    x_shrink = pad_x_shrink

    x_true = pad_x_true



    y_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(y)))
    xaf_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_af)))

    x_true_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_true)))

    original_len = Nr
    x_shrink_ifft = cp.zeros((shrink_num, Nr*upsample), dtype=complex)
    for i in range(shrink_num):
        x_shrink_ifft[i, :] = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_shrink[i, :])))
        x_shrink_ifft[i] = x_shrink_ifft[i][x_shrink_ifft[i].shape[0]//2 - original_len*upsample//2 : x_shrink_ifft[i].shape[0]//2 + original_len*upsample//2]

    xaf_ifft = xaf_ifft[xaf_ifft.shape[0]//2 - original_len*upsample//2 : xaf_ifft.shape[0]//2 + original_len*upsample//2]
   
    x_true_ifft = x_true_ifft[x_true_ifft.shape[0]//2 - original_len*upsample//2 : x_true_ifft.shape[0]//2 + original_len*upsample//2]

    y_ifft = y_ifft[y_ifft.shape[0]//2 - original_len*upsample//2 : y_ifft.shape[0]//2 + original_len*upsample//2]

    y_ifft = y_ifft/cp.max(cp.abs(y_ifft))
    xaf_ifft = xaf_ifft/cp.max(cp.abs(xaf_ifft))
    x_true_ifft = x_true_ifft/cp.max(cp.abs(x_true_ifft))



    plt.figure(figsize=(8, 12))
    plt.subplot(3,1,1)
    plt.plot(20*cp.log10(cp.abs(y_ifft)+1e-30).get(), label='y')
    plt.legend(loc = "upper right")
    plt.xlabel('Sample index'); plt.ylabel('Magnitude (dB)')
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    plt.subplot(3,1,2)
    # for i in range(blk_num):
    #     plt.axvline(x = xaf_ifft.shape[0]/blk_num*(i+1), color = "red")
    plt.plot(20*cp.log10(cp.abs(xaf_ifft)+1e-30).get(), label='x_mm')

    plt.legend(loc = "upper right")
    plt.xlabel('Sample index'); plt.ylabel('Magnitude (dB)')
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
   
    plt.subplot(3,1,3)
    plt.plot(20*cp.log10(cp.abs(x_true_ifft)+1e-30).get(), label='x_true')
    plt.legend(loc = "upper right")
    plt.xlabel('Sample index'); plt.ylabel('Magnitude (dB)')
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("../fig/spectrum_recovery/spectrum_recovery_ifft.png", dpi=300)


    if real_data == False:
       
        # max_pos = 25000
        obsersed_len = 300
        max_pos = cp.argmax(cp.abs(x_true_ifft[obsersed_len:-obsersed_len]))
        x_shrink_ifft_point = cp.zeros((shrink_num, obsersed_len), dtype=complex)
        max_pos = max_pos + obsersed_len 
        y_ifft = y_ifft[max_pos-obsersed_len//2:max_pos+obsersed_len//2]
        xaf_ifft = xaf_ifft[max_pos-obsersed_len//2:max_pos+obsersed_len//2]
        x_true_ifft = x_true_ifft[max_pos-obsersed_len//2:max_pos+obsersed_len//2]
        for i in range(shrink_num):
            x_shrink_ifft_point[i, :] = x_shrink_ifft[i, max_pos-obsersed_len//2:max_pos+obsersed_len//2]
        x_shrink_ifft_point = x_shrink_ifft_point/cp.abs(x_shrink_ifft_point).max()

    y_ifft = y_ifft/cp.max(cp.abs(y_ifft))
    xaf_ifft = xaf_ifft/cp.max(cp.abs(xaf_ifft))
    x_true_ifft = x_true_ifft/cp.max(cp.abs(x_true_ifft))


    x_af = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(xaf_ifft)))
    x_true = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(x_true_ifft)))
    y = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(y_ifft)))


    def plot_results(y_ifft, x_true_ifft, x_ifft, method):
        method_label = method
        if method == "l1":
            # method_label = r"$\ell_1$-norm"
            method_label = r"Fixed rank shrinkage"
        if method == "l2":
            method_label = r"$\ell_2$-norm"
        plt.figure(figsize=(10, 3))
        plt.plot((cp.abs(y_ifft)+1e-30).get(), label='All groups combined', linewidth=1.5, linestyle='dashed', color = "orange", alpha = 0.5)
        plt.plot((cp.abs(x_true_ifft)+1e-30).get(), label='Full bandwidth', linestyle='dashed', linewidth=1.5, color = "green", alpha = 0.5)
        if x_ifft.ndim == 1:
            plt.plot((cp.abs(x_ifft)+1e-30).get(), label=method_label, linewidth=1)
        else:
            labels = ["Group 3", "Groups 2 & 4", "Groups 1 & 5"] 
            # color_list = plt.cm.jet(np.linspace(0, 1, x_ifft.shape[0]))
            color_list = ["#B85450", "#6C8EBF", "#9673A6"]
            for i in range(x_ifft.shape[0]):
                plt.plot((cp.abs(x_ifft[i])+1e-30).get(), linewidth=2, color = color_list[i], label=labels[i])
        plt.legend(loc = "upper right")
        plt.xlabel('Sample index'); plt.ylabel('Magnitude')
        # plt.ylim([-60, 0])
        plt.grid(alpha=0.3)
        ax = plt.gca()
        ax.set_axis_off()
        plt.tight_layout()
        # plt.savefig(f"../fig/spectrum_recovery/1-d_point_{method}.pdf", dpi=300)
        plt.savefig(f"../fig/spectrum_recovery/spectrum_recovery.svg", dpi=300)

    if real_data == False:
        for i in range(3):
            if i == 0:
                plot_results(y_ifft, x_true_ifft, cp.squeeze(x_shrink_ifft_point), "Proposed")

