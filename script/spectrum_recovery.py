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
warnings.filterwarnings('ignore')
cp.cuda.Device(0).use()


def solve_c_based_cg_approximate(Y, P, h, lam, eps=1e-8,
                     max_iter=30000, tol=1e-6, warm_start=None):
    N = len(P)
    dtype = Y.dtype
    h_pad = cp.zeros((h.shape[0], N), dtype=dtype)
    h_len = min(h.shape[1], N)
    h_pad[:, :h_len] = cp.asarray(h[:, :h_len])

    H_f = cp.fft.fft(h_pad, axis=1)            # C 的特征值
    H = cp.abs(H_f) ** 2              # C^H·C 的特征值 = |H(ω)|²
    P_sq = P ** 2
    mu = float(cp.mean(P_sq))          # T. Chan 最优参数

    temp = lam[0]*H[0, :]
    for i in range(1, h.shape[0]):
        temp += lam[i] * H[i, :]
    inv_M_denom = 1.0 / (mu + eps + temp)   # 用于 M_circ^{-1}
    # ---- 矩阵向量乘 A @ v (O(N log N)) ----
    def matvec(v):
        out = P_sq * v
        w_f = cp.fft.fft(v)  
        u = cp.fft.ifft(H * w_f, axis=1)  # (h.shape[0], N)   
        u = cp.sum(lam[:, None] * u, axis=0)  # (N,)       
        out += u
        out += eps * v        
        return out
    # ---- 预条件子 M⁻¹ @ v ----
    def precond(v):
        v_f = cp.fft.fft(v)
        return cp.fft.ifft(inv_M_denom * v_f)           # (M,N)
    # ---- 右端项 b = P ⊙ Y ----
    b = P * Y
    # ---- 初值 (热启动或零) ----
    if warm_start is not None:
        X = warm_start.astype(dtype).copy()
    else:
        X = cp.zeros(N, dtype=dtype)
    # ---- 预条件共轭梯度 (PCG) ----
    r = b - matvec(X)
    z = precond(r)
    p = z.copy()
    rz_old = cp.real(cp.vdot(r, z))
    b_norm_sq = cp.real(cp.vdot(b, b))
    tol_sq = max(tol ** 2 * b_norm_sq, 1e-30)
    for iteration in range(max_iter):
        Ap = matvec(p)
        pAp = cp.real(cp.vdot(p, Ap))
        if pAp <= 1e-30:          # 数值保护
            break
        alpha = rz_old / pAp
        X += alpha * p
        r -= alpha * Ap
        r_norm_sq = cp.real(cp.vdot(r, r))
        if r_norm_sq < tol_sq:
            # print(f"PCG converged in {iteration+1} iterations (residual norm²={r_norm_sq:.2e})")
            break
        z = precond(r)
        rz_new = cp.real(cp.vdot(r, z))
        beta = rz_new / rz_old
        p = z + beta * p
        rz_old = rz_new
        if iteration == max_iter - 1:
            print(f"PCG reached max iterations ({max_iter}) with residual norm²={r_norm_sq:.2e}")
    return X

def solve_c_based_cg(Y, P, h, lam, eps=1e-8, max_iter=30000, tol=1e-6,
                     warm_start=None, use_hankel=True, K_filter=None):
    N     = len(P)
    dtype = Y.dtype
    nf    = int(h.shape[0])
    K     = min(int(h.shape[1]) if K_filter is None else int(K_filter), N)
    L     = N - K + 1                       # 有效段长 = Hankel 行数
    # ---------- 预计算（只做一次） ----------
    h_pad = cp.zeros((nf, N), dtype=dtype)
    h_pad[:, :K] = (cp.asarray(h[:, :K]))
    H_f    = cp.fft.fft(h_pad, axis=1)      # ĥ_k
    conjHf = cp.conj(H_f)
    H2     = H_f.real**2 + H_f.imag**2      # |ĥ_k|²
    lam_c  = cp.asarray(lam, dtype=cp.float64).reshape(-1)
    lam_c  = cp.broadcast_to(lam_c, (nf,)).astype(dtype)
    Ssym   = cp.sum(lam_c[:, None] * H2, axis=0)          # 合并符号 Σλ|ĥ|²
    P_sq  = P ** 2
    mu    = float(cp.mean(P_sq))
    scale = (L / N) if use_hankel else 1.0                # Chan 最优循环
    inv_M_denom = 1.0 / (mu + scale * Ssym + eps)
    buf = cp.empty((nf, N), dtype=dtype)                  # 复用缓冲
    def matvec(v):
        w_f = cp.fft.fft(v)                               # ① 1 × FFT_N
        if use_hankel:
            cp.multiply(conjHf, w_f, out=buf)             #    p = conj(ĥ)·x̂
            c = cp.fft.ifft(buf, axis=1)                  # ② nf × FFT_N
            c[:, L:] = 0.0                                #    S^T S（原地，零分配）
            c *= lam_c[:, None]
            Cf = cp.fft.fft(c, axis=1)                    # ③ nf × FFT_N
            Cf *= H_f                                     #    原地
            y = cp.fft.ifft(Cf.sum(axis=0))               # ④ 1 × FFT_N
        else:
            y = cp.fft.ifft(Ssym * w_f)                   #    2 × FFT_N 搞定
        y += P_sq * v
        y += eps * v
        return y
    def precond(v):
        return cp.fft.ifft(inv_M_denom * cp.fft.fft(v))
    b = P * Y
    X = warm_start.astype(dtype).copy() if warm_start is not None else cp.zeros(N, dtype=dtype)
    r = b - matvec(X); z = precond(r); p = z.copy()
    rz_old = cp.real(cp.vdot(r, z))
    tol_sq = max(tol**2 * cp.real(cp.vdot(b, b)), 1e-30)
    for it in range(max_iter):
        Ap  = matvec(p)
        pAp = cp.real(cp.vdot(p, Ap))
        if pAp <= 1e-30: break
        alpha = rz_old / pAp
        X += alpha * p; r -= alpha * Ap
        if cp.real(cp.vdot(r, r)) < tol_sq: break
        z = precond(r)
        rz_new = cp.real(cp.vdot(r, z))
        p = z + (rz_new / rz_old) * p
        rz_old = rz_new
    return X

def solve_c_based_cg_batch(Y, P, h, lam, eps=1e-8,
                           max_iter=30000, tol=1e-6, warm_start=None):
    """
    Y:   (B, N) 批量频谱
    P:   (N,)   窗函数
    h:   (B, K, L) 逐行零化滤波器（build_annihilating_filter_batch_* 的返回）
    lam: 标量 / (K,) / (B, K) 各滤波器权重
    """
    B, N = Y.shape
    dtype = Y.dtype
    K = h.shape[1]
    L = min(h.shape[2], N)

    h_pad = cp.zeros((B, K, N), dtype=dtype)              # 居中补零
    s0 = N // 2 - L // 2
    h_pad[:, :, s0:s0 + L] = h[:, :, :L]
    H = cp.abs(cp.fft.fft(h_pad, axis=-1)) ** 2           # |H(ω)|² : (B,K,N)

    lam = cp.asarray(lam)
    if lam.ndim == 0:
        lam = lam * cp.ones((1, 1), dtype=lam.dtype)
    elif lam.ndim == 1:
        lam = lam.reshape(1, K)
    lam = cp.broadcast_to(lam, (B, K))

    P_sq = P ** 2
    mu = float(cp.mean(P_sq))                             # T. Chan 最优参数
    inv_M_denom = 1.0 / (mu + eps + cp.sum(lam[:, :, None] * H, axis=1))   # (B,N)

    def matvec(v):
        out = P_sq * v
        w_f = cp.fft.fft(v, axis=-1)                      # (B,N)
        u = cp.fft.ifft(H * w_f[:, None, :], axis=-1)     # (B,K,N)
        out += cp.sum(lam[:, :, None] * u, axis=1)
        out += eps * v
        return out

    def precond(v):
        return cp.fft.ifft(inv_M_denom * cp.fft.fft(v, axis=-1), axis=-1)

    b = P * Y
    X = (warm_start.astype(dtype).copy() if warm_start is not None
         else cp.zeros((B, N), dtype=dtype))
    r = b - matvec(X)
    z = precond(r)
    p = z.copy()
    rz_old = cp.real(cp.sum(cp.conj(r) * z, axis=1))
    b_norm_sq = cp.real(cp.sum(cp.conj(b) * b, axis=1))
    tol_sq = cp.maximum(tol ** 2 * b_norm_sq, 1e-30)
    active = cp.ones(B, dtype=bool)
    for iteration in range(max_iter):
        if not cp.any(active):
            break
        Ap = matvec(p)
        pAp = cp.real(cp.sum(cp.conj(p) * Ap, axis=1))
        safe = active & (pAp > 1e-30)
        alpha = cp.where(safe, rz_old / cp.maximum(pAp, 1e-30), 0.0)
        X += alpha[:, None] * p
        r -= alpha[:, None] * Ap
        r_norm_sq = cp.real(cp.sum(cp.conj(r) * r, axis=1))
        active &= (r_norm_sq >= tol_sq)
        if not cp.any(active):
            break
        z = precond(r)
        rz_new = cp.real(cp.sum(cp.conj(r) * z, axis=1))
        beta = cp.where(active, rz_new / cp.maximum(rz_old, 1e-30), 0.0)
        p = z + beta[:, None] * p
        rz_old = rz_new
    return X

def build_annihilating_filter_batch(signals, M):

    B, N = signals.shape
    H_rows = N - M + 1

    idx = cp.arange(H_rows)[:, None] + cp.arange(M + 1)[None, :]   # (N-M, M+1)
    H_mat = signals[:, idx]

    _, S, Vh = cp.linalg.svd(H_mat, full_matrices=False)
    # S[:, S.shape[1]//5*4:] = S[:, S.shape[1]//5*4][:, None]
    # S = S/S.max(axis=1, keepdims=True)
    # lam = 1/S**2
    lam = cp.arange(0, S.shape[1])[None, :]
    lam = cp.tile(lam, (B, 1))
    # lam = cp.cumsum((S**2), axis=1)
    lam = lam/cp.sqrt(cp.sum(lam**2, axis=1, keepdims=True))
    hp = cp.zeros((Vh.shape[0], Vh.shape[1], N), dtype=cp.complex128)
    h_len = min(Vh.shape[1], N)
    if h_len % 2 == 0:
        hp[:, :, N//2 - h_len//2:N//2 + h_len//2] = cp.asarray(Vh[:, :, :h_len]) 
    else:
        hp[:, :, N//2 - h_len//2:N//2 + h_len//2 + 1] = cp.asarray(Vh[:, :, :h_len])  
    c = cp.sum(cp.abs(cp.fft.fft(hp, axis=2)) ** 2 * lam[:, :, None], axis=1)
    c = cp.sqrt(c)
    c = c/cp.sqrt(cp.sum(cp.abs(c)**2, axis=1, keepdims=True))
    return c[:, None, :]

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


def filter_enegy(signal, filter):
    enegy = []
    for i in range(filter.shape[0]):
        h = cp.squeeze(filter[i, :])
        x_res = cp.fft.fft(signal)*cp.fft.fft(h, n = signal.shape[0])
        enegy.append(cp.sqrt(cp.sum(cp.abs(x_res)**2)))
    return cp.array(enegy)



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

def direct_object(y, x, p, lam, M, sigma1):
    N = len(x)
    H_rows = N-M
    # ---------- 向量化 Hankel：
    idx = cp.arange(H_rows)[:, None] + cp.arange(M + 1)[None, :]   # (H_rows, M+1)
    # idx = (idx-M)*(idx>=M)+idx*(idx<M)  # 防止索引越界
    H_mat = x[idx]                                   


    U, S, Vh = cp.linalg.svd(H_mat, full_matrices=False)
    S = S/sigma1
    la = cp.arange(0, S.shape[0])
    la = la/cp.sqrt(cp.sum(la**2))
    F = cp.sum(cp.abs(y-p*x)**2) + lam*cp.sum(la*S**2)
    return F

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

    data_path = "../data/250925KaAntenna/1-35-e.xlsx"
    data = pd.read_excel(data_path, header=1)
    r_angle = (cp.array(data['Elevation (deg)'])) ## rad
    r_pattern = cp.array(data['Amplitude (dB)']) ## dB
    ant_gain_func = interpolate.interp1d(r_angle.get(), r_pattern.get(), kind='cubic', fill_value="extrapolate")
    plt.figure()
    plt.plot(r_angle.get(), ant_gain_func(r_angle.get()), label = "Antenna gain")
    plt.xlabel('Elevation Angle (rad)'); plt.ylabel('Antenna gain (dB)')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig("../fig/spectrum_recovery/antenna_gain.png", dpi=300)

    fc = np.array([34e9,35e9,36e9])
    theta = np.array([17.9416367435066, 14.2959686223657, 10.9066262820108])  # 测量角度（度）
    param = np.polyfit(fc, theta, 2)
    doa_ant = param[0]*(freq)**2 + param[1]*freq + param[2] 
    print("doa_ant:{}-{}".format(cp.min(doa_ant).get(), cp.max(doa_ant).get()))
    P1 = cp.array(ant_gain_func(doa_ant.get()))
    P1 = 10**(P1/20)                           
    P2 = P1**2                                 # two‑way voltage
    P2 = P2 / cp.sqrt(cp.sum(P2**2))                            # normalise to unit energy

    plt.figure()
    plt.plot(freq.get()/1e9, 20*cp.log10(cp.abs(P1)).get())
    plt.xlabel('Frequency / GHz'); plt.ylabel('Antenna gain (dB)')
    plt.grid(alpha=0.3)
    plt.savefig("../fig/spectrum_recovery/window.png", dpi=300)      
    
    # win_len = 320/3000*Nr
    # ax = cp.arange(-Nr/2, Nr/2, 1)
    # # shift = Nr//4
    # shift = 0
    # P2 =  cp.exp(-0.5 * ((ax+shift) / win_len) ** 2)
    # P2 = P2 / cp.sqrt(cp.sum(P2**2)) 

    a = 0.004871409163516
    lambda_ = c0/f0
    lambda_g=lambda_/np.sqrt(1-(lambda_/(2*a))**2)
    shift_d = 2/3.717054305989132
    d = lambda_g/2 +shift_d* lambda_g
    P2 = antenna_pattern_pr(freq, phi-beta, 0.004871409163516, d, 48)
    P2 = P2 ** 2
    W = cp.abs(freq - f0) < B/2
    P2 = P2 * W
    P2 = P2/cp.sqrt(cp.sum(P2**2))

            

    P_dB = 20 * cp.log10(cp.abs(P2) + 1e-30)

    rng = cp.random.default_rng(42)

    # 4.2  Point targets  (sinusoids in frequency domain)
    n_pts =  1
    tau_pts = cp.array([0])  
    tau = cp.arange(-Nr/2, Nr/2)*1/Fs  # time axis [s]
    Kr = B / Tp
    # tau_pts = cp.random.normal(-Nr/Fs/2, Nr/Fs/2, n_pts)
    tau_pts = cp.sort(tau_pts)
    amp_pts = cp.zeros(n_pts)
    # amp_pts[0:n_pts//3] = cp.random.normal(15, 10, n_pts//3)
    # amp_pts[n_pts//3:n_pts//3*2] = cp.random.normal(10, 15, n_pts//3)
    # amp_pts[n_pts//3*2:] = cp.random.normal(10, 15, n_pts//3)
    # amp_pts = 10**(amp_pts/20)
    amp_pts = 100*cp.array([1])
    # amp_pts = 100*cp.ones(n_pts)
    # amp_pts[cp.abs(tau_pts) < Tp/2] = 0
    x_sparse = cp.zeros(Nr, dtype=complex)
    W = cp.abs(freq - f0) < B/2

    match_chirp = False
    real_data = True
    approximate = True

    for k in range(n_pts):
        if match_chirp:
            x_sparse += amp_pts[k] * cp.exp(-1j * cp.pi * Kr * (tau - tau_pts[k])**2)
        else:
            x_sparse += amp_pts[k] * cp.exp(-1j * 2 * cp.pi * freq * tau_pts[k])

    if match_chirp:
        x_true = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(x_sparse)))
    else:
        x_true = x_sparse

    if real_data:
        data_path = "../fig/afscan/focus_all_100_single.mat"
        data = sio.loadmat(data_path)["focus_all"]
        data = cp.array(data)
        data = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(data, axes=1), axis=1), axes=1)
        # x_true = data[7927, :]
        x_true = data[data.shape[0]//2, :]
     
    x_true = x_true * W
    x_clean = x_true

    SNR_dB = 40 if real_data else 25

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

    peak_amp = cp.max(cp.abs(y_clean_t))


    noise_rms = peak_amp / (10 ** (SNR_dB / 20.0))

    n_t = (
        rng.standard_normal(Nr)
        + 1j * rng.standard_normal(Nr)
    ) * (noise_rms / cp.sqrt(2.0))

    noise_f = cp.fft.fftshift(
        cp.fft.fft(cp.fft.fftshift(n_t))
    )

    y = y_clean_f + noise_f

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

 
    # path = "F:\\sar\\fig\\afscan\\focus_all_100.mat"

    # focus = sio.loadmat(path)['focus_all']
    # data_start = 9500
    # print(focus.shape)
    # if focus.shape[0] < focus.shape[1]:
    #     focus = focus.T
    # y = focus[data_start, :]
    # y = np.squeeze(y)
    # y = cp.array(y)

    original_len = Nr

    # y = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(y)))
    # x_true = y

    
    # doa = esprit(y, order)
    # plt.figure()
    # plt.scatter(np.abs(doa), np.unwrap(np.angle(doa)), label = "Estimated DOA")
    # plt.grid(alpha=0.3)
    # # plt.xlim([0.97, 0.99])
    # plt.xlabel('Mode index'); plt.ylabel('Estimated DOA (rad)')
    # plt.savefig("../fig/spectrum_recovery/esprit.png", dpi=300)

    print("y shape:", y.shape)
    filter_cnt = order+1

    # win_len = 320/3000*Nr
    # ax = cp.arange(-Nr/2, Nr/2, 1)
    # # shift = Nr//4
    # shift = 0
    # window =  cp.exp(-0.5 * ((ax+shift) / win_len) ** 2)
    # Puse = window
    # Puse = Puse/cp.sqrt(cp.sum(Puse**2)) 



    Puse = P2
    Puse = Puse/cp.sqrt(cp.sum(Puse**2))
    start_af = time.time()

    
    hy1 = cp.zeros((filter_cnt, order))
    lam = cp.zeros(hy1.shape[0]) /(Nr*hy1.shape[0])
    
    # P_x2 = cp.squeeze((cp.abs(cp.array(y))))
    # P_x2 = cp.convolve(P_x2, cp.ones(int(10))/int(10), mode='same')
    # P_x2 = P_x2/cp.sqrt(cp.sum(P_x2**2))
    # Puse = P_x2
    P_x2 = Puse
    x2 = solve_c_based_cg(y, P_x2, hy1, lam=lam, eps=1e-4, tol=1e-8)




    # lam1 = cp.arange(0, filter_cnt)
    lam1 = cp.ones(filter_cnt)
    lam1[:filter_cnt//2] = 0
    lam1 = lam1/cp.sqrt(cp.sum(lam1**2))

    if approximate:
        lam_all = 1e-1
    else:
        lam_all = 1e-7
    F_now = None
    xt = y
    x_pre = None
    psnr_list = []
    F = []
    psnr_list.append(compute_psnr(y, x_true).get())
    # F.append(direct_object(y, y, Puse, lam_all, order, sigma1).get())
    # F.append(F_pre.get())
    time_list_svd = []
    time_list_pcg = []
    time_list_fastpcg = []
    x_fastpcg = None
    while x_pre is None or cp.sqrt(cp.sum(cp.abs(xt - x_pre)**2))/cp.sqrt(cp.sum(cp.abs(x_pre)**2)) > 1e-1:
        x_pre = xt
        start = time.time()
        hy, _ = build_annihilating_filter(xt, order, 0, filter_cnt=filter_cnt)
        end = time.time()
        # print("Time taken for SVD: {:.2f} seconds".format(end - start))
        time_list_svd.append(end - start)
        if approximate:
            start = time.time()
            h_pad = cp.zeros((hy.shape[0], Nr), dtype=cp.complex128)
            h_len = min(hy.shape[1], Nr)
            h_pad[:, :h_len] = cp.asarray(hy[:, :h_len])
            hy_fft = cp.fft.fft(h_pad, axis=1)
            hy_fft = (cp.sum((cp.abs(hy_fft)**2*lam1[:, None]), axis=0))

            hy_fft = cp.sqrt(hy_fft)
            hy_fft = hy_fft/cp.sqrt(cp.sum(hy_fft**2))
            hy_relax = cp.fft.ifft(hy_fft)

            x_af = solve_c_based_cg_approximate(y, Puse, hy_relax[None, :], lam=cp.array([lam_all]), eps=0, tol=1e-8, warm_start=xt)
            end = time.time()
            # print("Time taken for fast PCG: {:.2f} seconds".format(end - start))
            time_list_fastpcg.append(end - start)
            x_fastpcg = x_af

        else:
            start = time.time()
            x_af = solve_c_based_cg(y, Puse, hy, lam=lam_all*lam1, eps=0, tol=1e-8, warm_start=xt)
            end = time.time()
            print("Time taken for PCG: {:.2f} seconds".format(end - start))
        time_list_pcg.append(end - start)
        psnr = compute_psnr(x_af*W, x_true)
        psnr_list.append(psnr.get())
        # F_now = direct_object(y, x_af, Puse, lam_all, order, sigma1)
        # F.append(F_now.get())
        print("PSNR of x_af: {:.2f} dB".format(psnr))
        # print("F_pre: {:.6e}, F_now: {:.6e}, relative change: {:.6e}".format(F_pre, F_now, (F_now - F_pre)/F_pre))
        xt = x_af
        print("residual:", cp.sqrt(cp.sum(cp.abs(xt - x_pre)**2))/cp.sqrt(cp.sum(cp.abs(x_pre)**2)))


    # plt.figure()
    # plt.plot(np.array(time_list_svd), label='SVD')
    # if approximate:
    #     plt.plot(np.array(time_list_fastpcg), label='Relaxed PCG')
    # else:
    #     plt.plot(np.array(time_list_pcg), label='PCG')
    
    # plt.xlabel('Iteration'); plt.ylabel('Time (s)')
    # plt.minorticks_on()
    # plt.tick_params(which='both', direction='in', top=True, right=True)
    # plt.legend(loc = "center right")
    # plt.grid(alpha=0.3)
    # if approximate:
    #     plt.savefig("../fig/spectrum_recovery/time_iter_approximate.pdf", dpi=300)
    # else:
    #     plt.savefig("../fig/spectrum_recovery/time_iter.pdf", dpi=300)


    # plt.figure()
    # plt.plot(np.array(psnr_list))
    # plt.minorticks_on()
    # plt.tick_params(which='both', direction='in', top=True, right=True)
    # plt.xlabel('Iteration'); plt.ylabel('PSNR (dB)')
    # plt.grid(alpha=0.3)
    # plt.savefig("../fig/spectrum_recovery/psnr_iter.pdf", dpi=300)

    # plt.figure()
    # plt.plot(F)
    # plt.minorticks_on()
    # plt.tick_params(which='both', direction='in', top=True, right=True)
    # plt.xlabel('Iteration'); plt.ylabel('objective function')
    # plt.grid(alpha=0.3)
    # plt.savefig("../fig/spectrum_recovery/F_iter.pdf", dpi=300)
        
    # end_af = time.time()
    # print("hy shape:", hy.shape)
    # print("Time taken for annihilating filter recovery: {:.2f} seconds".format(end_af - start_af))
    # start_lasso = time.time()
    # if real_data:
    #     lam = 1e-1
    # else:
    #     lam = 1e2
    # y_ifft = cp.fft.ifft(y)
    # p = cp.fft.ifft(Puse)
    # x, info= tv.solve_lasso_regularized(p, y_ifft, lam=lam, tol=1e-6, rho = 1e-4, verbose=False)
    # x = cp.fft.fft(x)
    # x_lasso = x
    # end_lasso = time.time()
    # print("Time taken for LASSO recovery: {:.2f} seconds".format(end_lasso - start_lasso))

    while x_pre is None or cp.sqrt(cp.sum(cp.abs(xt - x_pre)**2))/cp.sqrt(cp.sum(cp.abs(x_pre)**2)) > 1e-1:
        x_pre = xt
        start = time.time()
        hy, _ = build_annihilating_filter(xt, order, 0, filter_cnt=filter_cnt)
        end = time.time()
        # print("Time taken for SVD: {:.2f} seconds".format(end - start))
        time_list_svd.append(end - start)
        if approximate:
            start = time.time()
            h_pad = cp.zeros((hy.shape[0], Nr), dtype=cp.complex128)
            h_len = min(hy.shape[1], Nr)
            h_pad[:, :h_len] = cp.asarray(hy[:, :h_len])
            hy_fft = cp.fft.fft(h_pad, axis=1)
            hy_fft = (cp.sum((cp.abs(hy_fft)**2*lam1[:, None]), axis=0))

            hy_fft = cp.sqrt(hy_fft)
            hy_fft = hy_fft/cp.sqrt(cp.sum(hy_fft**2))
            hy_relax = cp.fft.ifft(hy_fft)

            x_lasso = solve_c_based_cg_approximate(y, Puse, hy_relax[None, :], lam=cp.array([lam_all]), eps=0, tol=1e-8, warm_start=xt)
            end = time.time()
            # print("Time taken for fast PCG: {:.2f} seconds".format(end - start))
            time_list_fastpcg.append(end - start)
            x_fastpcg = x_lasso
        
    x_tv = x_lasso
    # start_lasso = time.time()
    # if real_data:
    #     lam = 1e-1
    # else:
    #     lam = 1e2
    # y_ifft = cp.fft.ifft(y)
    # p = cp.fft.ifft(Puse)
    # x, info= tv.solve_tv_regularized(p, y_ifft, lam=lam, tol=1e-6, rho = 1e-4, verbose=False)
    # x = cp.fft.fft(x)
    # x_tv = x
    # end_lasso = time.time()
    # print("Time taken for TV recovery: {:.2f} seconds".format(end_lasso - start_lasso))

    x_af = x_af*W
    x_lasso = x_lasso*W
    x_tv = x_tv*W
    x1 = x2*W

    xaf_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_af)))
    x_true_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_true)))
    xaf_ifft = xaf_ifft/cp.max(cp.abs(xaf_ifft))
    x_true_ifft = x_true_ifft/cp.max(cp.abs(x_true_ifft))
    mse = cp.mean(cp.abs(xaf_ifft - x_true_ifft)**2)
    print("MSE between x_af and x_true: {:.6e}".format(mse))
    x_lasso_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_lasso)))
    x_lasso_ifft = x_lasso_ifft/cp.max(cp.abs(x_lasso_ifft))
    mse_lasso = cp.mean(cp.abs(x_lasso_ifft - x_true_ifft)**2)
    print("MSE between x_lasso and x_true: {:.6e}".format(mse_lasso))

    y_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(y)))
    y_ifft = y_ifft/cp.max(cp.abs(y_ifft))
    mse_y = cp.mean(cp.abs(y_ifft - x_true_ifft)**2)
    print("MSE between y and x_true: {:.6e}".format(mse_y))

    psnr_af = 20 * cp.log10(cp.max(cp.abs(xaf_ifft)) / cp.sqrt(mse))
    psnr_lasso = 20 * cp.log10(cp.max(cp.abs(x_lasso_ifft)) / cp.sqrt(mse_lasso))
    psnr_y = 20 * cp.log10(cp.max(cp.abs(y_ifft)) / cp.sqrt(mse_y))
    psnr_x1 = compute_psnr(x1, x_true)
    print("PSNR inproment of x1: {:.2f} dB".format(psnr_x1))
    print("PSNR inproment of x_af: {:.2f} dB".format(psnr_af))
    print("PSNR inproment of x_lasso: {:.2f} dB".format(psnr_lasso))
    print("PSNR of y: {:.2f} dB".format(psnr_y))

    x1_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x1)))
    x1_ifft = x1_ifft/cp.max(cp.abs(x1_ifft))
    ssim_af, _ = ssim_1d(xaf_ifft.get(), x_true_ifft.get())
    ssim_x1, _ = ssim_1d(x1_ifft.get(), x_true_ifft.get())
    ssim_lasso, _ = ssim_1d(x_lasso_ifft.get(), x_true_ifft.get())
    ssim_y,_ = ssim_1d(y_ifft.get(), x_true_ifft.get())
    print("SSIM of x1: {:.4f}".format(ssim_x1))
    print("SSIM of x_af: {:.4f}".format(ssim_af))
    print("SSIM of x_lasso: {:.4f}".format(ssim_lasso))
    print("SSIM of y: {:.4f}".format(ssim_y))
    


    filter, _ = build_annihilating_filter(y, order, 0)
    Sy = filter_enegy(y, filter)
    Sy = Sy/cp.max(Sy)
    Sy = cp.sum(Sy) - cp.cumsum(Sy)
    S_xt = filter_enegy(x_true, filter)
    S_xt = S_xt/cp.max(S_xt)
    S_xt = cp.sum(S_xt) - cp.cumsum(S_xt)
    Sx_af = filter_enegy(x_af, filter)
    Sx_af = Sx_af/cp.max(Sx_af)
    Sx_af = cp.sum(Sx_af) - cp.cumsum(Sx_af)
    Sx_lasso = filter_enegy(x_lasso, filter)
    Sx_lasso = Sx_lasso/cp.max(Sx_lasso)
    Sx_lasso = cp.sum(Sx_lasso) - cp.cumsum(Sx_lasso)

    plt.figure(figsize=(12, 8))
    plt.plot(((Sx_af).get()), label = "singular values of x_mm")
    plt.plot(((Sx_lasso).get()), label = "singular values of x_lasso")
    plt.plot(((Sy).get()), label = r"singular values of Y")
    plt.plot(((S_xt).get()), label = r"singular values of X")
    plt.legend(loc="best")
    plt.xlabel('Singular value index'); plt.ylabel('Magnitude (dB)')
    plt.grid(alpha=0.3)
    # plt.ylim([-100, 0])
    plt.savefig("../fig/spectrum_recovery/filter_enegy.png", dpi=300)

    _, Sy = build_annihilating_filter(y, order, 0)
    # print("Sy:", Sy[:50])
    _, Sx1 = build_annihilating_filter(x1, order, 0)
    _, Saf = build_annihilating_filter(x_af, order, 0)
    _, S_lasso = build_annihilating_filter(x_lasso, order, 0)
    _, S_xt = build_annihilating_filter(x_true, order, 0)
    plt.figure(figsize=(9, 6))
    plt.plot(((Saf).get()), label = "singular values of x_af")
    plt.plot(((S_lasso).get()), label = "singular values of x_lasso")
    plt.plot(((Sy).get()), label = r"singular values of Y")
    plt.plot(((S_xt).get()), label = r"singular values of X")
    plt.plot(((Sx1).get()), label = "singular values of x1")
    # plt.plot(20*np.log10((S_clean).get()), label = "singular values of y_clean")
    plt.legend(loc="best")
    plt.xlabel('Singular value index'); plt.ylabel('Magnitude (dB)')
    plt.grid(alpha=0.3)
    plt.ylim([-50, 0])
    plt.savefig("../fig/spectrum_recovery/singular_values.png", dpi=300)




    f_GHz = freq / 1e9

    # (d) Received signal
    plt.figure(figsize=(20, 10))
    ax = plt.subplot(2,1,1)
    plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(y)/cp.max(cp.abs(y))+1e-30).get(), label='Y')
    plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(Puse)/cp.max(cp.abs(Puse))+1e-30).get(), label='window')
    # plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(P_x2)/cp.max(cp.abs(P_x2))+1e-30).get(), label='window used')
    plt.legend(loc = "upper right", prop={'size': 21})
    plt.xlabel('Frequency / GHz', fontsize=27); plt.ylabel('Magnitude (dB)', fontsize=27)
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    # plt.subplot(4,1,2)
    # plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(x_af)/cp.max(cp.abs(x_af))+1e-30).get(), label='x_mm')
    # plt.legend()
    # plt.xlabel('Frequency / GHz'); plt.ylabel('Magnitude (dB)')
    # plt.ylim([-60, 0])
    # plt.grid(alpha=0.3)
    # plt.subplot(4,1,3)
    # plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(x_lasso)/cp.max(cp.abs(x_lasso))+1e-30).get(), label='x_lasso')
    # plt.legend()
    # plt.xlabel('Frequency / GHz'); plt.ylabel('Magnitude (dB)')
    # plt.ylim([-60, 0])
    # plt.grid(alpha=0.3)
    plt.subplot(2,1,2)
    ax = plt.subplot(2,1,2)
    x_true = x_true/cp.max(cp.abs(x_true))
    plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(x_true)+1e-30).get(), label='X')
    plt.legend(loc = "upper right", prop={'size': 21})
    plt.xlabel('Frequency / GHz', fontsize=27); plt.ylabel('Magnitude (dB)', fontsize=27)
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("../fig/spectrum_recovery/spectrum_recovery_freq.pdf", dpi=300)

    upsample = 16
    pad_y = cp.zeros(Nr*upsample, dtype=complex)
    pad_y[Nr*upsample//2-Nr//2:Nr*upsample//2+Nr//2] = y
    pad_xaf = cp.zeros(Nr*upsample, dtype=complex)
    pad_xaf[Nr*upsample//2-Nr//2:Nr*upsample//2+Nr//2] = x_af
    pad_x_lasso = cp.zeros(Nr*upsample, dtype=complex)
    pad_x_lasso[Nr*upsample//2-Nr//2:Nr*upsample//2+Nr//2] = x_lasso
    pad_x_true = cp.zeros(Nr*upsample, dtype=complex)
    pad_x_true[Nr*upsample//2-Nr//2:Nr*upsample//2+Nr//2] = x_true
    pad_x1 = cp.zeros(Nr*upsample, dtype=complex)
    pad_x1[Nr*upsample//2-Nr//2:Nr*upsample//2+Nr//2] = x1
    pad_x_tv = cp.zeros(Nr*upsample, dtype=complex)
    pad_x_tv[Nr*upsample//2-Nr//2:Nr*upsample//2+Nr//2] = x_tv

    y = pad_y
    x_af = pad_xaf
    x_lasso = pad_x_lasso
    x_true = pad_x_true
    x1 = pad_x1
    x_tv = pad_x_tv


    y_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(y)))
    xaf_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_af)))
    x_lasso_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_lasso)))
    x_true_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_true)))
    x1_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x1)))
    x_tv_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_tv)))

    xaf_ifft = xaf_ifft[xaf_ifft.shape[0]//2 - original_len*upsample//2 : xaf_ifft.shape[0]//2 + original_len*upsample//2]
    x_lasso_ifft = x_lasso_ifft[x_lasso_ifft.shape[0]//2 - original_len*upsample//2 : x_lasso_ifft.shape[0]//2 + original_len*upsample//2]
    x_true_ifft = x_true_ifft[x_true_ifft.shape[0]//2 - original_len*upsample//2 : x_true_ifft.shape[0]//2 + original_len*upsample//2]
    y_ifft = y_ifft[y_ifft.shape[0]//2 - original_len*upsample//2 : y_ifft.shape[0]//2 + original_len*upsample//2]
    x1_ifft = x1_ifft[x1_ifft.shape[0]//2 - original_len*upsample//2 : x1_ifft.shape[0]//2 + original_len*upsample//2]
    x_tv_ifft = x_tv_ifft[x_tv_ifft.shape[0]//2 - original_len*upsample//2 : x_tv_ifft.shape[0]//2 + original_len*upsample//2]

    y_ifft = y_ifft/cp.max(cp.abs(y_ifft))
    xaf_ifft = xaf_ifft/cp.max(cp.abs(xaf_ifft))
    x_lasso_ifft = x_lasso_ifft/cp.max(cp.abs(x_lasso_ifft))
    x_true_ifft = x_true_ifft/cp.max(cp.abs(x_true_ifft))
    x1_ifft = x1_ifft/cp.max(cp.abs(x1_ifft))
    x_tv_ifft = x_tv_ifft/cp.max(cp.abs(x_tv_ifft))


    plt.figure(figsize=(8, 12))
    plt.subplot(4,1,1)
    plt.plot(20*cp.log10(cp.abs(y_ifft)+1e-30).get(), label='y')
    plt.legend(loc = "upper right")
    plt.xlabel('Sample index'); plt.ylabel('Magnitude (dB)')
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    plt.subplot(4,1,2)
    # for i in range(blk_num):
    #     plt.axvline(x = xaf_ifft.shape[0]/blk_num*(i+1), color = "red")
    plt.plot(20*cp.log10(cp.abs(xaf_ifft)+1e-30).get(), label='x_mm')

    plt.legend(loc = "upper right")
    plt.xlabel('Sample index'); plt.ylabel('Magnitude (dB)')
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    plt.subplot(4,1,3)
    plt.plot(20*cp.log10(cp.abs(x_lasso_ifft)+1e-30).get(), label='x_lasso')
    plt.legend(loc = "upper right")
    plt.xlabel('Sample index'); plt.ylabel('Magnitude (dB)')
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    plt.subplot(4,1,4)
    plt.plot(20*cp.log10(cp.abs(x_true_ifft)+1e-30).get(), label='x_true')
    plt.legend(loc = "upper right")
    plt.xlabel('Sample index'); plt.ylabel('Magnitude (dB)')
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("../fig/spectrum_recovery/spectrum_recovery_ifft.png", dpi=300)

    if real_data == False:
        max_pos = cp.argmax(cp.abs(x_true_ifft)) 
        print("max_pos:{}".format(max_pos))
        # max_pos = 25000
        obsersed_len = 1000
        y_ifft = y_ifft[max_pos-obsersed_len//2:max_pos+obsersed_len//2]
        xaf_ifft = xaf_ifft[max_pos-obsersed_len//2:max_pos+obsersed_len//2]
        x_lasso_ifft = x_lasso_ifft[max_pos-obsersed_len//2:max_pos+obsersed_len//2]
        x_true_ifft = x_true_ifft[max_pos-obsersed_len//2:max_pos+obsersed_len//2]
        x1_ifft = x1_ifft[max_pos-obsersed_len//2:max_pos+obsersed_len//2]
        x_tv_ifft = x_tv_ifft[max_pos-obsersed_len//2:max_pos+obsersed_len//2]

    y_ifft = y_ifft/cp.max(cp.abs(y_ifft))
    xaf_ifft = xaf_ifft/cp.max(cp.abs(xaf_ifft))
    x_lasso_ifft = x_lasso_ifft/cp.max(cp.abs(x_lasso_ifft))
    x_true_ifft = x_true_ifft/cp.max(cp.abs(x_true_ifft))
    x1_ifft = x1_ifft/cp.max(cp.abs(x1_ifft))
    x_tv_ifft = x_tv_ifft/cp.max(cp.abs(x_tv_ifft))

    x_af = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(xaf_ifft)))
    x_lasso = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(x_lasso_ifft)))
    x_true = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(x_true_ifft)))
    y = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(y_ifft)))
    x1 = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(x1_ifft)))
    x_tv = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(x_tv_ifft)))

    def plot_results(y_ifft, x_true_ifft, x_ifft, method):
        method_label = method
        if method == "l1":
            method_label = r"$\ell_1$-norm"
        if method == "l2":
            method_label = r"$\ell_2$-norm"
        plt.figure()
        plt.plot(20*cp.log10(cp.abs(y_ifft)+1e-30).get(), label='Y', linewidth=1)
        plt.plot(20*cp.log10(cp.abs(x_true_ifft)+1e-30).get(), label='True', linestyle='dashed', linewidth=1)
        plt.plot(20*cp.log10(cp.abs(x_ifft)+1e-30).get(), label=method_label, linewidth=1)
        plt.legend(loc = "lower right")
        plt.xlabel('Sample index'); plt.ylabel('Magnitude (dB)')
        plt.ylim([-60, 0])
        plt.grid(alpha=0.3)
        plt.savefig(f"../fig/spectrum_recovery/1-d_point_{method}.pdf", dpi=300)

    if real_data == False:
        for i in range(4):
            if i == 0:
                plot_results(y_ifft, x_true_ifft, xaf_ifft, "Proposed")
            elif i == 1:
                plot_results(y_ifft, x_true_ifft, x_lasso_ifft, "l1")
            elif i == 2:
                plot_results(y_ifft, x_true_ifft, x1_ifft, "l2")
            elif i == 3:
                plot_results(y_ifft, x_true_ifft, x_tv_ifft, "TV")

    def get_range_IRW(target, uprate):
        max_value = np.max(np.abs(target))
        half_max = max_value/np.sqrt(2)
        valid = np.abs(target) > half_max
        irw = np.sum(valid)
        irw = irw*c0/(2*Fs*uprate)
        return irw

    print("x_af Resolution:", get_range_IRW(xaf_ifft.get(), upsample))
    print("x_lasso Resolution:", get_range_IRW(x_lasso_ifft.get(), upsample))
    print("x_true Resolution:", get_range_IRW(x_true_ifft.get(), upsample))
    print("y Resolution:", get_range_IRW(y_ifft.get(), upsample))
    print("x1 Resolution:", get_range_IRW(x1_ifft.get(), upsample))
    print("x_tv Resolution:", get_range_IRW(x_tv_ifft.get(), upsample))
    print("\r\n")

    print("x_af PSNR:", compute_psnr(x_af, x_true))
    print("x_lasso PSNR:", compute_psnr(x_lasso, x_true))
    print("y PSNR:", compute_psnr(y, x_true))
    print("x1 PSNR:", compute_psnr(x1, x_true))
    print("x_tv PSNR:", compute_psnr(x_tv, x_true))
    print("\r\n")

    print("x_af SSIM:", ssim_1d(xaf_ifft.get(), x_true_ifft.get())[0])
    print("x_lasso SSIM:", ssim_1d(x_lasso_ifft.get(), x_true_ifft.get())[0])
    print("y SSIM:", ssim_1d(y_ifft.get(), x_true_ifft.get())[0])
    print("x1 SSIM:", ssim_1d(x1_ifft.get(), x_true_ifft.get())[0])
    print("x_tv SSIM:", ssim_1d(x_tv_ifft.get(), x_true_ifft.get())[0])
    print("\r\n")

    print("x_af coherence:", coherence(xaf_ifft.get(), x_true_ifft.get()))
    print("x_lasso coherence:", coherence(x_lasso_ifft.get(), x_true_ifft.get()))
    print("y coherence:", coherence(y_ifft.get(), x_true_ifft.get()))
    print("x1 coherence:", coherence(x1_ifft.get(), x_true_ifft.get()))
    print("x_tv coherence:", coherence(x_tv_ifft.get(), x_true_ifft.get()))

