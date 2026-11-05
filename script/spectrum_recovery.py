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
from image_entropy import compute_psnr, ssim_1d
plt.rc("font", family="Times New Roman")
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['font.size'] = 14
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelsize'] = 18
warnings.filterwarnings('ignore')
cp.cuda.Device(0).use()

def solve_c_based_cg(Y, P, h, lam, eps=1e-8,
                     max_iter=30000, tol=1e-6, warm_start=None):
    N = len(P)
    dtype = Y.dtype
    h_pad = cp.zeros((h.shape[0], N), dtype=dtype)
    h_len = min(h.shape[1], N)
    if h_len % 2 == 0:
        h_pad[:, N//2 - h_len//2:N//2 + h_len//2] = cp.asarray(h[:, :h_len]) 
    else:
        h_pad[:, N//2 - h_len//2:N//2 + h_len//2 + 1] = cp.asarray(h[:, :h_len])  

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

def build_annihilating_filter_batch(signals, M, lam_norm):

    B, N = signals.shape
    H_rows = N - M

    idx = cp.arange(H_rows)[:, None] + cp.arange(M + 1)[None, :]   # (N-M, M+1)
    H_mat = signals[:, idx]

    _, S, Vh = cp.linalg.svd(H_mat, full_matrices=False)
    S = S/S.max(axis=1, keepdims=True)
    lam = 1/S**2
    lam = lam/cp.sqrt(cp.sum(lam**2, axis=1, keepdims=True))*lam_norm
    hp = cp.zeros((Vh.shape[0], Vh.shape[1], N), dtype=cp.complex128)
    h_len = min(Vh.shape[1], N)
    if h_len % 2 == 0:
        hp[:, :, N//2 - h_len//2:N//2 + h_len//2] = cp.asarray(Vh[:, :, :h_len]) 
    else:
        hp[:, :, N//2 - h_len//2:N//2 + h_len//2 + 1] = cp.asarray(Vh[:, :, :h_len])  
    c = cp.sum(cp.abs(cp.fft.fft(hp, axis=2)) ** 2 * lam[:, :, None], axis=1)
    return c[:, None, :]

def build_annihilating_filter(signal, M, thresh, filter_cnt = None):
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


def esprit(signal, M):
    N = len(signal)
    H_rows = N-M
    idx = cp.arange(H_rows)[:, None] + cp.arange(M + 1)[None, :]   # (H_rows, M+1)
    H_mat = signal[idx]                                   

    U, S, Vh = cp.linalg.svd(H_mat, full_matrices=False)
    U_M = U[:, :M]
    U_M1 = U_M[:-1, :]
    U_M2 = U_M[1:, :]

    # Solve the least squares problem: U_M1 * Phi ≈ U_M2
    Phi, residuals, rank, s = cp.linalg.lstsq(U_M1, U_M2)

    # Eigen decomposition of Phi
    eigvals, eigvecs = np.linalg.eig(Phi.get())

    # The DOAs are related to the angles of the eigenvalues
    # doa_estimates = np.angle(eigvals)
    # doa_estimates = np.sort(doa_estimates)  # Sort the DOA estimates
    # doa_estimates = cp.unwrap(doa_estimates*2)  # Unwrap the angles to avoid discontinuities
    # doa_estimates = doa_estimates / 2 - cp.mean(doa_estimates/2)  # Center around zero

    return eigvals

def antenna_pattern_pr(f, doa, a, d, N_elem):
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
    P2 = P2/cp.sqrt(cp.sum(P2**2))

            

    P_dB = 20 * cp.log10(cp.abs(P2) + 1e-30)

    rng = cp.random.default_rng(42)

    # 4.2  Point targets  (sinusoids in frequency domain)
    n_pts = (Nr//3)*3
    # tau_pts = cp.linspace(-Tp, Tp, n_pts)   # delays [s]    
    tau = cp.arange(-Nr/2, Nr/2)*1/Fs  # time axis [s]
    Kr = B / Tp
    tau_pts = cp.random.uniform(-Nr/Fs/2, Nr/Fs/2, n_pts)
    tau_pts = cp.sort(tau_pts)
    amp_pts = cp.zeros(n_pts)
    amp_pts[0:n_pts//3] = cp.random.normal(15, 10, n_pts//3)
    amp_pts[n_pts//3:n_pts//3*2] = cp.random.normal(15, 10, n_pts//3)
    amp_pts[n_pts//3*2:] = cp.random.normal(15, 10, n_pts//3)
    amp_pts = 10**(amp_pts/20)
    # amp_pts = 10*cp.ones(n_pts)
    # amp_pts[cp.abs(tau_pts) < Tp/2] = 0
    x_sparse = cp.zeros(Nr, dtype=complex)
    W = cp.abs(freq - f0) < B/2

    match_chirp = True

    for k in range(n_pts):
        if match_chirp:
            x_sparse += amp_pts[k] * cp.exp(-1j * cp.pi * Kr * (tau - tau_pts[k])**2)
        else:
            x_sparse += amp_pts[k] * cp.exp(-1j * 2 * cp.pi * freq * tau_pts[k])

    if match_chirp:
        x_true = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(x_sparse)))
    else:
        x_true = x_sparse
    x_true = x_true * W
    x_clean = x_true

    # 4.3  Observation
    y_clean = P2 * x_true
    SNR_dB = 0
    if match_chirp:
        sig = 10*cp.exp(-1j * cp.pi * Kr * (tau - tau_pts[k])**2)
    else:
        sig = 10*cp.exp(-1j * 2 * cp.pi * freq * tau_pts[k])
    sig_pow = cp.mean(cp.abs(sig)**2)
    noise_power = sig_pow * 10**(-SNR_dB/20)
    noise = (cp.random.randn(*y_clean.shape) + 1j * cp.random.randn(*y_clean.shape)) * noise_power / cp.sqrt(2)


    y = y_clean + noise
    x_true = x_true/cp.sqrt(cp.sum(cp.abs(x_true)**2)) * cp.sqrt(cp.sum(cp.abs(y_clean)**2))
    x_true = x_true + noise

    if match_chirp:
        Hm = cp.exp(-1j*cp.pi*(freq-f0)**2/Kr)
        y = y * Hm
        x_true = x_true * Hm
        y_clean = y_clean * Hm
        x_clean = x_clean * Hm

    psnr_y = compute_psnr(y, x_clean*P2 + noise)
    print("PSNR of y: {:.2f} dB".format(psnr_y))

    order = Nr//2-1
    filter_order = order

    _, S_xt = build_annihilating_filter(x_true, order, filter_order)



    # path = "F:\\sar\\fig\\afscan\\focus_all_130.mat"

    # focus = sio.loadmat(path)['focus_all']
    # data_start = 800+9000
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

    noise_win = (cp.abs(freq-f0) >  B/2)
    noise_floor = cp.mean(cp.abs(y[noise_win])**2)
    snr = 10 * cp.log10((cp.max(cp.abs(y)**2)) / noise_floor)
    snr_real = 10 * cp.log10((cp.mean(cp.abs(y_clean)**2)) / cp.mean(cp.abs(noise)**2))
    P_enegy = 1/cp.mean(cp.abs(P2))
    P_enegy = 10 * cp.log10(P_enegy)
    thresh1 = -20.08
    thresh2 = -32.7
    thresh = -20
    thresh = np.maximum(thresh2, -snr)
    print("estimated SNR of y: {:.2f} dB".format(snr))
    print("real SNR of y: {:.2f} dB".format(snr_real))
    print("thresh1: {:.2f} dB".format(thresh1))
    print("thresh2: {:.2f} dB".format(thresh2))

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

    
    lam = cp.ones(Nr)/(Nr*Nr)*5
    lam_norm = cp.sqrt(cp.sum(lam**2))

    
    hy1 = cp.zeros((filter_cnt, order))
    lam = cp.zeros(hy1.shape[0]) /(Nr*hy1.shape[0])
    
    # P_x2 = cp.squeeze((cp.abs(cp.array(y))))
    # P_x2 = cp.convolve(P_x2, cp.ones(int(10))/int(10), mode='same')
    # P_x2 = P_x2/cp.sqrt(cp.sum(P_x2**2))
    # Puse = P_x2
    P_x2 = Puse
    x2 = solve_c_based_cg(y, P_x2, hy1, lam=lam, eps=1e-6, tol=1e-8)

    noise_win = (cp.abs(freq-f0) >  B/2)
    noise_floor = cp.mean(cp.abs(x2[noise_win])**2)
    snr = 10 * cp.log10((cp.max(cp.abs(x2)**2)) / noise_floor)
    print("lam norm:", 20*cp.log10(lam_norm))
    print("snr:", -snr)
    thresh = -snr - 20*cp.log10(4)

    hy, S = build_annihilating_filter(x2, order, thresh, filter_cnt=filter_cnt)
    cnt = cp.ceil(S.shape[0]).astype(int)

    hy = hy[:cnt, :]
    S = S[:cnt]
    S_linear = 10**((S)/20)
    lam1 = 1/(S_linear**2)
    lam1 = lam1/cp.sqrt(cp.sum(lam1**2))*lam_norm
    # print("lam pre:", lam1)
    h_pad = cp.zeros((hy.shape[0], Nr), dtype=hy.dtype)
    h_len = min(hy.shape[1], Nr)
    if h_len % 2 == 0:
        h_pad[:, Nr//2 - h_len//2:Nr//2 + h_len//2] = cp.asarray(hy[:, :h_len]) 
    else:
        h_pad[:, Nr//2 - h_len//2:Nr//2 + h_len//2 + 1] = cp.asarray(hy[:, :h_len])  
    hy = h_pad
    hy_fft = cp.fft.fft(hy, axis=1)
    # hy_fft_p = (cp.sum((hy_fft*lam1[:, None]), axis=0))
    # hy_fft_p = cp.sqrt(hy_fft_p)

    hy_fft = (cp.sum((cp.abs(hy_fft)**2*lam1[:, None]), axis=0))
    hy_fft = cp.sqrt(hy_fft)

    hy_fft = hy_fft/cp.sqrt(cp.sum(cp.abs(hy_fft)**2))

    hy = cp.fft.ifft(hy_fft)
    cnt = 10

    x1 = solve_c_based_cg(y, Puse, hy[None,:], lam=cp.array([1]), eps=0, tol=1e-8)


    hy, S = build_annihilating_filter(x1, order, thresh, filter_cnt=filter_cnt)
    cnt = cp.ceil(S.shape[0]).astype(int)

    hy = hy[:cnt, :]
    S = S[:cnt]
    S_linear = 10**((S)/20)
    lam1 = 1/(S_linear**1)
    lam1 = lam1/cp.sqrt(cp.sum(lam1**2))*lam_norm
    # print("lam pre:", lam1)
    h_pad = cp.zeros((hy.shape[0], Nr), dtype=hy.dtype)
    h_len = min(hy.shape[1], Nr)
    if h_len % 2 == 0:
        h_pad[:, Nr//2 - h_len//2:Nr//2 + h_len//2] = cp.asarray(hy[:, :h_len]) 
    else:
        h_pad[:, Nr//2 - h_len//2:Nr//2 + h_len//2 + 1] = cp.asarray(hy[:, :h_len])  
    hy = h_pad
    hy_fft = cp.fft.fft(hy, axis=1)
    # hy_fft_p = (cp.sum((hy_fft*lam1[:, None]), axis=0))
    # hy_fft_p = cp.sqrt(hy_fft_p)

    hy_fft = (cp.sum((cp.abs(hy_fft)**2*lam1[:, None]), axis=0))
    hy_fft = cp.sqrt(hy_fft)

    hy_fft = hy_fft/cp.sqrt(cp.sum(cp.abs(hy_fft)**2))

    hy = cp.fft.ifft(hy_fft)
    x_af = solve_c_based_cg(y, Puse, hy[None,:], lam=cp.array([1]), eps=0, tol=1e-8)
    x2 = x1
    # for i in range(1):
    #     hy_x_true = 1/cp.abs(cp.fft.fft(x2))
    #     hy_x_true = hy_x_true/cp.sqrt(cp.sum(cp.abs(hy_x_true)**2))*cp.sqrt(cp.sum(cp.abs(hy_fft)**2))

    #     hy = cp.fft.ifft(hy_x_true)
    #     x_af = solve_c_based_cg(y, Puse, hy[None,:], lam=cp.array([100]), eps=0, tol=1e-8)
    #     x2 = x_af
        

    # x_lasso = cp.fft.ifft(1/hy_fft**2)

    # x_af = solve_c_based_cg(y, Puse, hy[None,:], lam=cp.array([1]), eps=0, tol=1e-8)




    # blk_num = 2
    # inter = Nr//blk_num
    # y_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(y)))
    # x_af = cp.zeros_like(y_ifft)

    # pad_width = inter//10

    # array_len = inter+pad_width*2
    # inter_order = array_len//(2) - 1
    # print("inter_order:", inter_order)
    # filter_cnt = inter_order+1
    # freq_inter = (cp.arange(array_len)-array_len//2)*(Fs/array_len)
    # Pinter = antenna_pattern_pr(freq_inter, phi-beta, 0.004871409163516, d, 48)
    # Pinter = Pinter ** 2
    # Pinter = Pinter/cp.sqrt(cp.sum(Pinter**2))

    # for i in range(blk_num):
    #     hy1 = cp.zeros((filter_cnt, inter_order))
    #     lam = cp.zeros(hy1.shape[0]) /(Nr*hy1.shape[0])
    #     if i == 0:
    #         y_slice = cp.squeeze(y_ifft[inter*i:inter*(i+1)+pad_width])
    #         y_slice = cp.pad(y_slice, (pad_width, 0), "reflect")
    #     elif i == blk_num-1:
    #         y_slice = cp.squeeze(y_ifft[inter*i-pad_width:inter*(i+1)])
    #         y_slice = cp.pad(y_slice, (0,pad_width), "reflect")
    #     else:
    #         y_slice = cp.squeeze(y_ifft[inter*i-pad_width:inter*(i+1)+pad_width])
    #     y_slice = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(y_slice)))
    #     Ny = y_slice.shape[0]
        
    #     Pinter = cp.squeeze((cp.abs(cp.array(y_slice))))
    #     Pinter = cp.convolve(Pinter, cp.ones(int(10))/int(10), mode='same')
    #     Pinter = Pinter/cp.sqrt(cp.sum(Pinter**2))
    #     temp = solve_c_based_cg(y_slice, Pinter, hy1, lam=lam, eps=10**(-snr/5), tol=1e-8)
    #     hy, S = build_annihilating_filter(temp, inter_order, thresh2, filter_cnt=filter_cnt)
    #     S_linear = 10**((S)/20)

    #     lam = cp.ones((hy.shape[0])) /(Ny*hy.shape[0])
    #     lam1 = 1/(S_linear**2)
    #     lam1 = lam1/cp.sqrt(cp.sum(lam1**2))*cp.sqrt(cp.sum(lam**2))*10

    #     h_pad = cp.zeros((hy.shape[0], Ny), dtype=hy.dtype)
    #     h_len = min(hy.shape[1], Ny)
    #     if h_len % 2 == 0:
    #         h_pad[:, Ny//2 - h_len//2:Ny//2 + h_len//2] = cp.asarray(hy[:, :h_len]) 
    #     else:
    #         h_pad[:, Ny//2 - h_len//2:Ny//2 + h_len//2 + 1] = cp.asarray(hy[:, :h_len])  
    #     hy = h_pad

    #     hy_fft = cp.fft.fft(hy, axis=1)

    #     hy_fft = (cp.sum((cp.abs(hy_fft)**2*lam1[:, None]), axis=0))
    #     hy_fft = cp.sqrt(hy_fft) 
    #     hy = cp.fft.ifft(hy_fft)
    #     # print("lam1:", lam1)
    #     # print(y_slice.shape, Pinter.shape, hy.shape)
    #     x_af_slice = solve_c_based_cg(y_slice, Pinter, hy[None, :], lam=cp.array([1]), eps=0, tol=1e-8)
    #     x_af_slice = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_af_slice)))
    #     x_af[inter*i:inter*(i+1)] = x_af_slice[pad_width:-pad_width]
    # x_af = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(x_af)))


    end_af = time.time()
    print("hy shape:", hy.shape)
    print("Time taken for annihilating filter recovery: {:.2f} seconds".format(end_af - start_af))
    start_lasso = time.time()
    lam = 1e2
    y_ifft = cp.fft.ifft(y)
    p = cp.fft.ifft(Puse)
    x, info= tv.solve_lasso_regularized(p, y_ifft, lam=lam, tol=1e-6, rho = 1e-4, verbose=False)
    x = cp.fft.fft(x)
    x_lasso = x
    end_lasso = time.time()
    print("Time taken for LASSO recovery: {:.2f} seconds".format(end_lasso - start_lasso))

    x_af = x_af*W
    x_lasso = x_lasso*W
    x1 = x1*W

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
    


    filter, _ = build_annihilating_filter(x2, order, 0)
    Sy = filter_enegy(y, filter)
    Sy = Sy/cp.max(Sy)
    S_xt = filter_enegy(x_true, filter)
    S_xt = S_xt/cp.max(S_xt)
    Sx_af = filter_enegy(x_af, filter)
    Sx_af = Sx_af/cp.max(Sx_af)
    Sx_lasso = filter_enegy(x_lasso, filter)
    Sx_lasso = Sx_lasso/cp.max(Sx_lasso)

    plt.figure()
    plt.plot(20*np.log10((Sx_af).get()), label = "singular values of x_af")
    plt.plot(20*np.log10((Sx_lasso).get()), label = "singular values of x_lasso")
    plt.plot(20*np.log10((Sy).get()), label = "singular values of y")
    plt.plot(20*np.log10((S_xt).get()), label = "singular values of x_true")
    # plt.plot(20*np.log10((S_clean).get()), label = "singular values of y_clean")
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
    plt.figure()
    plt.plot(((Saf).get()), label = "singular values of x_af")
    plt.plot(((S_lasso).get()), label = "singular values of x_lasso")
    plt.plot(((Sy).get()), label = "singular values of y")
    plt.plot(((S_xt).get()), label = "singular values of x_true")
    plt.plot(((Sx1).get()), label = "singular values of x1")
    # plt.plot(20*np.log10((S_clean).get()), label = "singular values of y_clean")
    plt.legend(loc="best")
    plt.xlabel('Singular value index'); plt.ylabel('Magnitude (dB)')
    plt.grid(alpha=0.3)
    plt.ylim([-100, 0])
    plt.savefig("../fig/spectrum_recovery/singular_values.png", dpi=300)




    f_GHz = freq / 1e9

    # (d) Received signal
    plt.figure(figsize=(8, 12))
    plt.subplot(3,1,1)
    plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(y)/cp.max(cp.abs(y))+1e-30).get(), label='y')
    plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(P2)/cp.max(cp.abs(P2))+1e-30).get(), label='window')
    plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(P_x2)/cp.max(cp.abs(P_x2))+1e-30).get(), label='window used')
    plt.legend()
    plt.xlabel('Frequency / GHz'); plt.ylabel('Magnitude (dB)')
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    plt.subplot(3,1,2)
    plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(x_af)/cp.max(cp.abs(x_af))+1e-30).get(), label='x_af')
    plt.legend()
    plt.xlabel('Frequency / GHz'); plt.ylabel('Magnitude (dB)')
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    plt.subplot(3,1,3)
    plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(x_lasso)/cp.max(cp.abs(x_lasso))+1e-30).get(), label='x_lasso')
    plt.legend()
    plt.xlabel('Frequency / GHz'); plt.ylabel('Magnitude (dB)')
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    # plt.subplot(3,1,3)
    # x_true = x_true/cp.max(cp.abs(x_true))
    # plt.plot(f_GHz.get(), 20*cp.log10(cp.abs(x_true)+1e-30).get(), label='x_true')
    # plt.legend()
    # plt.xlabel('Frequency / GHz'); plt.ylabel('Magnitude')
    # plt.ylim([-60, 0])
    # plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("../fig/spectrum_recovery/spectrum_recovery_freq.png", dpi=300)

    upsample = 16
    pad_y = cp.zeros(Nr*upsample, dtype=complex)
    pad_y[Nr*upsample//2-Nr//2:Nr*upsample//2+Nr//2] = y
    pad_xaf = cp.zeros(Nr*upsample, dtype=complex)
    pad_xaf[Nr*upsample//2-Nr//2:Nr*upsample//2+Nr//2] = x_af
    pad_x_lasso = cp.zeros(Nr*upsample, dtype=complex)
    pad_x_lasso[Nr*upsample//2-Nr//2:Nr*upsample//2+Nr//2] = x_lasso
    pad_x_true = cp.zeros(Nr*upsample, dtype=complex)
    pad_x_true[Nr*upsample//2-Nr//2:Nr*upsample//2+Nr//2] = x_true

    y = pad_y
    x_af = pad_xaf
    x_lasso = pad_x_lasso
    x_true = pad_x_true


    y_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(y)))
    xaf_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_af)))
    x_lasso_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_lasso)))
    x_true_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_true)))
    xaf_ifft = xaf_ifft[xaf_ifft.shape[0]//2 - original_len*upsample//2 : xaf_ifft.shape[0]//2 + original_len*upsample//2]
    x_lasso_ifft = x_lasso_ifft[x_lasso_ifft.shape[0]//2 - original_len*upsample//2 : x_lasso_ifft.shape[0]//2 + original_len*upsample//2]
    x_true_ifft = x_true_ifft[x_true_ifft.shape[0]//2 - original_len*upsample//2 : x_true_ifft.shape[0]//2 + original_len*upsample//2]
    y_ifft = y_ifft[y_ifft.shape[0]//2 - original_len*upsample//2 : y_ifft.shape[0]//2 + original_len*upsample//2]


    y_ifft = y_ifft/cp.max(cp.abs(y_ifft))
    xaf_ifft = xaf_ifft/cp.max(cp.abs(xaf_ifft))
    x_lasso_ifft = x_lasso_ifft/cp.max(cp.abs(x_lasso_ifft))
    x_true_ifft = x_true_ifft/cp.max(cp.abs(x_true_ifft))


    plt.figure(figsize=(8, 12))
    plt.subplot(4,1,1)
    plt.plot(20*cp.log10(cp.abs(y_ifft)+1e-30).get(), label='y_ifft')
    plt.legend()
    plt.xlabel('Sample index'); plt.ylabel('Magnitude')
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    plt.subplot(4,1,2)
    # for i in range(blk_num):
    #     plt.axvline(x = xaf_ifft.shape[0]/blk_num*(i+1), color = "red")
    plt.plot(20*cp.log10(cp.abs(xaf_ifft)+1e-30).get(), label='xaf_ifft')

    plt.legend()
    plt.xlabel('Sample index'); plt.ylabel('Magnitude')
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    plt.subplot(4,1,3)
    plt.plot(20*cp.log10(cp.abs(x_lasso_ifft)+1e-30).get(), label='x_lasso_ifft')
    plt.legend()
    plt.xlabel('Sample index'); plt.ylabel('Magnitude')
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    plt.subplot(4,1,4)
    plt.plot(20*cp.log10(cp.abs(x_true_ifft)+1e-30).get(), label='x_true_ifft')
    plt.legend()
    plt.xlabel('Sample index'); plt.ylabel('Magnitude')
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("../fig/spectrum_recovery/spectrum_recovery_ifft.png", dpi=300)

    max_pos = cp.argmax(cp.abs(y_ifft)) 
    # print("max_pos:{}".format(max_pos))
    # max_pos = 25000
    obsersed_len = 1000
    y_ifft = y_ifft[max_pos-obsersed_len//2:max_pos+obsersed_len//2]
    xaf_ifft = xaf_ifft[max_pos-obsersed_len//2:max_pos+obsersed_len//2]
    x_lasso_ifft = x_lasso_ifft[max_pos-obsersed_len//2:max_pos+obsersed_len//2]
    x_true_ifft = x_true_ifft[max_pos-obsersed_len//2:max_pos+obsersed_len//2]
    y_ifft = y_ifft/cp.max(cp.abs(y_ifft))
    xaf_ifft = xaf_ifft/cp.max(cp.abs(xaf_ifft))
    x_lasso_ifft = x_lasso_ifft/cp.max(cp.abs(x_lasso_ifft))
    x_true_ifft = x_true_ifft/cp.max(cp.abs(x_true_ifft))


    plt.figure()
    plt.plot(20*cp.log10(cp.abs(y_ifft)+1e-30).get(), label='y', linewidth=1)
    plt.plot(20*cp.log10(cp.abs(x_true_ifft)+1e-30).get(), label='true x', linestyle='dashed', linewidth=1)
    plt.plot(20*cp.log10(cp.abs(x_lasso_ifft)+1e-30).get(), label='lasso x', linewidth=1)
    plt.plot(20*cp.log10(cp.abs(xaf_ifft)+1e-30).get(), label='recovered x', linewidth=1)


    plt.legend(loc = "lower right")
    plt.xlabel('Sample index'); plt.ylabel('Magnitude (dB)')
    plt.ylim([-60, 0])
    plt.grid(alpha=0.3)

    plt.savefig("../fig/spectrum_recovery/spectrum_recovery.png", dpi=300)