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
import os
from image_entropy import compute_psnr, ssim_1d, coherence
from spectrum_recovery import solve_c_based_cg, solve_c_based_cg_approximate, build_annihilating_filter, antenna_pattern_pr

plt.rc("font", family="Times New Roman")
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['font.size'] = 14
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelsize'] = 18
warnings.filterwarnings('ignore')
cp.cuda.Device(0).use()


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
    Nr       = 1000
    Tr       = Nr / Fs                     # pulse duration [s]
    df       = Fs / Nr                      # frequency resolution
    freq     = f0 + (cp.arange(Nr) - Nr // 2) * df   # frequency axis [Hz]
    N_inband = int(cp.ceil(B / df))         # samples inside bandwidth

    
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


    match_chirp = False
    real_data = True
    approximate = True

    data_size = 100

    psnr = cp.zeros((data_size, 5))
    ssim = cp.zeros((data_size, 5))
    coherence_val = cp.zeros((data_size, 5))

    method = [ "y", "proposed", "l1", "l2", "tv"]

    path = "../doc/Manuscript/signal on fsar/distribute_sim"
    if not os.path.exists(path):
        os.makedirs(path)

    import tqdm
    for i in tqdm.tqdm(range(data_size)):

        if real_data:
            data_path = "../fig/afscan/focus_all_100_single.mat"

            data = sio.loadmat(data_path)["focus_all"]
            data = cp.array(data)
            y_pos = cp.random.uniform(0, data.shape[0]-1)
            x_pos = cp.random.uniform(0, data.shape[1]-Nr)
            data = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(data, axes=1), axis=1), axes=1)
            # x_true = data[7927, :]
            x_true = data[data.shape[0]//2+i*10, x_pos:x_pos+Nr]
        
        x_true = x_true * W
        x_clean = x_true

        SNR_dB = 15 if real_data else 25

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

        peak_amp = cp.median(cp.abs(y_clean_t))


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

    

        original_len = Nr


        filter_cnt = order+1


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


        lam1 = cp.arange(0, filter_cnt)
        lam1 = lam1/cp.sqrt(cp.sum(lam1**2))

        if approximate:
            if SNR_dB == 10:
                lam_all = 1e-1
            if SNR_dB == 15:
                lam_all = 1e-1
            if SNR_dB == 20:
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
            time_list_pcg.append(end - start)
            # F_now = direct_object(y, x_af, Puse, lam_all, order, sigma1)
            # F.append(F_now.get())
            # print("F_pre: {:.6e}, F_now: {:.6e}, relative change: {:.6e}".format(F_pre, F_now, (F_now - F_pre)/F_pre))
            xt = x_af


        end_af = time.time()
        start_lasso = time.time()
        if real_data:
            if SNR_dB == 10:
                lam = 1e-1
            if SNR_dB == 15:
                lam = 1e-1
            if SNR_dB == 20:
                lam = 1e-1
        else:
            lam = 1e2
        y_ifft = cp.fft.ifft(y)
        p = cp.fft.ifft(Puse)
        x, info= tv.solve_lasso_regularized(p, y_ifft, lam=lam, tol=1e-6, rho = 1e-6, verbose=False)
        x = cp.fft.fft(x)
        x_lasso = x
        end_lasso = time.time()


        start_lasso = time.time()
        if real_data:
            if SNR_dB == 10:
                lam = 1e-1
            if SNR_dB == 15:
                lam = 1e-1
            if SNR_dB == 20:
                lam = 1e-1
        else:
            lam = 1e2
        y_ifft = cp.fft.ifft(y)
        p = cp.fft.ifft(Puse)
        x, info= tv.solve_tv_regularized(p, y_ifft, lam=lam, tol=1e-6, rho = 1e-6, verbose=False)
        x = cp.fft.fft(x)
        x_tv = x
        end_lasso = time.time()

        x_af = x_af*W
        x_lasso = x_lasso*W
        x_tv = x_tv*W
        x1 = x2*W

        xaf_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_af)))
        x_lasso_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_lasso)))
        x_tv_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_tv)))
        x1_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x1)))
        x_true_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_true)))
        y_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(y)))
        x2_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x2)))

        def get_range_IRW(target, uprate):
            max_value = np.max(np.abs(target))
            half_max = max_value/np.sqrt(2)
            valid = np.abs(target) > half_max
            irw = np.sum(valid)
            irw = irw*c0/(2*Fs*uprate)
            return irw

        print("x_af PSNR:", compute_psnr(x_af, x_true))
        print("x_lasso PSNR:", compute_psnr(x_lasso, x_true))
        print("y PSNR:", compute_psnr(y, x_true))
        print("x1 PSNR:", compute_psnr(x1, x_true))
        print("x_tv PSNR:", compute_psnr(x_tv, x_true))
        print("\r\n")

        for m in method:
            if m == "y":
                psnr_val = compute_psnr(y, x_true)
                ssim_val = ssim_1d(y_ifft.get(), x_true_ifft.get())[0]
                coherence_val_now = coherence(y_ifft.get(), x_true_ifft.get())
            elif m == "proposed":
                psnr_val = compute_psnr(x_af, x_true)
                ssim_val = ssim_1d(xaf_ifft.get(), x_true_ifft.get())[0]
                coherence_val_now = coherence(xaf_ifft.get(), x_true_ifft.get())
            elif m == "l1":
                psnr_val = compute_psnr(x_lasso, x_true)
                ssim_val = ssim_1d(x_lasso_ifft.get(), x_true_ifft.get())[0]
                coherence_val_now = coherence(x_lasso_ifft.get(), x_true_ifft.get())
            elif m == "l2":
                psnr_val = compute_psnr(x1, x_true)
                ssim_val = ssim_1d(x1_ifft.get(), x_true_ifft.get())[0]
                coherence_val_now = coherence(x1_ifft.get(), x_true_ifft.get())
            elif m == "tv":
                psnr_val = compute_psnr(x_tv, x_true)
                ssim_val = ssim_1d(x_tv_ifft.get(), x_true_ifft.get())[0]
                coherence_val_now = coherence(x_tv_ifft.get(), x_true_ifft.get())
            else:
                raise ValueError(f"Unknown method: {m}")
            
            psnr[i, method.index(m)] = psnr_val
            ssim[i, method.index(m)] = ssim_val
            coherence_val[i, method.index(m)] = coherence_val_now

    psnr_df = pd.DataFrame(psnr.get(), columns=method)
    ssim_df = pd.DataFrame(ssim.get(), columns=method)
    coherence_df = pd.DataFrame(coherence_val.get(), columns=method)


    psnr_df.to_csv(f"{path}/psnr_results_{SNR_dB}.csv", index=False)
    ssim_df.to_csv(f"{path}/ssim_results_{SNR_dB}.csv", index=False)
    coherence_df.to_csv(f"{path}/coherence_results_{SNR_dB}.csv", index=False)
        # print("x_af SSIM:", ssim_1d(xaf_ifft.get(), x_true_ifft.get())[0])
        # print("x_lasso SSIM:", ssim_1d(x_lasso_ifft.get(), x_true_ifft.get())[0])
        # print("y SSIM:", ssim_1d(y_ifft.get(), x_true_ifft.get())[0])
        # print("x1 SSIM:", ssim_1d(x1_ifft.get(), x_true_ifft.get())[0])
        # print("x_tv SSIM:", ssim_1d(x_tv_ifft.get(), x_true_ifft.get())[0])
        # print("x2 SSIM:", ssim_1d(x2_ifft.get(), x_true_ifft.get())[0])
        # print("\r\n")

        # print("x_af coherence:", coherence(xaf_ifft.get(), x_true_ifft.get()))
        # print("x_lasso coherence:", coherence(x_lasso_ifft.get(), x_true_ifft.get()))
        # print("y coherence:", coherence(y_ifft.get(), x_true_ifft.get()))
        # print("x1 coherence:", coherence(x1_ifft.get(), x_true_ifft.get()))
        # print("x_tv coherence:", coherence(x_tv_ifft.get(), x_true_ifft.get()))
        # print("x2 coherence:", coherence(x2_ifft.get(), x_true_ifft.get()))

