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
from  dot_estimate import DotEstimator
import tqdm
from spectrum_recovery import solve_c_based_cg_approximate, build_annihilating_filter, antenna_pattern_pr, build_annihilating_filter_batch, solve_c_based_cg_batch

# --- Waveform (from fscan.py) ---
B        = 2e9                    # bandwidth [Hz]
Fs       = 2.5e9                # sampling rate
Tp       = 10e-7                  # pulse width [s] (from BeamScan)
Kr       = B / Tp                 # chirp rate [Hz/s]
f0       = 35e9 
# --- Derived ---

c0 = 3e8
beta     = cp.deg2rad(45)         # antenna mounting angle
phi      = beta + cp.deg2rad(14.3)  # swath centre look angle
H_plat   = 3e3                    # platform height [m]
theta_c  = cp.deg2rad(0)          # squint angle



data_path = "F:\\sar\\fig\\spectrum_recovery\\simulation_point.mat"
data = sio.loadmat(data_path)["focus_all"]
data = np.array(data)
# kfscan = 244557127675229.1
# [Na,Nr] = np.shape(data)
# tau = (np.arange(Nr)-Nr//2)*(1/Fs)
# tau = tau[np.newaxis, :]
# data = data*np.exp(-1j*np.pi*kfscan*(tau)**2)


max_pos = np.unravel_index(np.argmax(np.abs(data)), data.shape)
area = (int(1.5/(70/2000)), int(6/(c0/(2*Fs))))

point = data[max_pos[0]-area[0]:max_pos[0]+area[0], max_pos[1]-area[1]:max_pos[1]+area[1]]
# point = data[max_pos[0]-area[0]:max_pos[0]+area[0], :]
point = cp.array(point)
batch = point
batch_size = point.shape[0]
point_out = cp.zeros_like(point)
M = point.shape[1]//2-1

Nr       = point.shape[1]                     # number of samples
print("Nr:{}".format(Nr))
Tr       = Nr / Fs                     # pulse duration [s]
df       = Fs / Nr                      # frequency resolution
freq     = f0 + (cp.arange(Nr) - Nr // 2) * df   # frequency axis [Hz]

Na = point.shape[0]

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
P2 = cp.roll(P2, -10)


data_path = "F:\\sar\\fig\\spectrum_recovery\\win_estimate.mat"
data = sio.loadmat(data_path)["focus_all"]
data = np.array(data)
max_pos = np.unravel_index(np.argmax(np.abs(data)), data.shape)
window = cp.squeeze(data[max_pos[0],  max_pos[1]-area[1]:max_pos[1]+area[1]])
# window = cp.squeeze(data[max_pos[0], :])
window = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(window)))
# window = P2
window = cp.abs(window)
window = window/cp.sqrt(cp.sum(window**2))



batch_fft = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(batch, axes=1), axis=1), axes=1)
# window = cp.squeeze(cp.abs(batch_fft[point.shape[0]//2]))
# window = cp.convolve(window, cp.ones(int(10))/int(10), mode='same')
# window = window/cp.sqrt(cp.sum(window**2))

plt.figure()
plt.plot(20*cp.log10(window).get(), label="window")
plt.plot(20*cp.log10(P2).get(), label="P2")
plt.legend()
plt.savefig("../fig/spectrum_recovery/2d_window")

# hy0 = cp.zeros((batch_fft.shape[0], 1, M))
# lam = cp.zeros((batch_fft.shape[0], M)) /(Nr*M)
# batch_temp = solve_c_based_cg_batch(batch_fft, window, hy0, 0, eps=1e-6)

batch_temp = batch_fft
lam1 = cp.arange(0, M+1)**(-0.5)
lam1[0] = 0
lam1 = cp.cumsum(lam1)

lam1 = lam1/cp.sqrt(cp.sum(lam1**2))
lam_all = 1e-1
batch_temp = batch_fft.copy()

fig = plt.figure()
ax = fig.gca()
for i in tqdm.tqdm(range(40)):
    if i % 5 == 0:
        ax.plot(20*cp.log10(cp.abs(batch_temp[batch_temp.shape[0]//2, :])).get(), label="iter {}".format(i))
    hy = build_annihilating_filter_batch(batch_temp, M, lam1)
    hy = cp.fft.ifft(hy, axis = 2)
    batch_temp = solve_c_based_cg_batch(batch_fft, window, hy, lam=cp.array([lam_all]), eps=0, tol=1e-8)
ax.legend()
ax.grid(True, which='major', color='0.75', ls=':', lw=0.6, alpha=0.8)
ax.minorticks_on()
ax.set_ylabel("Magnitude (dB)")
plt.savefig("../fig/spectrum_recovery/2d_iterative.png") 
batch_fft = batch_temp
# for j in tqdm.tqdm(range(batch_size)):
#     x_pre = None
#     y = batch_fft[j, :]
#     xt = y
#     while x_pre is None or cp.sqrt(cp.sum(cp.abs(xt - x_pre)**2))/cp.sqrt(cp.sum(cp.abs(x_pre)**2)) > 1e-1:
#         x_pre = xt
#         start = time.time()
#         hy, _ = build_annihilating_filter(xt, M, 0, filter_cnt=M+1)
#         end = time.time()
#         # print("diff time:", end-start)
#         h_pad = cp.zeros((hy.shape[0], Nr), dtype=cp.complex128)
#         h_len = min(hy.shape[1], Nr)
#         h_pad[:, :h_len] = cp.asarray(hy[:, :h_len])
#         hy_fft = cp.fft.fft(h_pad, axis=1)
#         hy_fft = (cp.sum((cp.abs(hy_fft)**2*lam1[:, None]), axis=0))

#         hy_fft = cp.sqrt(hy_fft)
#         hy_fft = hy_fft/cp.sqrt(cp.sum(hy_fft**2))
#         hy_relax = cp.fft.ifft(hy_fft)

#         x_af = solve_c_based_cg_approximate(y, window, hy_relax[None, :], lam=cp.array([lam_all]), eps=0, tol=1e-8, warm_start=xt)
#         xt = x_af
#     batch_fft[j, :] = xt




# for i in tqdm.tqdm(range(batch_size)):
#     y = cp.squeeze(batch_fft[i, :])
#     lam = 1e1
#     y_ifft = (cp.fft.ifft((y)))
#     p = cp.fft.ifft(window)
#     x, info= tv.solve_lasso_regularized(p, y_ifft, lam=lam, tol=1e-6, rho = 1e-2, verbose=False)
#     x = (cp.fft.fft((x)))
#     batch_fft[i, :] = x

# for i in tqdm.tqdm(range(batch_size)):
#     y = batch_fft[i, :]
#     lam = 1
#     y_ifft = cp.fft.ifft(y)
#     p = cp.fft.ifft(window)
#     x, info= tv.solve_tv_regularized(p, y_ifft, lam=lam, tol=1e-6, rho = 1e-3, verbose=False)
#     x = cp.fft.fft(x)
#     batch_fft[i, :] = x

batch_fft[:, cp.abs(freq-f0) > B/2] = 0

plt.figure()
plt.plot(20*cp.log10(cp.abs(batch_fft[batch_fft.shape[0]//2, :])).get())
plt.savefig("../fig/spectrum_recovery/2d_out_spectrum.png")

batch_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(batch_fft, axes=1), axis=1), axes=1)
# focus_temp[start:end, inter*blk:inter*(blk+1)] = batch_ifft[:, pad_width:-pad_width].get()
point_out[:, :] = batch_ifft[:, :]


dot_estimator = DotEstimator(1, c0, 70, 2000, Fs, "../fig/spectrum_recovery/2d_")
dot_estimator.dot_estimate(point_out.get(), (int(1/(70/2000)), int(3/(c0/(2*Fs)))), 16)
