import numpy as np
import cupy as cp
import matplotlib.pyplot as plt 
import pandas as pd
import scipy.interpolate as interpolate
import tqdm
from spectrum_recovery import solve_c_based_cg, solve_c_based_cg_batch, build_annihilating_filter_batch
import scipy.io as sio
import imageio as iio
from matplotlib import font_manager
from image_entropy import compute_image_entropy, compute_enl
import tv


my_font = font_manager.FontProperties(fname="C:/Windows/Fonts/simsun.ttc")
from matplotlib import font_manager

plt.rc("font", family=my_font.get_name())
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 14

part = 130
path = f"F:\\sar\\fig\\afscan\\focus_all_{part}.mat"


focus = sio.loadmat(path)['focus_all']

print(focus.shape)
if focus.shape[0] < focus.shape[1]:
    focus = focus.T

Fs = 2.5e9

B = 2e9
blk_num = 6
inter = focus.shape[1]//blk_num
pad_width = inter//10

array_len = pad_width*2+inter

start_100 = 9500
start_70 = 7300
start_130 = 9000

focus = focus[start_130:start_130+1000, :]
[Na,Nr] = focus.shape
batch_size = 8

freq = (cp.arange(array_len)-array_len//2)*(Fs/array_len)

win_len = 320/3000*array_len
ax = cp.arange(-array_len/2, array_len/2, 1)
# shift = Nr//4
shift = 0
window =  cp.exp(-0.5 * ((ax+shift) / win_len) ** 2)
window = window / cp.sqrt(cp.sum(window**2)) 

# data_path = "../data/250925KaAntenna/1-35-e.xlsx"
# data = pd.read_excel(data_path, header=1)
# r_angle = (cp.array(data['Elevation (deg)'])) ## rad
# r_pattern = cp.array(data['Amplitude (dB)']) ## dB
# ant_gain_func = interpolate.interp1d(r_angle.get(), r_pattern.get(), kind='cubic', fill_value="extrapolate")
# plt.figure()
# plt.plot(r_angle.get(), ant_gain_func(r_angle.get()), label = "Antenna gain")
# plt.xlabel('Elevation Angle (rad)'); plt.ylabel('Antenna gain (dB)')
# plt.grid(alpha=0.3)
# plt.legend()
# plt.savefig("../fig/spectrum_recovery/antenna_gain.png", dpi=300)

# fc = np.array([34e9,35e9,36e9])
# theta = np.array([17.9416367435066, 14.2959686223657, 10.9066262820108])  # 测量角度（度）
# param = np.polyfit(fc, theta, 2)
# doa_ant = param[0]*(freq)**2 + param[1]*freq + param[2] 
# print("doa_ant:{}-{}".format(cp.min(doa_ant).get(), cp.max(doa_ant).get()))
# P1 = cp.array(ant_gain_func(doa_ant.get()))
# P1 = 10**(P1/20)                           
# P2 = P1**2                                 # two‑way voltage
# P2 = P2 / cp.sqrt(cp.sum(P2**2))                            # normalise to unit energy
# window = P2

M = array_len//2-1

filter_order = M
thresh = -30
focus_temp = np.zeros_like(focus)
lam = cp.ones((filter_order)) /(array_len*filter_order)*10
norm = cp.sqrt(cp.sum(lam**2))
print(norm)
freq = (cp.arange(array_len)-array_len//2)*Fs/array_len
noise_win = (cp.abs(freq) >  B/2)
method = "shrink_cumsum"
for start in tqdm.tqdm(range(0, Na, batch_size), 
                    total=np.ceil(Na/batch_size), 
                    desc="Super-resolution (batched GPU)"):
    
    end = min(start + batch_size, Na)
    for blk in range(blk_num):

        if blk == 0:
            batch = cp.array(focus[start:end, inter*blk:inter*(blk+1)+pad_width])
            batch = cp.pad(batch, ((0,0), (pad_width, 0)), "reflect")
        elif blk == blk_num-1:
            batch = cp.array(focus[start:end, inter*blk-pad_width:inter*(blk+1)])
            batch = cp.pad(batch, ((0,0), (0, pad_width)), "reflect")
        else:
            batch = cp.array(focus[start:end, inter*blk-pad_width:inter*(blk+1)+pad_width])

        batch_fft = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(batch, axes=1), axis=1), axes=1)

        noise_floor = cp.mean(cp.mean(cp.abs(batch_fft[:, noise_win])**2))
        snr = 10 * cp.log10((cp.max(cp.max(cp.abs(batch)**2))) / noise_floor)

        hy0 = cp.zeros((batch_fft.shape[0], 1, M))
        lam = cp.zeros((batch_fft.shape[0], filter_order)) /(Nr*filter_order)
        batch_temp = solve_c_based_cg_batch(batch_fft, window, hy0, 0, eps=1e-6)
        window = cp.squeeze(cp.sum(cp.abs(batch_fft), axis=0))
        window = cp.convolve(window, cp.ones(int(10))/int(10), mode='same')
        window = window/cp.sqrt(cp.sum(window**2))

        for i in range(0,1):
            hy = build_annihilating_filter_batch(batch_temp, M, norm)
            hy = cp.sqrt(hy)
            hy = hy/cp.sqrt(cp.sum(hy**2))
            hy = cp.fft.ifft(hy, axis=2)
            batch_temp = solve_c_based_cg_batch(batch_fft, window, hy, cp.array([10]), eps=0)
        batch_fft = batch_temp
        # for i in range(batch_size):
        #     y = batch_fft[i, :]
        #     lam = 1e1
        #     y_ifft = cp.fft.ifft(y)
        #     p = cp.fft.ifft(window)
        #     x, info= tv.solve_lasso_regularized(p, y_ifft, lam=lam, tol=1e-6, rho = 1e-4, verbose=False)
        #     x = cp.fft.fft(x)
        #     batch_fft[i, :] = x

        batch_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(batch_fft, axes=1), axis=1), axes=1)
        focus_temp[start:end, inter*blk:inter*(blk+1)] = batch_ifft[:, pad_width:-pad_width].get()
        # focus_temp[start:end, inter*blk:inter*(blk+1)] = batch_ifft[:, :].get()

focus = focus_temp
tif_path = f"../fig/afscan/par_focus_super_{part}_{filter_order}_win_{method}.tif"
image_abs = np.abs(focus)
image_norm = (image_abs / image_abs.max() * 65535).astype(np.uint16)
iio.imwrite(tif_path, image_norm)

mat_path = f"../fig/afscan/par_focus_super_{part}_{filter_order}_win_{method}.mat"
sio.savemat(mat_path, {"focus": focus})


freq = np.arange(-Nr/2, Nr/2, 1) * Fs/Nr
# rect_win = np.kaiser(Nr, 3)
rect_win = np.abs(freq) < B/2
focus_all = np.fft.fftshift(np.fft.fft(np.fft.fftshift(np.array(focus), axes=1), axis=1), axes=1)
focus_all = focus_all*rect_win[np.newaxis, :]
focus_all = np.fft.ifftshift(np.fft.ifft(np.fft.ifftshift(focus_all, axes=1), axis=1), axes=1)
image_abs = np.abs(focus_all)
image_norm = (image_abs / image_abs.max() * 65535).astype(np.uint16)
iio.imwrite(f"../fig/afscan/par_focus_super_rect_{part}_{filter_order}_win_{method}.tif", image_norm)


multi_60_entropy = compute_image_entropy("../fig/afscan/par_focus_super_rect_100_166.tif", bins=65536)
multi_200_entropy = compute_image_entropy("../fig/afscan/par_focus_super_rect_100_600.tif", bins=65536)
bench_entropy = compute_image_entropy("../fig/afscan/par_focus_super_rect_100_0.tif", bins=65536)

area = (50, 150, 850, 920)
enl_60 = compute_enl("../fig/afscan/par_focus_super_100_166.mat", area)
bench_enl = compute_enl("../fig/afscan/par_focus_super_100_0.mat", area)
enl_200 = compute_enl("../fig/afscan/par_focus_super_100_600.mat", area)



print(f"multi_60_entropy: {multi_60_entropy}")
print(f"multi_200_entropy: {multi_200_entropy}")
print(f"bench_entropy: {bench_entropy}")

print("\r\n")
print(f"enl_60: {enl_60}")
print(f"bench_enl: {bench_enl}")
print(f"enl_200: {enl_200}")