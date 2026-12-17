import numpy as np
import cupy as cp
import matplotlib.pyplot as plt 
import pandas as pd
import scipy.interpolate as interpolate
import tqdm
from spectrum_recovery import solve_c_based_cg, solve_c_based_cg_batch, build_annihilating_filter_batch, build_annihilating_filter
import scipy.io as sio
import imageio as iio
from matplotlib import font_manager
from image_entropy import compute_image_entropy, compute_enl
import tv



plt.rc("font", family="Times New Roman")
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 14


method = "tv"

ERROR_LAMBDA = True


Fs = 2.5e9

B = 2e9


start_100 = 9500
start_70 = 7300
start_130 = 9000

scene = "compare"
pad_scene = 20

print("Scene: {}".format(scene))
print("Method: {}".format(method))

if scene == "bigpoint":
    part = 100
    path = f"F:\\sar\\fig\\afscan\\focus_all_{part}.mat"
    focus = sio.loadmat(path)['focus_all']
    print(focus.shape)
    if focus.shape[0] < focus.shape[1]:
        focus = focus.T
    data = focus
    bigpoint_scene = focus[start_100:start_100+1000, 1500:2300]
    focus = bigpoint_scene


if scene == "weak":
    part = 100
    path = f"F:\\sar\\fig\\afscan\\focus_all_{part}.mat"
    focus = sio.loadmat(path)['focus_all']
    print(focus.shape)
    if focus.shape[0] < focus.shape[1]:
        focus = focus.T
    data = focus
    weak_scene = focus[start_100+430:start_100+630, 1650:1850]
    focus = weak_scene

if scene == "point":
    part = 100
    path = f"F:\\sar\\fig\\afscan\\focus_all_{part}.mat"
    focus = sio.loadmat(path)['focus_all']
    print(focus.shape)
    if focus.shape[0] < focus.shape[1]:
        focus = focus.T
    data = focus
    point_scene = focus[start_100+600:start_100+800, 1600:1800]
    focus = point_scene

if scene == "grass":
    part = 70
    path = f"F:\\sar\\fig\\afscan\\focus_all_{part}.mat"
    focus = sio.loadmat(path)['focus_all']
    print(focus.shape)
    if focus.shape[0] < focus.shape[1]:
        focus = focus.T
    data = focus
    grass_scene = focus[7900:8100, 1450:1650]
    # grass_scene = focus[start_130:start_130+1000, :]
    focus = grass_scene

if scene == "car":
    part = 70
    path = f"F:\\sar\\fig\\afscan\\example_10_part6_focus_all_{part}.mat"
    focus = sio.loadmat(path)['focus_all']
    print(focus.shape)
    if focus.shape[0] < focus.shape[1]:
        focus = focus.T
    data = focus
    car_scene = focus[7900:8100, 1750:1950]
    # grass_scene = focus[start_130:start_130+1000, :]
    focus = car_scene

if scene == "bigscene":
    part = 100
    path = f"F:\\sar\\fig\\afscan\\focus_all_{part}.mat"
    focus = sio.loadmat(path)['focus_all']
    print(focus.shape)
    if focus.shape[0] < focus.shape[1]:
        focus = focus.T
    data = focus
    point_scene = focus[start_100:start_100+1000, :]
    focus = point_scene

if scene == "compare":
    part = 100
    path = f"F:\\sar\\fig\\afscan\\focus_all_{part}.mat"
    focus = sio.loadmat(path)['focus_all']
    print(focus.shape)
    if focus.shape[0] < focus.shape[1]:
        focus = focus.T
    data = focus
    fscan_area = (421-100, 621-100, 291, 491)
    point_scene = focus[start_100+fscan_area[0]:start_100+fscan_area[1], fscan_area[2]-pad_scene:fscan_area[3]+pad_scene]
    focus = point_scene


[Na,Nr] = focus.shape
batch_size = 8

blk_num = 1
inter = focus.shape[1]//blk_num
pad_width = 0

array_len = pad_width*2+inter



freq = (cp.arange(array_len)-array_len//2)*(Fs/array_len) + 35e9

pattern_path = "../data/250925KaAntenna/1-35-e.xlsx"
pattern = pd.read_excel(pattern_path, header=1)
r_angle = (cp.array(pattern['Elevation (deg)'])) ## rad
r_pattern = cp.array(pattern['Amplitude (dB)']) ## dB
ant_gain_func = interpolate.interp1d(r_angle.get(), r_pattern.get(), kind='cubic', fill_value="extrapolate")


fc = np.array([34e9,35e9,36e9])
theta = np.array([17.9416367435066, 14.2959686223657, 10.9066262820108])  # 测量角度（度）
param = np.polyfit(fc, theta, 2)
doa_ant = param[0]*(freq)**2 + param[1]*freq + param[2] 
print("doa_ant:{}-{}".format(cp.min(doa_ant).get(), cp.max(doa_ant).get()))
P1 = cp.array(ant_gain_func(doa_ant.get()))
P1 = 10**(P1/20)                           
P2 = P1**2                                 # two‑way voltage
P2 = P2 / cp.max(cp.abs(P2))                            # normalise to unit energy

window_all = cp.zeros((array_len), dtype=complex)
# if part == 70:
#     max_pos = (8213,1502)
# else:
window_num = 10
for i in range(window_num):
    max_pos = np.unravel_index(np.argmax(np.abs(data)), data.shape)
    window = cp.squeeze(data[max_pos[0],  max_pos[1]-focus.shape[1]//(blk_num*2):max_pos[1]+focus.shape[1]//((blk_num*2))])
    # window = cp.squeeze(data[max_pos[0], :])
    window = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(window)))
    # window = cp.convolve(window, cp.hanning(10), mode='same')
    window_all += cp.abs(window)/cp.max(cp.abs(window))

window_all = cp.abs(window_all)/window_num
window_all = cp.abs(window_all)/cp.max(cp.abs(window_all))
plt.figure()
plt.plot(freq.get()/1e9, 20*cp.log10(window_all).get())
plt.xlabel("Frequency (GHz)")
plt.ylabel(" Normalized Magnitude (dB)")
ax = plt.gca()
ax.grid(True, which='major', color='0.75', ls=':', lw=0.6, alpha=0.8)
ax.minorticks_on()
plt.savefig("../fig/spectrum_recovery/recovery_window.pdf", dpi=300, bbox_inches='tight')

window = window_all




M = array_len//2-1

filter_order = M
thresh = -30
focus_temp = np.zeros_like(focus)
lam = cp.ones((filter_order)) /(array_len*filter_order)*10
norm = cp.sqrt(cp.sum(lam**2))
print(norm)
freq = (cp.arange(array_len)-array_len//2)*Fs/array_len
noise_win = (cp.abs(freq) >  B/2)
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

        lam1 = cp.arange(0, M+1)
        lam1 = lam1/cp.sqrt(cp.sum(lam1**2))
        lam_all = 1e1
        if method == "proposed":
            batch_temp = batch_fft.copy()
            for i in (range(3)):
                hy = build_annihilating_filter_batch(batch_temp, M)
                hy = cp.fft.ifft(hy, axis = 2)
                batch_temp = solve_c_based_cg_batch(batch_fft, window, hy, lam=cp.array([lam_all]), eps=0, tol=1e-8) 
            batch_fft = batch_temp
        if method == "l1":
            for i in range(batch_size):
                y = batch_fft[i, :]
                lam = 1e-5
                y_ifft = cp.fft.ifft(y)
                p = cp.fft.ifft(window)
                x, info= tv.solve_lasso_regularized(p, y_ifft, lam=lam, tol=1e-6, rho = 1e-7, verbose=False)
                x = cp.fft.fft(x)
                batch_fft[i, :] = x
        if method == "tv":
            for i in range(batch_size):
                y = batch_fft[i, :]
                lam = 1e-5
                y_ifft = cp.fft.ifft(y)
                p = cp.fft.ifft(window)
                x, info= tv.solve_tv_regularized(p, y_ifft, lam=lam, tol=1e-6, rho = 1e-7, verbose=False)
                x = cp.fft.fft(x)
                batch_fft[i, :] = x
        if method == "unrecovered":
            pass

        batch_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(batch_fft, axes=1), axis=1), axes=1)
        focus_temp[start:end, inter*blk:inter*(blk+1)] = batch_ifft[:, :].get()

focus = focus_temp[:, pad_scene:focus_temp.shape[1]-pad_scene]

mat_path = f"../fig/afscan/par_focus_super_{part}_{scene}_win_{method}.mat"
sio.savemat(mat_path, {"focus": focus})

freq = (np.arange(focus.shape[1])-focus.shape[1]//2)*(Fs/focus.shape[1])
# rect_win = np.kaiser(Nr, 3)
rect_win = np.abs(freq) < B/2
focus_all = np.fft.fftshift(np.fft.fft(np.fft.fftshift(np.array(focus), axes=1), axis=1), axes=1)
focus_all = focus_all*rect_win[np.newaxis, :]
focus_all = np.fft.ifftshift(np.fft.ifft(np.fft.ifftshift(focus_all, axes=1), axis=1), axes=1)
image_abs = np.abs(focus_all)
image_norm = (image_abs / image_abs.max() * 65535).astype(np.uint16)
iio.imwrite(f"../fig/afscan/par_focus_super_rect_{part}_{scene}_win_{method}.tif", image_norm)

