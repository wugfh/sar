import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
import cv2
import h5py
import imageio as iio
from matplotlib import font_manager
import scipy.io as sio
plt.rc("font", family="Times New Roman")
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 14

def time_frequency_estimate(path, data, Fs):
    # reverse the input data
    sig = data.squeeze()

    nperseg = min(256, sig.size)
    noverlap = nperseg // 2

    f, t, Zxx = signal.stft(
        sig,
        fs=Fs,
        window='hann',
        nperseg=nperseg,
        noverlap=noverlap,
        return_onesided=False
    )

    f = np.fft.fftshift(f)
    f = np.flip(f)
    Zxx = np.fft.fftshift(Zxx, axes=0)
    Zxx = Zxx/np.max(np.abs(Zxx))

    spec_db = 20 * np.log10(np.abs(Zxx) + 1e-12) # Normalize to 0 dB
    plt.figure(figsize=(8, 4))
    plt.pcolormesh(t*1e6, f/1e9, spec_db, shading='gouraud', cmap='jet', vmin=-60, vmax=0)
    plt.xlabel('time (us)', fontsize=18, fontweight='bold')
    plt.ylabel('frequency (GHz)', fontsize=18, fontweight='bold')
    cb = plt.colorbar(label='amplitude (dB)')
    cb.set_label('amplitude (dB)', fontsize=18, fontweight='bold')


    ax = plt.gca()
    for label in ax.get_xticklabels() + ax.get_yticklabels() + cb.ax.get_yticklabels():
        label.set_fontweight('bold')
        label.set_fontsize(14)
    
    plt.tight_layout()

    plt.savefig(path + "stft_before.png", dpi=1000, pad_inches=0)


def fscan_dramp(sig, Fr, Kfscan, Rc, c):
    [Na,Nr] = np.shape(sig)
    tau = 2*Rc/c + (np.arange(Nr)-Nr//2)*(1/Fr)
    tau = tau[np.newaxis, :]
    sig = sig*np.exp(-1j*np.pi*Kfscan*(tau)**2)

    return sig
def fscan_shift(sig, Fr, fc, Rc, c):
    [Na,Nr] = sig.shape
    tau = 2*Rc/c + (np.arange(Nr)-Nr//2)*(1/Fr)
    tau = tau[np.newaxis, :]
    sig = sig*np.exp(-1j*2*np.pi*fc*tau)
    return sig


def estimate_fscan_center(sig, Fr):
    Na,Nr = sig.shape
    sig_ffta = np.fft.fftshift(np.fft.fft(np.fft.fftshift(sig, axes=0), axis=0), axes=0)
    dphase = np.conj(sig_ffta[:,0:Nr-1])*(sig_ffta[:, 1:Nr])
    fc = (np.angle(dphase.mean()))/(2*np.pi)*Fr
    return fc
    

def estimate_kfscan(sig, Fr, c, Br, lambda_, theta_width):
    [Na,Nr] = sig.shape
    range_res = c/(2*Br)
    azimuth_res = lambda_/(2*theta_width)
    area = (int(3/azimuth_res), int(3/range_res))
    max_index1 = np.unravel_index(np.argmax(np.abs(sig[:,0:Nr//2])), sig[:,0:Nr//2].shape)
    max_index2 = np.unravel_index(np.argmax(np.abs(sig[:,Nr//2:])), sig[:,Nr//2:].shape)
    max_index2 = (max_index2[0], max_index2[1]+Nr//2)
    part1 = sig[:, max_index1[1]-area[1]//2:max_index1[1]+area[1]//2]
    part2 = sig[:, max_index2[1]-area[1]//2:max_index2[1]+area[1]//2]
    fc1 = estimate_fscan_center(part1, Fr)
    fc2 = estimate_fscan_center(part2, Fr)

    Tswath = (max_index2[1]/Fr - max_index1[1]/Fr)
    Kfscan = (fc2-fc1)/Tswath
    return Kfscan



single_vr = 63.5
fscan_vr = 70.2
c = 299792458
PRF = 1600
fs = 2.5e9
B = 2e9
H = 2922
phi = np.rad2deg(61.83)
Rc = 6371
fc = 35e9
lambda_ = c/fc
theta_width = np.deg2rad(2.5)

h5format = False

data_filename = "../fig/afscan/example_10_part6_focus.mat"

if h5format:
    with h5py.File(data_filename, "r") as data:
        fscan = np.array(data['sig'])
else:
    fscan = sio.loadmat("../fig/afscan/par_focus_super_100_bigscene_win_unrecovered.mat")['focus']
    recovery = sio.loadmat("../fig/afscan/par_focus_super_100_bigscene_win_proposed.mat")['focus']



if h5format:
    # kfscan = estimate_kfscan(fscan, fs, c, B, lambda_, np.deg2rad(phi))
    # fscan = fscan_dramp(fscan, fs, kfscan, Rc, c)
    # f_center = estimate_fscan_center(fscan, fs)
    # fscan = fscan_shift(fscan, fs, f_center, Rc, c)
    time_frequency_estimate("../fig/afscan/", fscan[12500, :], fs)
    exit()

fscan_bench = np.abs(fscan[200:300, 2259:2330]).mean()
recovery_bench = np.abs(recovery[200:300, 2259:2330]).mean()


fscan_power_mean = np.percentile(np.abs(fscan), 75, axis=0)
recovery_power_mean = np.percentile(np.abs(recovery), 75, axis=0)
print("shape of fscan power mean: ", fscan_power_mean.shape)
fscan_snr = 20*np.log10(fscan_power_mean/fscan_bench)
recovery_snr = 20*np.log10(recovery_power_mean/recovery_bench)



H = 2922
phi = np.rad2deg(61.83)
Rc = 6371
range_swath = (np.arange(fscan.shape[1])-fscan.shape[1]//2) * c / (2 * fs) + Rc
doa = np.arccos(H/range_swath)
ground_swath = H*np.tan(doa)
ground_swath = ground_swath - ground_swath[0]

ksize = 50/(ground_swath[1] - ground_swath[0])
fscan_snr = np.convolve(fscan_snr, np.ones(int(ksize))/int(ksize), mode='same')
recovery_snr = np.convolve(recovery_snr, np.ones(int(ksize))/int(ksize), mode='same')

th = np.arange(3, 12, 1)
fscan_swath_list = []
recovery_swath_list = []

for th in range(3, 12):
    fscan_thresh = fscan_snr > th
    recovery_thresh = recovery_snr > th
    fscan_left = 0
    fscan_right = 0
    recovery_left = 0
    recovery_right = 0
    for i in range(len(fscan_thresh)-1):
        if fscan_left == 0 and fscan_thresh[i] == True:
            fscan_left = i
        if recovery_left == 0 and recovery_thresh[i] == True:
            recovery_left = i
    for i in range(len(fscan_thresh)-1, 0, -1):
        if fscan_right == 0 and fscan_thresh[i] == True:
            fscan_right = i
        if recovery_right == 0 and recovery_thresh[i] == True:
            recovery_right = i
    fscan_swath = ground_swath[fscan_right] - ground_swath[fscan_left]
    recovery_swath = ground_swath[recovery_right] - ground_swath[recovery_left]
    fscan_swath_list.append(fscan_swath)
    recovery_swath_list.append(recovery_swath)
print("max SNR: fscan: {} dB, recovery: {} dB".format(np.max(fscan_snr), np.max(recovery_snr)))

fig = plt.figure(figsize=(8, 4))
ax = fig.gca()
plt.plot(ground_swath, fscan_snr, label="Unrecovered", linewidth=2)
plt.plot(ground_swath, recovery_snr, label="Alg 2", linewidth=2)
# plt.axhline(y=4, color='k', linestyle='--', label="4 dB SNR threshold")
plt.xlabel("Ground (m)", fontsize=27, fontweight='bold')
plt.ylabel("SNR (dB)", fontsize=27, fontweight='bold')
ax.minorticks_on()
plt.legend(fontsize=21)
plt.grid()
for label in ax.get_xticklabels() + ax.get_yticklabels():
    label.set_fontweight('bold')
    label.set_fontsize(21)
plt.tight_layout()
plt.savefig("../fig/afscan/snr_recovery.pdf", dpi=300)





