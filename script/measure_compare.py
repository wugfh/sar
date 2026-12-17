import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
import cv2
import h5py
import imageio as iio
from matplotlib import font_manager
import scipy.io as sio
import pandas as pd
from skimage.metrics import structural_similarity as ssim
plt.rc("font", family="Times New Roman")
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 14

def complex_psnr(img1, img2):
    img1 = img1/np.abs(img1).max()
    img2 = img2/np.abs(img2).max()
    mse = np.mean(np.abs(img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * np.log10(1 / np.sqrt(mse))
    return psnr

def coherence(img1, img2):
    img1 = img1/np.abs(img1).max()
    img2 = img2/np.abs(img2).max()
    img_conj = img1*np.conj(img2)
    img1_norm = np.sqrt(np.sum(np.sum(np.abs(img1)**2)))
    img2_norm = np.sqrt(np.sum(np.sum(np.abs(img2)**2)))
    return np.sum(np.sum(np.abs(img_conj)))/(img1_norm*img2_norm)

def ssim_img(img1, img2):
    img1 = img1/np.abs(img1).max()
    img2 = img2/np.abs(img2).max()
    ssim_value = ssim(np.abs(img1), np.abs(img2), data_range=1)
    return ssim_value

data_csv = "F:/sar/doc/Manuscript/signal on fsar/measured/measure_compare/image_relative.csv"
data_csv = pd.read_csv(data_csv, header=0)

tag_list = data_csv["fscan_tag"].values
part_list = data_csv["fscan_part"].values
single_tag_list = data_csv["single_tag"].values
single_part_list = data_csv["single_part"].values
single_y_pos_list = data_csv["single_y"].values
single_x_pos_list = data_csv["single_x"].values
method_list = ["unrecovered", "proposed", "l1", "tv"]


psnr_array = np.zeros((len(tag_list), len(method_list)))
ssim_array = np.zeros((len(tag_list), len(method_list)))
coherence_array = np.zeros((len(tag_list), len(method_list)))


for i in range(len(tag_list)):
    tag = tag_list[i]
    part = part_list[i]
    single_tag = single_tag_list[i]
    single_part = single_part_list[i]
    for m in method_list:
        fscan_path =  f"../fig/measure_compare/par_focus_super_{tag}_{part}_win_{m}.mat"
        fscan_data = sio.loadmat(fscan_path)['focus']
        single_path = f"../fig/measure_compare/par_focus_super_{single_tag}_{single_part}_win_single.mat"
        single_data = sio.loadmat(single_path)['focus']

        psnr_value = complex_psnr(fscan_data, single_data)
        coherence_value = coherence(fscan_data, single_data)
        ssim_value = ssim_img(fscan_data, single_data)

        psnr_array[i, method_list.index(m)] = psnr_value
        coherence_array[i, method_list.index(m)] = coherence_value
        ssim_array[i, method_list.index(m)] = ssim_value

psnr_df = pd.DataFrame(psnr_array, columns=method_list)
coherence_df = pd.DataFrame(coherence_array, columns=method_list)
ssim_df = pd.DataFrame(ssim_array, columns=method_list)

psnr_df.to_csv("F:/sar/doc/Manuscript/signal on fsar/measured/measure_compare/psnr.csv", index=False)
coherence_df.to_csv("F:/sar/doc/Manuscript/signal on fsar/measured/measure_compare/coherence.csv", index=False)
ssim_df.to_csv("F:/sar/doc/Manuscript/signal on fsar/measured/measure_compare/ssim.csv", index=False)
