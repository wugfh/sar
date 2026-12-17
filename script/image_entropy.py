import numpy as np
from PIL import Image
import argparse
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import cv2
import cupy as cp
import scipy.io as sio
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy import ndimage as ndi
import pandas as pd

def compute_image_entropy(image_path: str, bins: int = 256) -> float:
    """
    Calculate the Shannon entropy of an image.

    Parameters
    ----------
    image_path : str
        Path to the image file.
    bins : int
        Number of histogram bins (default 256 for 8-bit images).

    Returns
    -------
    float
        Shannon entropy value in bits.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    pixels = np.asarray(img, dtype=np.uint16)
  
    # Compute histogram and normalize to probabilities
    hist, _ = np.histogram(pixels, bins=bins, range=(0, bins))
    probs = hist / hist.sum()

    # Remove zero entries to avoid log2(0)
    probs = probs[probs > 0]

    entropy = -np.sum(probs * np.log2(probs))
    return entropy


def compute_rgb_entropy(image_path: str, bins: int = 256) -> dict:
    """
    Calculate Shannon entropy per channel for an RGB image.

    Parameters
    ----------
    image_path : str
        Path to the image file.
    bins : int
        Number of histogram bins.

    Returns
    -------
    dict
        Entropy values for each channel ('R', 'G', 'B') and the average.
    """
    img = Image.open(image_path).convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)

    entropies = {}
    for i, ch in enumerate(["R", "G", "B"]):
        channel = arr[:, :, i]
        hist, _ = np.histogram(channel, bins=bins, range=(0, bins))
        probs = hist / hist.sum()
        probs = probs[probs > 0]
        entropies[ch] = -np.sum(probs * np.log2(probs))

    entropies["average"] = np.mean(list(entropies.values()))
    return entropies

def compute_enl(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img = np.abs(img)
    u = img.mean()
    sigma = img.var(ddof=1)
    enl = (u**2) / (sigma)
    return enl

def coherence(z1, z2, eps=1e-12):
    """
    γ = |Σ z1·z2*| / sqrt(Σ|z1|² · Σ|z2|²)   ∈ [0,1]
    · 自动免疫全局常量相位
    · 幅度大的点权重自然更大（低 SNR 区自动被压制）
    """
    z1 = np.asarray(z1, complex); z2 = np.asarray(z2, complex)
    num = np.abs(np.vdot(z1, z2))                    # vdot 会共轭第 1 个参数
    den = np.sqrt(np.vdot(z1, z1).real * np.vdot(z2, z2).real)
    return float(num / (den + eps))

def compute_psnr(x, x_true):
    x_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x)))
    x_true_ifft = cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(x_true)))
    x_ifft = x_ifft/cp.max(cp.abs(x_ifft))
    x_true_ifft = x_true_ifft/cp.max(cp.abs(x_true_ifft))
    mse = cp.mean(cp.abs(x_ifft - x_true_ifft)**2)
    psnr = 20 * cp.log10(cp.max(cp.abs(x_ifft)) / cp.sqrt(mse))
    return psnr

def ssim_1d(x, y, win=11, sigma=1.5, L=None, K1=0.01, K2=0.03,
            window="gaussian", trim_edges=True):
    """一维 SSIM。返回 (MSSIM, 逐点 SSIM 曲线)。"""
    x = np.asarray(np.abs(x), dtype=float)
    y = np.asarray(np.abs(y), dtype=float)
    assert x.shape == y.shape
    if L is None:                      # 动态范围：建议显式传入
        L = max(np.abs(x).max() - np.abs(x).min(), np.abs(y).max() - np.abs(y).min())
    C1, C2 = (K1 * L) ** 2, (K2 * L) ** 2
    if window == "gaussian":
        trunc = ((win - 1) / 2) / sigma          # 支撑恰好 ≈ win
        f = lambda a: gaussian_filter1d(a, sigma, truncate=trunc, mode="reflect")
    else:
        f = lambda a: uniform_filter1d(a, win, mode="reflect")
    mx, my   = f(x), f(y)
    sxx = f(x * x) - mx * mx
    syy = f(y * y) - my * my
    sxy = f(x * y) - mx * my
    sxx, syy = np.maximum(sxx, 0), np.maximum(syy, 0)   # 数值误差
    num = (2 * mx * my + C1) * (2 * sxy + C2)
    den = (mx * mx + my * my + C1) * (sxx + syy + C2)
    smap = num / den
    if trim_edges:
        h = win // 2
        smap = smap[h:len(smap) - h] if len(smap) > 2 * h else smap
    return float(smap.mean()), smap


def cv_contrast(path, eps=1e-12):
    """IC = std(|I|) / mean(|I|)"""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    a = np.asarray(img, dtype=np.uint16)
    return float(a.std(ddof=0) / (a.mean() + eps))
# ------------------ 3. IS 梯度锐度 ------------------
def gradient_sharpness(path, mode='normalized', sigma=0.0, eps=1e-12):
    """
    mode: 'normalized' -> E[|∇I|^2] / mean(I)^2
          'ratio'      -> sqrt(sum|∇I|^2 / sum I^2)
          'energy'     -> E[|∇I|^2]  (Tenengrad)
    sigma: 先做的高斯平滑尺度, 建议 0~1, 用于抑制斑点噪声
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    a = np.asarray(img, dtype=np.uint16)

    if sigma > 0:
        a = ndi.gaussian_filter(a, sigma, mode='reflect')
    gx = ndi.sobel(a, axis=1, mode='reflect')
    gy = ndi.sobel(a, axis=0, mode='reflect')
    g2 = gx ** 2 + gy ** 2
    if mode == 'energy':
        return float(g2.mean())
    if mode == 'ratio':
        return float(np.sqrt(g2.sum() / (np.sum(a ** 2) + eps)))
    return float(g2.mean() / (a.mean() ** 2 + eps))


if __name__ == "__main__":
    path = "F:/sar/doc/Manuscript/signal on fsar/measured/measure_compare_tif"
    scene = ["100_point", "130_grass", "100_weak", "70_car"]
    method = ["proposed", "unrecovered", "tv", "l1", "single"]

    
    data_csv = "F:/sar/doc/Manuscript/signal on fsar/measured/measure_compare/image_relative.csv"
    data_csv = pd.read_csv(data_csv, header=0)
    tag_list = data_csv["fscan_tag"].values
    part_list = data_csv["fscan_part"].values
    single_tag_list = data_csv["single_tag"].values
    single_part_list = data_csv["single_part"].values


    entropy_array = np.zeros((len(tag_list), len(method)))
    contrast_array = np.zeros((len(tag_list), len(method)))
    sharpness_array = np.zeros((len(tag_list), len(method)))

    for i in range(len(tag_list)):
        for m in method:
            if m == "single":
                image_path = f"{path}/par_focus_super_rect_{single_tag_list[i]}_{single_part_list[i]}_win_single.tif"
            else:
                image_path = f"{path}/par_focus_super_rect_{tag_list[i]}_{part_list[i]}_win_{m}.tif"
            print(f"Processing {image_path}...")
            entropy = compute_image_entropy(image_path)
            entropy_array[i, method.index(m)] = entropy
            contrast = cv_contrast(image_path)
            contrast_array[i, method.index(m)] = contrast
            sharpness = gradient_sharpness(image_path, mode='normalized', sigma=0.0)
            sharpness_array[i, method.index(m)] = sharpness

    pd.DataFrame(entropy_array, columns=method).to_csv(f"{path}/entropy.csv", index=False)
    pd.DataFrame(contrast_array, columns=method).to_csv(f"{path}/contrast.csv", index=False)
    pd.DataFrame(sharpness_array, columns=method).to_csv(f"{path}/sharpness.csv", index=False)

