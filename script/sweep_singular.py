
import numpy as np
import cupy as cp
import scipy.io as sio
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from spectrum_recovery import build_annihilating_filter, antenna_pattern_pr
import tqdm
import pandas as pd

c0 = 3e8

# ==============================================================
# 0. 参数（与原脚本一致）
# ==============================================================
beta     = cp.deg2rad(45)
phi      = beta + cp.deg2rad(14.3)
H_plat   = 3e3
theta_c  = cp.deg2rad(0)

B   = 2e9
Fs  = 2.5e9
Tp  = 10e-7
Kr  = B/Tp
f0  = 35e9
Nr0 = 1000                     # 与原脚本一致：最多用前 2000 个采样
df0 = Fs/Nr0
freq0 = f0 + (cp.arange(Nr0) - Nr0//2)*df0

UPRATE = 100

# ---- 统计 / 出图设置 ----
MATCH          = 'ratio'
REFINE         = True
N_REAL_MAX     = 1000          # None = 用 data 里全部行；整数 = 只用前 N_REAL_MAX 行（调试用）
ERR_MODE       = 'band'        # 'band' : 均值±误差 阴影带 ; 'bar' : 误差棒
ERR_SCALE      = 'sem'         # 'sem' = std/sqrt(N有效) ; 'std' = 1σ
ERR_EVERY      = 25            # ERR_MODE='bar' 时的抽样间隔（点数太多否则看不清）
ERR_ALPHA      = 0.22
BW_UNIT        = None          # None -> 自动取 df
DO_CHECK_PRINT = True          # 是否打印 r_ant / 窗参数 / 校验

# ==============================================================
# 1. 数据：一次读入全部样本
# ==============================================================

data_csv = "F:/sar/doc/Manuscript/signal on fsar/measured/measure_compare/image_relative.csv"
data_csv = pd.read_csv(data_csv, header=0)

tag_list = data_csv["single_tag"].values
part_list = data_csv["single_part"].values
x_pos_list = data_csv["single_x"].values
y_pos_list = data_csv["single_y"].values

raw = []
for tag, part, x_pos, y_pos in zip(tag_list, part_list, x_pos_list, y_pos_list):
    path = f"F:/sar/fig/single_focus/example_19_part{tag}_focus_all_{part}.mat"
    data = sio.loadmat(path)['focus_all']
    raw.append(data)

raw = np.concatenate(raw, axis=0)
print("focus_all shape =", raw.shape)

n_real = raw.shape[0] if N_REAL_MAX is None else int(min(N_REAL_MAX, raw.shape[0]))

Nr = int(min(Nr0, raw.shape[1]))
Tr = Nr/Fs
df = Fs/Nr
freq = f0 + (cp.arange(Nr) - Nr//2)*df
if BW_UNIT is None:
    BW_UNIT = df

# 每一行做一次快时间 FFT（与原来的 fftshift(fft(fftshift(data))) 完全等价），
# 然后取前 Nr 个频点

y_pos = np.random.uniform(0, raw.shape[0], size=n_real).astype(np.int32)
x_start = np.random.uniform(0, raw.shape[1]-Nr, size=n_real).astype(np.int32)
raw = cp.array([raw[y, x:x+Nr] for y, x in zip(y_pos, x_start)])  #
X_all = cp.fft.fftshift(
            cp.fft.fft(cp.fft.fftshift(raw, axes=1), axis=1),
            axes=1)                               
print(f"使用 {n_real} 个实现, 每行 {Nr} 个频点")

N_up    = Nr*UPRATE
freq_up = f0 + (cp.arange(N_up) - N_up//2)*df/UPRATE             
DT_UP   = 1.0/(UPRATE*Fs)

# ==============================================================
# 2. 分辨率度量 / 窗参数反解（只与 N_ele 有关，与实现无关）
# ==============================================================
try:
    from cupyx.scipy.special import i0 as _i0
except Exception:
    def _i0(x):
        return cp.asarray(np.i0(cp.asnumpy(x)))

def rect_spec(f, fc, Bw):
    return (cp.abs(f - fc) <= Bw/2).astype(cp.float64)

def gauss_spec(f, fc, sigma_f):
    return cp.exp(-0.5*((f - fc)/sigma_f)**2)

def kaiser_spec(f, fc, beta_k, half_bw):
    u = (f - fc)/half_bw
    m = cp.abs(u) <= 1.0
    w = cp.zeros(f.shape, dtype=cp.float64)
    if int(m.sum()) > 0:
        w[m] = _i0(beta_k*cp.sqrt(cp.clip(1.0 - u[m]**2, 0.0, 1.0)))/_i0(beta_k)
    return w

def spec2ir(spec):
    return cp.abs(cp.fft.ifftshift(cp.fft.ifft(cp.fft.ifftshift(spec))))

def n3db(spec):
    """|IFFT| 主峰 -3dB 宽度（采样点数），只数主峰所在的一段"""
    a = spec2ir(spec); a = a/cp.max(a)
    idx = int(cp.argmax(a))
    m   = cp.asnumpy(a > 1.0/np.sqrt(2.0))
    lo = hi = idx
    while lo > 0        and m[lo-1]: lo -= 1
    while hi < m.size-1 and m[hi+1]: hi += 1
    return float(hi - lo + 1)

def bw3db_shape(spec, df_grid):
    s = cp.asarray(spec); s = s/cp.max(s)
    idx = int(cp.argmax(s))
    m   = cp.asnumpy(s >= 1.0/np.sqrt(2.0))
    lo = hi = idx
    while lo > 0        and m[lo-1]: lo -= 1
    while hi < m.size-1 and m[hi+1]: hi += 1
    return float(hi - lo + 1)*df_grid

def _bisect(fun, target, lo, hi, increasing=True, n=24):
    for _ in range(n):
        mid = 0.5*(lo + hi)
        if (fun(mid) < target) == increasing:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)

def design_windows(r_ant, Bw, n_ref):
    """给定分辨率退化比 r_ant，反解 (sigma_f, beta_k) —— 现在仅用于打印校验"""
    if MATCH == 'ratio':
        s0 = 0.299*B/r_ant
        if REFINE:
            fun = lambda s: n3db(gauss_spec(freq_up, f0, s))/n_ref
            sigma_f = _bisect(fun, r_ant, 0.35*s0, 3.0*s0, increasing=False)
        else:
            sigma_f = s0
    else:
        sigma_f = Bw/(2*np.sqrt(np.log(2)))

    if MATCH == 'ratio':
        b0  = 2.8*r_ant**2
        fun = lambda b: n3db(kaiser_spec(freq_up, f0, b, B/2))/n_ref
        beta_k = _bisect(fun, r_ant, 0.0, max(20.0, 8*b0), increasing=True, n=30) \
                 if REFINE else b0
    else:
        b0  = (0.833*B/Bw)**2
        fun = lambda b: bw3db_shape(kaiser_spec(freq_up, f0, b, B/2), df)
        beta_k = _bisect(fun, Bw, 0.0, max(20.0, 8*b0), increasing=False, n=30) \
                 if REFINE else b0
    return sigma_f, beta_k

def make_win(kind, f, Bw, sigma_f, beta_k, P2_c):
    if kind == 'rect':    return rect_spec(f, f0, Bw)
    if kind == 'gauss':   return gauss_spec(f, f0, sigma_f)
    if kind == 'kaiser':  return kaiser_spec(f, f0, beta_k, B/2)
    if kind == 'antenna': return P2_c
    raise ValueError(kind)

def bw3db_shape(spec, df_grid):
    s = cp.asarray(spec); s = s/cp.max(s)
    idx = int(cp.argmax(s))
    m   = cp.asnumpy(s >= 1.0/np.sqrt(2.0))
    lo = hi = idx
    while lo > 0       and m[lo-1]: lo -= 1
    while hi < m.size-1 and m[hi+1]: hi += 1
    return float(hi - lo + 1)*df_grid

def sv_tail(y):
    """奇异值累积曲线：sum(S) - cumsum(S)，S 为线性功率"""
    _, S = build_annihilating_filter(y, Nr//2, 0)
    S = 10**(S/10)
    return cp.sum(S) - cp.cumsum(S)

# ==============================================================
# 3. 预计算每个 N_ele 的天线窗（与实现无关，只算一次）
# ==============================================================
max_ele, step, start = 49, 12, 12
N_ele_list = list(range(start, max_ele, step))

_LS = ['-', '--', '-.', ':', (0, (5, 1, 1, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1, 1, 1))]
_CL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
STYLE = {n: dict(color=_CL[j], ls=_LS[j % len(_LS)], lw=1.5)
         for j, n in enumerate(N_ele_list)}

n_ref = n3db(rect_spec(freq_up, f0, B))       # 与 N_ele、实现都无关，只算一次

WINS  = {}                                    # N_ele -> 粗网格窗（天线方向图）
RATIO = {}                                    # N_ele -> B_t/B_w（图例用）

for N_ele in N_ele_list:
    a        = 0.004871409163516
    lambda_  = c0/f0
    lambda_g = lambda_/np.sqrt(1 - (lambda_/(2*a))**2)
    d        = lambda_g/2 + (2/3.717054305989132)*lambda_g

    # 高分辨网格：只用来量分辨率
    P2_up = cp.abs(antenna_pattern_pr(freq_up, phi-beta, a, d, N_ele))**2
    P2_up = P2_up*(cp.abs(freq_up - f0) < B/2)
    P2_up = P2_up/cp.max(P2_up)

    Bw = bw3db_shape(P2_up, df/UPRATE)                 # 天线方向图的 3dB 带宽
    r_ant = B/Bw
    RATIO[N_ele] = r_ant
    # 粗网格：真正用来加窗
    P2_c = cp.abs(antenna_pattern_pr(freq, phi-beta, a, d, N_ele))**2
    P2_c = P2_c*(cp.abs(freq - f0) < B/2)
    P2_c = P2_c/cp.max(P2_c)
    WINS[N_ele] = P2_c

    if DO_CHECK_PRINT:
        sigma_f, beta_k = design_windows(r_ant, Bw, n_ref)
        chk = {k: n3db(make_win(k, freq_up, Bw, sigma_f, beta_k, P2_up))/n_ref
               for k in ('rect', 'gauss', 'kaiser')}
        print(f"[N={N_ele}] r_ant={r_ant:.3f}  Bw={Bw/1e6:.0f}MHz  "
              f"sigma_f={sigma_f/1e6:.1f}MHz  beta={beta_k:.3f}  "
              f"check: " + "  ".join(f"{k}={v:.3f}" for k, v in chk.items()))

# ==============================================================
# 4. 遍历所有实现，累计 ratio 曲线
# ==============================================================
curves = {n: [] for n in N_ele_list}          # N_ele -> [n_real, L]

for i in tqdm.tqdm(range(n_real)):
    x_true = X_all[i]
    S_xt   = sv_tail(x_true)
    den    = cp.where(S_xt > 0, S_xt, cp.nan)          # 尾部最后一点 S_xt=0 -> NaN，统计时自动忽略
    for N_ele in N_ele_list:
        curves[N_ele].append(cp.asnumpy(sv_tail(x_true*WINS[N_ele])/den))

# 堆叠 + 统计
STACK = {}
MEAN, ERR = {}, {}
for N_ele in N_ele_list:
    A = np.vstack(curves[N_ele])                        # (n_real, L)
    STACK[N_ele] = A
    MEAN[N_ele]  = np.nanmean(A, axis=0)
    n_valid      = np.sum(np.isfinite(A), axis=0)
    if ERR_SCALE == 'std':
        MEAN_ERR = np.nanstd(A, axis=0, ddof=1)
    else:                                               # SEM
        MEAN_ERR = np.nanstd(A, axis=0, ddof=1)/np.sqrt(np.maximum(n_valid, 1))
    ERR[N_ele] = MEAN_ERR

L   = MEAN[N_ele_list[0]].shape[0]
IDX = np.arange(L)

# ==============================================================
# 5. 出图：均值 ± 误差（只画天线方向图）
# ==============================================================
fig = plt.figure(figsize=(8, 4))
ax  = fig.gca()
ax.tick_params(axis='both', which='major', labelsize=12, direction='in', length=6, width=1)
ax.tick_params(axis='both', which='minor', labelsize=12, direction='in', length=3, width=1)
ax.minorticks_on()

handles = []
for N_ele in N_ele_list:
    st = STYLE[N_ele]
    m, e = MEAN[N_ele], ERR[N_ele]

    if ERR_MODE == 'band':
        ax.fill_between(IDX, m-e, m+e, color=st['color'], alpha=ERR_ALPHA,
                        lw=0, zorder=1)

    ax.plot(IDX, m, color=st['color'], ls=st['ls'], lw=st['lw'], zorder=3)

    if ERR_MODE == 'bar':
        ax.errorbar(IDX[::ERR_EVERY], m[::ERR_EVERY], yerr=e[::ERR_EVERY],
                    fmt='none', ecolor=st['color'], elinewidth=0.8,
                    capsize=0, alpha=0.9, zorder=2)

    handles.append(Line2D([], [], color=st['color'], ls=st['ls'], lw=st['lw'],
                          label=rf"Y, $B_t/B_w = {RATIO[N_ele]:.1f}$"))

# X 参考：sv_tail(x)/sv_tail(x) ≡ 1
ax.axhline(1.0, color='black', lw=1.5, zorder=5)
handles.append(Line2D([], [], color='black', lw=1.5, label=r"X"))
handles.append(Line2D([], [], color='0.6', lw=6, alpha=ERR_ALPHA,
                      label=('mean ± SEM' if ERR_SCALE == 'sem' else 'mean ± std')
                            + f"  ({n_real} realisations)"))

ax.set_xlabel('Singular value index')
ax.set_ylabel(r'Ratio magnitude ')
ax.grid(alpha=0.3)
# ax.set_ylim(bottom=0.0)          # 需要固定纵轴范围时打开
ax.legend(handles=handles, loc="best", fontsize=10)

out = "../fig/spectrum_recovery/singular_values_mean_antenna.pdf"
fig.savefig(out, dpi=300, bbox_inches='tight')
print("saved:", out)
# plt.show()