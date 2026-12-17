# -*- coding: utf-8 -*-
import numpy as np
import cupy as cp
import matplotlib.pyplot as plt
import scipy.io as sio
from matplotlib.lines import Line2D
from spectrum_recovery import build_annihilating_filter, antenna_pattern_pr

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

SIM = False
TEST_SIZE = 1
# # ==============================================================
# # 1. 数据
# # ==============================================================
data_path = "F:\\sar\\fig\\afscan\\focus_all_100_single.mat"
data   = cp.array(sio.loadmat(data_path)["focus_all"])
data   = cp.fft.fftshift(cp.fft.fft(cp.fft.fftshift(data, axes=1), axis=1), axes=1)
x_true = data[data.shape[0]//2, :]

if SIM:
    n_pts =  50

    # amp_pts[cp.abs(tau_pts) < Tp/2] = 0
    sample_size = 3000
    freq_sample = f0 + (cp.arange(sample_size) - sample_size//2)*(Fs/sample_size)
    freq_sample = cp.tile(freq_sample[None, :], (TEST_SIZE, 1))
    x_sparse = cp.zeros(sample_size, dtype=complex)
    W = cp.abs(freq_sample - f0) < Fs/2



    match_chirp = True
    tau = cp.arange(-sample_size/2, sample_size/2)*1/Fs  # time axis [s]
    raw = cp.zeros((TEST_SIZE, sample_size), dtype=complex)
    # tau_pts = cp.random.normal(-sample_size/Fs/2, sample_size/Fs/2, (TEST_SIZE, n_pts))
    tau_pts = cp.linspace(-sample_size/Fs/3, sample_size/Fs/3, n_pts)
    tau_pts = cp.tile(tau_pts[None, :], (TEST_SIZE, 1))
    # amp_pts = cp.random.normal(10, 10, (TEST_SIZE, n_pts))
    # amp_pts = 10**(amp_pts/20)
    amp_pts = cp.ones((TEST_SIZE, n_pts))
    for k in (range(n_pts)):
        raw += amp_pts[:, k][:, None] * cp.exp(-1j * 2 * cp.pi * freq_sample * tau_pts[:, k][:, None])*W

    x_true = raw[0, :]

Nr = x_true.shape[0]
df = Fs/Nr
freq = f0 + (cp.arange(Nr) - Nr//2)*df

Nr = x_true.shape[0]
Tr   = Nr/Fs
df   = Fs/Nr
freq = f0 + (cp.arange(Nr) - Nr//2)*df

UPRATE  = 100
N_up    = Nr*UPRATE
freq_up = f0 + (cp.arange(N_up) - N_up//2)*df/UPRATE      # 间距仍为 df
DT_UP   = 1.0/(UPRATE*Fs)

# ---- 出图设置 ----
WINDOWS      = ('rect', 'antenna')  # 每种窗一张图；需要的话加上 'antenna'
MATCH        = 'ratio'   # 'ratio': 与天线方向图相同 B_t/B_w ; 'Bw': 相同 3dB 带宽
REFINE       = True      # 二分法数值修正窗参数
PLOT_ANT_REF = False     # True: 每张图上浅浅地叠加天线方向图作参考
BW_UNIT      = df        # 若要与旧图完全一致(疑似 bug)，改为 Fs/N_up



# ==============================================================
# 2. 窗函数 / 分辨率度量 / 参数反解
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
    while lo > 0       and m[lo-1]: lo -= 1
    while hi < m.size-1 and m[hi+1]: hi += 1
    return float(hi - lo + 1)

def bw3db_shape(spec, df_grid):
    s = cp.asarray(spec); s = s/cp.max(s)
    idx = int(cp.argmax(s))
    m   = cp.asnumpy(s >= 1.0/np.sqrt(2.0))
    lo = hi = idx
    while lo > 0       and m[lo-1]: lo -= 1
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
    """给定分辨率退化比 r_ant，反解 (sigma_f, beta_k)"""
    # ---------- 高斯：sigma_f = 0.299*B/r ----------
    if MATCH == 'ratio':
        s0 = 0.299*B/r_ant
        if REFINE:
            fun = lambda s: n3db(gauss_spec(freq_up, f0, s))/n_ref
            sigma_f = _bisect(fun, r_ant, 0.35*s0, 3.0*s0, increasing=False)
        else:
            sigma_f = s0
    else:
        sigma_f = Bw/(2*np.sqrt(np.log(2)))           # 与天线相同的 3dB 带宽

    # ---------- Kaiser：beta ≈ 2.8 r^2 作初值 ----------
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

def sv_tail(y):
    """与原脚本一致的奇异值累积曲线"""
    _, S = build_annihilating_filter(y, Nr//2, 0)
    # S = 10**(S/20)
    # return cp.asnumpy(cp.sum(S) - cp.cumsum(S))
    return S.get()

# ==============================================================
# 3. 每种窗一张图（线型/颜色与 N_ele 一一绑定，跨图完全一致）
# ==============================================================
WNAME = {'rect'   : r'Rectangular window ($B_w$)',
         'antenna': r'Antenna pattern $|P|^2$'}

def new_ax(title):
    fig = plt.figure(figsize=(8, 4))
    ax  = fig.gca()
    ax.tick_params(axis='both', which='major', labelsize=12, direction='in', length=6, width=1)
    ax.tick_params(axis='both', which='minor', labelsize=12, direction='in', length=3, width=1)
    ax.minorticks_on()
    # ax.set_title(title, fontsize=13)
    return fig, ax

figs = {k: new_ax(WNAME[k]) for k in WINDOWS}

max_ele, step, start = 49, 12, 12
N_ele_list = list(range(start, max_ele, step))

# ---- 关键：N_ele -> (color, ls, lw) 的唯一映射表，所有图共用 ----
_LS = ['-', '--', '-.', ':', (0, (5, 1, 1, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1, 1, 1))]
# _CL = plt.cm.jet(np.linspace(0.9, 0.1, len(N_ele_list)))

_CL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
STYLE = {n: dict(color=_CL[j], ls=_LS[j % len(_LS)], lw=1.5)
         for j, n in enumerate(N_ele_list)}

n_ref = n3db(rect_spec(freq_up, f0, B))    # 与 N_ele 无关，只算一次
S_xt  = sv_tail(x_true)                    # 未加窗的 X
RATIO = {}                                 # 记录每个 N_ele 的 B_t/B_w，供图例使用

for i_ele, N_ele in enumerate(N_ele_list):
    st = STYLE[N_ele]                      # <<< 线型/颜色只从这里取

    # ---------------- 天线方向图 ----------------
    a        = 0.004871409163516
    lambda_  = c0/f0
    lambda_g = lambda_/np.sqrt(1 - (lambda_/(2*a))**2)
    d        = lambda_g/2 + (2/3.717054305989132)*lambda_g

    P2_up = cp.abs(antenna_pattern_pr(freq_up, phi-beta, a, d, N_ele))**2
    P2_up = cp.abs(P2_up)*(cp.abs(freq_up - f0) < Fs/2)
    P2_up = P2_up/cp.max(P2_up)

    Bw = bw3db_shape(P2_up, df/UPRATE)                 # 天线方向图的 3dB 带宽
    r_ant = B/Bw
  
    RATIO[N_ele] = r_ant
    print(f"[N={N_ele}] r_ant={r_ant:.3f}  Bw={Bw/1e6:.1f}MHz  B/Bw={B/Bw:.3f}")

    # # ---------------- 反解窗参数 ----------------
    # sigma_f, beta_k = design_windows(r_ant, Bw, n_ref)

    # # ---------------- 校验 ----------------
    # chk = {k: n3db(make_win(k, freq_up, Bw, sigma_f, beta_k, P2_up))/n_ref
    #        for k in ('rect', 'gauss', 'kaiser')}
    # print(f"[N={N_ele}] r_ant={r_ant:.3f}  "
    #       f"sigma_f={sigma_f/1e6:.1f}MHz  beta={beta_k:.3f}  "
    #       f"check: " + "  ".join(f"{k}={v:.3f}" for k, v in chk.items()))

    # ---------------- 粗网格窗 + 画到各自的图 ----------------
    P2_c = cp.abs(antenna_pattern_pr(freq, phi-beta, a, d, N_ele))**2
    # P2_c = P2_c*(cp.abs(freq - f0) < B/2)
    P2_c = P2_c/cp.max(P2_c)

    for kind in WINDOWS:
        win = make_win(kind, freq, Bw, 0, 0, P2_c)
        s = sv_tail(x_true*win)
        # x = np.arange(len(s))
        # a,b = np.polyfit(x[:int(np.floor(n_pts*r_ant/2))], s[:int(np.floor(n_pts*r_ant/2))], 1)
        # linear_fit = a*x + b
        # linear_fit[linear_fit < 0] = 0
        # figs[kind][1].plot(linear_fit,
        #             color=st['color'], ls=st['ls'], lw=st['lw'],
        #             label=f"Y, $B_t/B_w = {r_ant:.2f}$", alpha=0.5, zorder=0)
        figs[kind][1].plot(s,
                           color=st['color'], ls=st['ls'], lw=st['lw'],
                           label=f"Y, $B_t/B_w = {r_ant:.2f}$")

        

    if PLOT_ANT_REF:                          # 浅灰参考线，不参与图例、不影响主曲线颜色
        for kind in WINDOWS:
            figs[kind][1].plot(sv_tail(x_true*P2_c), color='0.75',
                               lw=0.8, ls='-', zorder=0)

# ==============================================================
# 4. 收尾：用同一套 handles 重建图例 —— 三张图的图例完全相同
# ==============================================================
handles = [Line2D([], [], color=STYLE[n]['color'], ls=STYLE[n]['ls'],
                  lw=STYLE[n]['lw'], label=f"Y, $N = {RATIO[n]:.1f}$")
           for n in N_ele_list]
handles.append(Line2D([], [], color='black', lw=2, label=r"X"))

for kind, (fig, ax) in figs.items():
    ax.plot(S_xt, color='black', linewidth=2, zorder=5, label=r"X")  
    ax.legend(handles=handles, loc="best", fontsize=10)
    ax.set_xlabel('Singular value index')
    ax.set_ylabel('Magnitude')
    ax.grid(alpha=0.3)
    ax.set_ylim(bottom=-50, top=0)
    # ax.axhline(y=-13, color='0.5', ls='--', lw=1, zorder=0)
    out = f"../fig/spectrum_recovery/singular_values_{kind}.pdf"
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    print("saved:", out)

_, S = build_annihilating_filter(x_true, Nr//2, 0)
ax.plot(S.get(), color='black', linewidth=2, zorder=5)      # X 不写 label，图例用 handles
ax.legend(handles=handles, loc="best", fontsize=10)
ax.set_xlabel('Singular value index')
ax.set_ylabel('Magnitude')
ax.grid(alpha=0.3)
ax.set_ylim(bottom=-50, top=0)
out = f"../fig/spectrum_recovery/singular_values.pdf"
fig.savefig(out, dpi=300)
print("saved:", out)