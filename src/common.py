# -*- coding: utf-8 -*-
"""
common.py — 公共工具模块
视频读取 / 细胞分割 / 轮廓平滑 / 跳动周期检测 / 径向剖面
"""
import numpy as np
import cv2
from scipy import ndimage
from scipy.signal import savgol_filter, find_peaks


# ---------------------------------------------------------------- 视频读取
def load_video(path, max_frames=None):
    """读取视频,返回 (frames, fps)。frames 为灰度 uint8 数组 (T, H, W)。"""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"无法打开视频: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    return np.asarray(frames, dtype=np.uint8), float(fps)


# ---------------------------------------------------------------- 细胞分割
def segment_frame(frame, polarity="dark", min_area_frac=0.001, max_area_frac=0.5,
                  blur=7, morph_iter=3):
    """
    单帧分割: 中值滤波 -> Otsu 二值化 -> 形态学开闭 -> 取最大连通域(填洞)。
    polarity: "dark" = 细胞比背景暗(明场), "bright" = 细胞比背景亮(荧光/相差)。
    """
    img = cv2.medianBlur(frame, blur)
    _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV if polarity == "dark"
                          else cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel, iterations=morph_iter)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel, iterations=morph_iter)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    if n <= 1:
        return np.zeros_like(frame, dtype=bool)
    # 去掉背景(面积最大的可能是背景), 从剩余连通域中取最大
    areas = stats[1:, cv2.CC_STAT_AREA]
    if len(areas) == 0:
        return np.zeros_like(frame, dtype=bool)
    i = 1 + int(np.argmax(areas))
    h, w = frame.shape
    if not (min_area_frac * h * w <= areas[i - 1] <= max_area_frac * h * w):
        return np.zeros_like(frame, dtype=bool)
    mask = (labels == i)
    return ndimage.binary_fill_holes(mask)


def auto_polarity(frames, step=3):
    """
    自动选择分割极性: 分别以 dark / bright 分割, 计算面积信号的主频尖锐度,
    真实细胞搏动应产生强周期性面积信号, 取主频更尖锐者。
    返回 (polarity, masks, area_signal, fps_norm_score)。
    """
    best = None
    for pol in ("dark", "bright"):
        masks = []
        for t in range(0, len(frames), step):
            m = segment_frame(frames[t], polarity=pol)
            masks.append(m)
        masks = np.asarray(masks)
        areas = masks.sum(axis=(1, 2))
        # 面积信号有效性: 面积在帧面积的 0.1%~50% 之间且随时间有变化
        frac = areas / masks[0].size
        if frac.min() < 0.001 or frac.max() > 0.5 or frac.max() - frac.min() < 1e-4:
            continue
        score = _periodicity_score(areas)
        if best is None or score > best[0]:
            best = (score, pol, masks, areas)
    if best is None:
        raise RuntimeError("自动极性选择失败, 请检查视频内容")
    return best[1], best[2], best[3]


def _periodicity_score(sig):
    """面积信号周期性强度的度量: 去均值后 FFT 主峰相对能量。"""
    if len(sig) < 8:
        return 0.0
    x = np.asarray(sig, dtype=float)
    x = (x - x.mean()) / (x.std() + 1e-9)
    spec = np.abs(np.fft.rfft(x)) ** 2
    spec = spec[1:]  # 去直流
    if spec.size == 0:
        return 0.0
    return spec.max() / (spec.sum() + 1e-9)


# ---------------------------------------------------------------- 轮廓平滑
def extract_contour(mask):
    """返回 mask 的最长外轮廓 (N, 2) int 像素坐标。"""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    return max(cnts, key=cv2.contourArea).reshape(-1, 2)


def smooth_contour_arclen(cnt, n_points=256, window=15, poly=3):
    """
    弧长参数化轮廓平滑: 沿轮廓弧长等距重采样, 再对 x(s) / y(s) 分别做
    循环 Savitzky-Golay 平滑。

    为什么不用极坐标 r(θ)(即下面的 smooth_contour_polar): 实测本视频里的
    细胞簇相对质心**不是星形** —— 轮廓有深凹口, 从质心出发的射线会多次
    穿过边界, 每帧有 20~38 个角度箱存在多个半径值, 相邻角度半径最大跳变
    达 148 px(中位 1.77 px)。强行压成单值 r(θ) 会把凹口拉成弦, 实测:
      · 轮廓最远点只保留 76%(弧长参数化 98%)
      · 面积调制从 mask 基准 16.1% 掉到 11.5%
      · 面积比 0.993 ± 0.033(弧长 0.975 ± 0.003, 稳定得多)
    弧长参数化不做角度投影, 因此形状保真; 代价是点的角度次序各帧不同,
    所以时间维平滑不能直接作用在它上面(见 temporal_smooth_radial)。

    返回 (pts, center) — pts 为弧长等距采样点 (n_points, 2) float。
    """
    c = np.asarray(cnt, np.float64)
    # 闭合多边形累计弧长
    d = np.diff(np.vstack([c, c[:1]]), axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])
    if s[-1] <= 0:
        return c[:n_points].copy(), c.mean(axis=0)
    # 等弧长重采样
    su = np.linspace(0.0, s[-1], n_points + 1)[:-1]
    xs = np.interp(su, s, np.append(c[:, 0], c[0, 0]))
    ys = np.interp(su, s, np.append(c[:, 1], c[0, 1]))
    # 循环 S-G(首尾相接, 用首尾互补做 padding)
    if window and window >= 5:
        pad = window // 2
        xs = savgol_filter(np.concatenate([xs[-pad:], xs, xs[:pad]]),
                           window, poly)[pad:-pad]
        ys = savgol_filter(np.concatenate([ys[-pad:], ys, ys[:pad]]),
                           window, poly)[pad:-pad]
    pts = np.column_stack([xs, ys])
    return pts, pts.mean(axis=0)


def poly_to_radial(pts, center, n_theta=256, dense=4000, n_harm=10):
    """
    把弧长等距多边形转成单值径向剖面 r(θ)。

    关键细节: 多边形顶点数(n_theta)与角度箱数相同时, 每个角度箱平均只有
    1 个点, 直接取 max 得到的**不是**该角度上的最远点(会低估半径)。因此
    先把多边形沿弧长密采样到 dense 个点(默认 4000, 约为角度箱数的 16 倍),
    再按角箱取最远点。这一步做错会让面积调制虚高到 28%(正确值约 15%)。

    角向谐波截断(n_harm, 默认 10): 细胞簇相对质心**不是星形**(有深凹陷,
    射线多次穿边界), 按角箱取 max 会在凹陷处留下单个角箱的尖刺 —— 实测
    相邻角半径最大跳变达 160 px(r 本身 13–239 px), 渲染成三维网格后就是
    放射状棱线。保留前 n_harm 阶傅里叶分量可把该跳变压到 14 px, 而面积
    调制只从 15.22% 降到 13.97%(搏动信号几乎不损失)。n_harm=0 关闭截断。

    返回 (theta, r)。
    """
    c = np.asarray(pts, np.float64)
    d = np.diff(np.vstack([c, c[:1]]), axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])
    if s[-1] <= 0:
        raise ValueError("多边形弧长为 0")
    su = np.linspace(0.0, s[-1], dense + 1)[:-1]
    xs = np.interp(su, s, np.append(c[:, 0], c[0, 0]))
    ys = np.interp(su, s, np.append(c[:, 1], c[0, 1]))
    rel = np.column_stack([xs, ys]) - np.asarray(center, float)
    rho = np.hypot(rel[:, 0], rel[:, 1])
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    theta = np.linspace(-np.pi, np.pi, n_theta + 1)[:-1]
    bins = np.digitize(ang, theta - np.pi / n_theta) % n_theta
    r = np.full(n_theta, np.nan)
    for b in range(n_theta):
        sel = rho[bins == b]
        if sel.size:
            r[b] = sel.max()
    if np.isnan(r).any():                    # 空角箱用邻域线性插值填补
        idx = np.arange(n_theta)
        ok = ~np.isnan(r)
        if not ok.any():
            raise ValueError("所有角度箱为空")
        r = np.interp(idx, idx[ok], r[ok], period=n_theta)
    if n_harm and n_harm > 0:                # 角向谐波截断: 抑制凹陷处尖刺
        F = np.fft.rfft(r)
        F[int(n_harm) + 1:] = 0.0
        r = np.fft.irfft(F, n=n_theta)
    return theta, r


def temporal_smooth_radial(r, window=9, poly=3, med=5, time_harm=0):
    """
    在 r(θ) 空间做时间维平滑(角度保证帧间点对应关系)。

    为什么必须先在 r(θ) 空间再平滑: 弧长参数化的点次序各帧不同(凹口让
    点对应关系随帧漂移), 直接在弧长坐标上做时间平均会把不同部位混在一起,
    实测面积调制会从 15% 虚增到 28%。

    三步:
      1) 时间维中值滤波(med) — 剔除单帧分割突然吞并/断开一块叶瓣造成的尖峰
      2) 时间维循环 Savitzky-Golay(window/poly) — 平滑残余抖动, 保留搏动波形
      3) 时间维低阶傅里叶截断(time_harm>0) — 强制"一个周期内恰好一次收缩"

    实测(本视频 40 帧周期, 以 ROI 像素计数为真实收缩基准):
      仅 S-G w=9  : 面积调制 14.31%, 粗糙度 0.268, corr 0.75
      med5+S-G w9 : 面积调制 14.74%, 粗糙度 0.277, corr 0.80  ← 采用
      med5+S-G w21: 面积调制  9.25%, 粗糙度 0.190, corr 0.73(压平搏动)
      med5+S-G w31: 面积调制  4.86%, 粗糙度 0.144, corr 0.32(过度平滑)

    返回平滑后的 r, 形状同输入 (N, n_theta)。
    """
    r = np.asarray(r, float)
    N, M = r.shape

    if med and med >= 3:
        h = med // 2
        r_m = np.empty_like(r)
        for k in range(N):
            r_m[k] = np.median(r[[(k + d) % N for d in range(-h, h + 1)]], axis=0)
        r = r_m

    if window and window >= 5:
        pad = window // 2
        r_s = np.empty_like(r)
        for j in range(M):
            col = r[:, j]
            ext = np.concatenate([col[-pad:], col, col[:pad]])
            r_s[:, j] = savgol_filter(ext, window, poly)[pad:-pad]
        r = r_s

    if time_harm and time_harm > 0:
        F = np.fft.rfft(r, axis=0)
        F[time_harm + 1:] = 0.0
        r = np.fft.irfft(F, n=N, axis=0)

    return r


def smooth_contour_polar(cnt, n_points=256, window=31, poly=3, n_harm=10):
    """
    极坐标轮廓平滑: 轮廓相对质心表示为 r(θ), 先在角向做低阶傅里叶截断,
    再做循环 Savitzky-Golay 平滑。

    【注意】本函数假设轮廓相对质心是星形(单值 r(θ))。实测当前视频的细胞簇
    有深凹口, 不满足该假设(见 smooth_contour_arclen 的说明), 因此主流程已
    改用弧长参数化。本函数保留用于凸形轮廓或对比实验。

    为什么需要傅里叶截断: 逐帧分割的边界在角向是逐点抖动的(相邻 θ 采样
    间跳变可达 2 px, 与搏动形变同量级), 仅用 S-G 平滑无法压住这种高频
    角向噪声, 会在三维网格上形成放射状棱线。凸形轮廓的 r(θ) 能量集中在
    低阶谐波, 因此截断到 n_harm 阶既能去除抖动, 又不会损失真实形状。

    返回 (pts, center, r_s, theta)。
    """
    cnt = cnt.astype(np.float64)
    center = cnt.mean(axis=0)
    rel = cnt - center
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    r = np.hypot(rel[:, 0], rel[:, 1])
    order = np.argsort(ang)
    ang, r = ang[order], r[order]
    # 按角度线性插值到均匀网格
    theta = np.linspace(-np.pi, np.pi, n_points + 1)[:-1]
    r_u = np.interp(theta, ang, r, period=2 * np.pi)

    # --- 角向低阶傅里叶截断(保留直流 + 前 n_harm 阶)
    if n_harm and n_harm > 0:
        F = np.fft.rfft(r_u)
        F[n_harm + 1:] = 0.0
        r_u = np.fft.irfft(F, n=n_points)

    # --- 循环 S-G 平滑(去除残余的角向小尺度起伏)
    if window and window >= 5:
        pad = window // 2
        r_pad = np.concatenate([r_u[-pad:], r_u, r_u[:pad]])
        r_s = savgol_filter(r_pad, window, poly)[pad:-pad]
    else:
        r_s = r_u
    xs = center[0] + r_s * np.cos(theta)
    ys = center[1] + r_s * np.sin(theta)
    return np.column_stack([xs, ys]), center, r_s, theta


# ---------------------------------------------------------------- 周期检测
def detect_cycles(area_signal, fps, prom_frac=0.3, min_distance_frac=0.2):
    """
    面积-时间信号峰值检测, 返回 (peaks_idx, period, bpm)。
    peaks_idx: 采样帧号; period: 平均峰间隔(帧); bpm: 搏动频率。
    峰间最小距离由 FFT 主频自适应确定, 避免漏检快搏动。
    """
    from scipy.signal import medfilt
    a = np.asarray(area_signal, dtype=float)
    a = medfilt(a, 3)                       # 去除分割尖刺
    a = (a - a.mean()) / (a.std() + 1e-9)
    # FFT 主频 -> 期望峰间隔 -> 峰间最小距离
    spec = np.abs(np.fft.rfft(a - a.mean()))
    freqs = np.fft.rfftfreq(len(a), d=1.0 / fps)
    k = 1 + int(np.argmax(spec[1:])) if len(spec) > 1 else 0
    f_dom = freqs[k]
    est_gap = fps / max(f_dom, 1e-9)        # 期望峰间隔(帧)
    distance = max(2, int(0.6 * est_gap))
    peaks, _ = find_peaks(a, distance=distance,
                          prominence=max(0.1, a.std() * prom_frac))
    if len(peaks) < 2:
        raise RuntimeError(f"未能检出足够跳动周期 (仅 {len(peaks)} 个峰)")
    period = float(np.median(np.diff(peaks)))
    bpm = 60.0 * fps / period
    return peaks, period, bpm


def dominant_frequency(area_signal, fps):
    """FFT 主频 (Hz) 与对应 BPM。"""
    a = np.asarray(area_signal, dtype=float)
    a = a - a.mean()
    spec = np.abs(np.fft.rfft(a))
    freqs = np.fft.rfftfreq(len(a), d=1.0 / fps)
    k = 1 + int(np.argmax(spec[1:])) if len(spec) > 1 else 0
    return freqs[k], 60.0 * freqs[k]


# ---------------------------------------------------------------- 径向剖面
def radial_profile(mask, center, n_theta=256):
    """
    从质心出发的径向剖面 r(θ): 沿 θ 方向取 mask 前景最远像素距离。
    返回 (theta, r)。θ 为 n_theta 个均匀角度。
    """
    yy, xx = np.nonzero(mask)
    if yy.size == 0:
        raise ValueError("mask 为空")
    dx = xx - center[0]
    dy = yy - center[1]
    rho = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)
    theta = np.linspace(-np.pi, np.pi, n_theta + 1)[:-1]
    r = np.zeros(n_theta)
    # 每个角箱取最大半径(前景最远点)
    bins = np.digitize(ang, theta - np.pi / n_theta) % n_theta
    for b in range(n_theta):
        sel = rho[bins == b]
        r[b] = sel.max() if sel.size else 0.0
    # 平滑异常(孔洞造成的零值用邻域中值填补)
    zero = r <= 0
    if zero.any():
        med = np.median(r[~zero])
        r[zero] = med
    return theta, r


def mask_from_radial(mask_shape, center, theta, r, n_r=24):
    """
    由径向剖面生成极坐标采样点:
    返回 (X, Y, U): X/Y 为 (n_theta, n_r) 坐标, U=ρ/r(θ)∈[0,1] 归一化半径。
    """
    n_theta = len(theta)
    rr = np.linspace(0.0, 1.0, n_r)
    R = r[:, None] * rr[None, :]          # (n_theta, n_r)
    X = center[0] + R * np.cos(theta)[:, None]
    Y = center[1] + R * np.sin(theta)[:, None]
    return X, Y, np.broadcast_to(rr[None, :], (n_theta, n_r))
