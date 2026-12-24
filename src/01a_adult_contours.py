# -*- coding: utf-8 -*-
"""
01a_adult_contours.py — 成年心肌细胞: 分割 + 主轴投影 + 相位折叠

与 iPSC 细胞簇那条管线(iPSC 用 01_extract_contours.py)的根本区别:

  细胞簇是**近圆形**的铺展片, 用极坐标 r(θ) 描述最自然。
  成年心肌细胞是**长杆状**(实测长/宽 2.6–4.3), 极坐标 r(θ) 在长轴两端
  半径极大、短轴方向极小, 网格会严重不均匀, 而且长轴轻微转动就会让整个
  r(θ) 剖面错位。

  所以这里改在**主轴坐标系**里描述: 每帧用主成分分析定长轴方向, 把所有
  前景像素投影到 (s, t) —— s 是沿长轴的归一化位置 ∈[0,1], t 是垂直长轴的
  偏移。对每个 s 箱分别取 t 的正负两侧极值, 得到**半宽剖面 w(s)**。

  这样做的两个好处:
    1. 帧间天然对齐 —— s 是归一化的, 不依赖角度次序, 不需要循环对齐;
    2. 形态变化被拆成两个可解释的量 —— L(t) 沿长轴伸缩、w(s) 的横向铺展。

关于收缩波形: 成年心肌细胞的单次收缩是一个**快速瞬变**(实测缩短持续
约 100–150 ms), 舒张期长达 800–900 ms。所以相位折叠后**不能**像 iPSC 那样
做 4 阶傅里叶截断 —— 那会把尖峰抹成一个正弦, 缩短幅度从 11% 掉到 5%。
这里保留折叠后的原始中位波形, 只沿相位做 5 点二阶 S-G 平滑。

流程(单趟流式):
  逐帧分割(滞后双阈值) -> 主轴 -> 投影得 w(s)/L/W/角度 -> 同时算帧差运动信号
  -> 运动峰检测定周期 -> 相位折叠 w(s) 与 L -> 收缩指标

输出 (output/adult/):
  contours_{tag}.npz   逐帧 w(s)/L/W/角度/质心/裁切标记 + 运动信号
  folded_{tag}.npz     相位折叠后的 w(s) 与 L(跨周期中位)
  overlay_{tag}.png    分割与主轴叠加图(舒张相/收缩相)
  fold_{tag}.png       折叠波形 + 逐周期叠加
  info_{tag}.json      周期、频率、缩短分数等元信息
"""
import argparse
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal as sg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import adult as AD

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

VIDEOS = {
    "CTR":  ("ADULT-CM_CTR_ISO_VERA/ADULT-CM_CTR.avi",  "未处理对照"),
    "ISO":  ("ADULT-CM_CTR_ISO_VERA/ADULT-CM_ISO.avi",  "异丙肾上腺素"),
    "VERA": ("ADULT-CM_CTR_ISO_VERA/ADULT-CM_VERA.avi", "维拉帕米"),
}


# ----------------------------------------------------------------------------
# 半宽剖面
# ----------------------------------------------------------------------------
def width_profile(mask, center, major, minor, n_s=64):
    """
    把前景像素投影到主轴坐标系, 按 s 箱分别取 t 的正负两侧极值。

    s = ((p−c)·major)/L + 0.5  ∈ [0,1]
    t = (p−c)·minor            (有符号)

    为什么分上下两侧而不是取 |t| 的最大值: CTR 组的细胞纵向超出画幅, 底边
    被裁掉一截(掩膜在整条长轴范围内都贴到 y=199)。若把两侧合并成一个 |t|
    极值, 被裁的一侧会系统性压低半宽; 分开算才能认出"这一侧到头了", 再用
    另一侧镜像补回来。

    返回 dict: w_up / w_lo 两侧半宽, clip_up / clip_lo 该 s 箱是否触到画幅,
    cnt 该箱像素数。
    """
    yy, xx = np.nonzero(mask)
    if yy.size < 50:
        z = np.zeros(n_s)
        return dict(w_up=z, w_lo=z.copy(), clip_up=np.zeros(n_s, bool),
                    clip_lo=np.zeros(n_s, bool), cnt=np.zeros(n_s, int))
    q = np.column_stack([xx - center[0], yy - center[1]]).astype(np.float64)
    # s 用全投影跨度归一化(与 principal_axes 的 L 一致)
    proj = q @ major
    lo_p, hi_p = proj.min(), proj.max()
    span = max(hi_p - lo_p, 1e-6)
    s = (proj - lo_p) / span
    t = q @ minor
    bins = np.clip((s * n_s).astype(int), 0, n_s - 1)
    cnt = np.bincount(bins, minlength=n_s)

    t_hi = np.full(n_s, -np.inf)      # t 正侧最大值
    t_lo = np.full(n_s, -np.inf)      # t 负侧最大值(取负)
    np.maximum.at(t_hi, bins, t)
    np.maximum.at(t_lo, bins, -t)
    w_lo = np.where(np.isfinite(t_hi), t_hi, 0.0)
    w_up = np.where(np.isfinite(t_lo), t_lo, 0.0)

    h, w_img = mask.shape
    border = (yy <= 0) | (yy >= h - 1) | (xx <= 0) | (xx >= w_img - 1)
    clip_up = np.zeros(n_s, bool)
    clip_lo = np.zeros(n_s, bool)
    if border.any():
        bt, bb = t[border], bins[border]
        neg = bt < 0
        clip_up[np.unique(bb[neg])] = True
        clip_lo[np.unique(bb[~neg])] = True
    return dict(w_up=w_up, w_lo=w_lo, clip_up=clip_up, clip_lo=clip_lo, cnt=cnt)


def fill_clipped(w_up, w_lo, clip_up, clip_lo):
    """单侧被裁时用另一侧镜像补; 返回 (合并半宽, 两侧都裁的站位)。"""
    up, lo = w_up.copy(), w_lo.copy()
    only_up = clip_up & ~clip_lo
    only_lo = clip_lo & ~clip_up
    lo[only_up] = up[only_up]
    up[only_lo] = lo[only_lo]
    both = clip_up & clip_lo
    return 0.5 * (up + lo), both


def smooth_width(w_all, win=9, poly=3):
    """
    沿 s 方向平滑每一帧的半宽剖面(时间维留给相位折叠做)。

    分割边界在沿长轴方向有 1–2 px 锯齿, 直接投影会在 w(s) 上留下阶梯,
    三维化后变成纵向棱线。时间维噪声由跨周期相位折叠(每相位箱几十帧取
    中位)处理, 比逐帧 S-G 更彻底。
    """
    out = np.empty_like(w_all)
    M = w_all.shape[1]
    if win and win >= 5 and M > win:
        pad = win // 2
        for k in range(w_all.shape[0]):
            row = w_all[k]
            ext = np.concatenate([row[:pad][::-1], row, row[-pad:][::-1]])
            out[k] = sg.savgol_filter(ext, win, poly)[pad:pad + M]
    else:
        out[:] = w_all
    return np.maximum(out, 0.0)


def smooth_phase(y, win=5, poly=2):
    """沿相位轴做**循环** S-G 平滑: 相位是环, 首尾必须连续。"""
    pad = win // 2
    ext = np.concatenate([y[-pad:], y, y[:pad]])
    return sg.savgol_filter(ext, win, poly)[pad:pad + len(y)]


# ----------------------------------------------------------------------------
# 周期检测
# ----------------------------------------------------------------------------
def detrend_slow(y, period_frames, cutoff=0.45):
    """
    去掉慢于 cutoff 的基线漂移, 保留搏动。

    为什么必须去: 拍摄期间细胞在视野里会缓慢平移(实测 VERA 质心 cx 在 60 s
    内从 291 漂到 331, cy 从 111 到 94), 长轴基线随之漂了 65 px —— 而它的
    收缩幅度只有 15 px。不去的直接后果是相位折叠时各周期的基线各不相同,
    折叠波形被撑成台阶, 缩短分数被高估或低估。

    做法: 减去大窗口中值(kernel = 3 个周期), 再加回全序列中位数, 保持绝对
    尺度不变。窗口取 3 个周期而不是 1 个, 是因为 1 个周期内细胞有一半时间
    处于收缩态, 窗口内中值会被收缩本身拉低。
    """
    y = np.asarray(y, float)
    k = int(max(5, round(3 * period_frames)) | 1)
    if k >= len(y):
        k = int(len(y) // 2) | 1
    if k < 5:
        return y.copy()
    base = sg.medfilt(y, k)
    return y - base + np.median(y)


def detrend_slow_2d(w_all, period_frames):
    """对半宽剖面逐站位去慢漂移。"""
    out = np.empty_like(w_all)
    for k in range(w_all.shape[1]):
        out[:, k] = detrend_slow(w_all[:, k], period_frames)
    return out


def detect_period(motion, fps, lo_hz=0.3, hi_hz=6.0):
    """
    用帧差运动信号定周期。三重交叉验证: 自相关 / PSD / 峰间隔。

    为什么用运动信号而不是面积: 面积信号受分割边界抖动污染, 而帧差信号里
    每次收缩的起始与结束各是一个干净的尖峰。
    """
    y = sg.detrend(np.asarray(motion, float))
    y = y - y.mean()
    n = len(y)

    ac = sg.correlate(y, y, mode="full")[n - 1:]
    ac = ac / (ac[0] + 1e-15)
    lag_lo, lag_hi = max(2, int(fps / hi_hz)), min(int(fps / lo_hz), n - 2)
    seg = ac[lag_lo:lag_hi]
    # 规则: 在相关系数足够高的峰里取**最小** lag, 而不是取最高峰。
    #
    # 为什么不能取最高峰: 自相关在整数倍周期处同样很高, 甚至略高(实测 ISO
    # 在 lag 193 处 r=0.938, 在 2×193=387 处 r=0.950 —— 倍周期因为每拍之间
    # 的小变化被平均掉反而更稳)。取最高峰会选到倍周期, 频率直接砍半:
    # ISO 报成 31.0 BPM, 真值 62.2 BPM。
    #
    # 为什么不能取第一个峰: 基频两侧常有低矮旁瓣(实测 CTR 在 lag 211 处
    # r=0.35, 真周期 226 处 r=0.81), 取第一个会把频率抬高一拍。
    #
    # 所以: 先筛 r > 0.7 的峰, 在其中取最小 lag。r 的绝对门槛保证不会选到
    # 旁瓣, 最小 lag 保证不会选到倍周期。
    pk_ac, _ = sg.find_peaks(seg, height=0.7)
    if pk_ac.size:
        lag = lag_lo + int(pk_ac[0])
        r_lag = float(seg[pk_ac[0]])
    else:
        # 没有够高的峰(信噪比差): 退回最高峰
        lag = lag_lo + int(np.argmax(seg))
        r_lag = float(seg.max())

    f, Pw = sg.welch(y, fs=fps, nperseg=min(n, 2048))
    band = (f >= lo_hz) & (f <= hi_hz)
    fb, Pb = f[band], Pw[band]
    f_psd = float(fb[int(np.argmax(Pb))])

    z = (y - y.mean()) / (y.std() + 1e-9)
    # 一次收缩产生两个尖峰(缩短开始、舒张开始), 用 0.6 周期的不应期压掉第二个
    pk, _ = sg.find_peaks(z, distance=max(2, int(0.6 * lag)), prominence=0.5)
    if len(pk) >= 3:
        gaps = np.diff(pk)
        keep = gaps[gaps < 1.6 * lag]
        period_pk = float(np.median(keep)) if keep.size else float(np.median(gaps))
    else:
        period_pk = float(lag)
    return dict(lag=lag, peaks=pk, period_pk=period_pk, f_psd=f_psd,
                bpm_ac=60.0 * fps / lag, bpm_psd=60.0 * f_psd,
                bpm_pk=60.0 * fps / period_pk)


# ----------------------------------------------------------------------------
# 单组处理
# ----------------------------------------------------------------------------
def process(tag, path, out, n_s=64, n_cyc=64, max_frames=None, fold_harm=0):
    print("=" * 78)
    print(f"[{tag}] {path}")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"无法打开: {path}")
    W_img = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H_img = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    T = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 200.0)
    print(f"      {W_img}×{H_img}, {T} 帧, {fps:.1f} fps, {T/fps:.2f} s")

    # ---------------- 固定阈值: 24 帧均匀采样的纹理图
    probe = []
    for k in range(24):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(k * (T - 1) / 23))
        ok, fr = cap.read()
        if ok:
            probe.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    thr_hi, thr_lo = AD.estimate_thresholds([AD.texture_map(g) for g in probe])
    print(f"      滞后阈值: 高 {thr_hi:.2f} / 低 {thr_lo:.2f}")

    # ---------------- 单趟流式
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    n_use = T if max_frames is None else min(T, max_frames)
    w_all = np.zeros((n_use, n_s), np.float32)
    wup_all = np.zeros((n_use, n_s), np.float32)
    wlo_all = np.zeros((n_use, n_s), np.float32)
    clip_all = np.zeros((n_use, n_s, 2), bool)
    cnt_all = np.zeros((n_use, n_s), np.int16)
    L_all = np.full(n_use, np.nan)
    Wd_all = np.full(n_use, np.nan)
    ang_all = np.full(n_use, np.nan)
    cx_all = np.full(n_use, np.nan)
    cy_all = np.full(n_use, np.nan)
    area_all = np.zeros(n_use)
    touch = np.zeros((n_use, 4), bool)
    motion = np.zeros(n_use)
    prev = None
    ok_n = 0
    k = -1

    for k in range(n_use):
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        m = AD.segment_adult_v2(g, thr_hi, thr_lo)
        area_all[k] = m.sum()
        touch[k] = [m[0].any(), m[-1].any(), m[:, 0].any(), m[:, -1].any()]

        r = AD.principal_axes(m)
        if r is not None:
            L_all[k], Wd_all[k] = r["L"], r["W"]
            ang_all[k] = r["angle"]
            cx_all[k], cy_all[k] = r["center"]
            p = width_profile(m, r["center"], r["major"], r["minor"], n_s=n_s)
            wup_all[k], wlo_all[k] = p["w_up"], p["w_lo"]
            clip_all[k, :, 0], clip_all[k, :, 1] = p["clip_up"], p["clip_lo"]
            cnt_all[k] = p["cnt"]
            w_all[k], _ = fill_clipped(p["w_up"], p["w_lo"],
                                       p["clip_up"], p["clip_lo"])
            ok_n += 1

        # 帧差: 只统计细胞内部(用当前掩膜), 避免全局曝光闪变混进来
        if prev is not None:
            d = np.abs(g.astype(np.float32) - prev)
            motion[k] = float(d[m].mean()) if m.any() else float(d.mean())
        prev = g.astype(np.float32)
        if (k + 1) % 4000 == 0:
            print(f"      已处理 {k+1}/{n_use} 帧 ({ok_n} 帧分割成功)")
    cap.release()
    n_use = k + 1
    for a in (w_all, wup_all, wlo_all, clip_all, cnt_all, L_all, Wd_all,
              ang_all, cx_all, cy_all, area_all, touch, motion):
        a = a[:n_use]
    w_all, wup_all, wlo_all = w_all[:n_use], wup_all[:n_use], wlo_all[:n_use]
    clip_all, cnt_all = clip_all[:n_use], cnt_all[:n_use]
    L_all, Wd_all = L_all[:n_use], Wd_all[:n_use]
    ang_all, cx_all, cy_all = ang_all[:n_use], cx_all[:n_use], cy_all[:n_use]
    area_all, touch, motion = area_all[:n_use], touch[:n_use], motion[:n_use]
    print(f"      分割成功 {ok_n}/{n_use}, 触边帧: 上 {touch[:,0].sum()} "
          f"下 {touch[:,1].sum()} 左 {touch[:,2].sum()} 右 {touch[:,3].sum()}")
    n_clip_s = int(clip_all.any(axis=(0, 2)).sum())
    n_clip_both = int((clip_all[..., 0] & clip_all[..., 1]).any(axis=(0, 1)).sum())
    print(f"      半宽被裁: {n_clip_s}/{n_s} 个站位(双侧都被裁 {n_clip_both} 个)")

    # ---------------- 半宽剖面: 补缺 + 沿 s 平滑
    good = np.isfinite(L_all) & (cnt_all.sum(axis=1) > 0)
    if good.sum() < n_use * 0.8:
        raise RuntimeError(f"{tag}: 有效分割仅 {good.sum()}/{n_use}")
    for k in range(n_use):
        if not good[k]:
            w_all[k] = np.median(w_all[good], axis=0)
    w_all = smooth_width(w_all, win=9, poly=3)
    print(f"      端点半宽: 首 {w_all[:,0].mean():.1f} / 末 {w_all[:,-1].mean():.1f} px,"
          f" 中段 {w_all[:,n_s//2].mean():.1f} px")

    # 长轴做 5 帧中值: 单帧掩膜偶尔越界会把 L 打出一个尖刺
    L_med = sg.medfilt(L_all.astype(np.float64), 5)

    # ---------------- 周期
    det = detect_period(motion, fps)
    per = det["period_pk"]
    bpm = 60.0 * fps / per
    print(f"      周期: 自相关 {det['lag']/fps:.4f} s ({det['bpm_ac']:.1f} BPM) / "
          f"PSD {det['bpm_psd']:.1f} / 峰间隔 {per/fps:.4f} s "
          f"({det['bpm_pk']:.1f} BPM), {len(det['peaks'])} 个峰")

    # ---------------- 去慢漂移(只在折叠用的副本上做, 原始量保留)
    # 拍摄期间细胞在视野里缓慢平移, 长轴基线跟着漂; VERA 的基线漂了 65 px
    # 而收缩幅度只有 15 px, 不去漂就折叠会把波形撑成台阶。
    # 注意: L_med / w_all 本身保持绝对值不动, 下面落盘的也是绝对值。
    L_fold_in = detrend_slow(L_med, per)
    w_fold_in = detrend_slow_2d(w_all, per)
    print(f"      去慢漂移(3 周期窗口): L 基线 std {np.std(L_med):.1f} → "
          f"{np.std(L_fold_in):.1f} px")

    # ---------------- 相位折叠(锚定到长轴最短点, 逐相位箱中位)
    #
    # 锚点为什么不用运动峰: 运动峰是"形变速度最大"的时刻, 落在快速缩短段的
    # 中间。拿它当周期起点, 折叠波形的最短点会漂到相位 0.05 附近, 末尾再
    # 出现一段回跳, 相位零点没有生理含义。
    # 做法: 用运动峰定出周期(可靠, 尖峰干净), 再把每个锚点挪到 ±0.3 周期内
    # 长轴的最小值上。这样相位 0 = 收缩峰, 折叠波形首尾相接。
    anchors = det["peaks"]
    if len(anchors) < 3:
        raise RuntimeError(f"{tag}: 收缩峰仅 {len(anchors)} 个")
    win = int(0.3 * per)
    refined = []
    for a in anchors:
        lo_i, hi_i = max(0, a - win), min(n_use, a + win + 1)
        refined.append(lo_i + int(np.argmin(L_fold_in[lo_i:hi_i])))
    anchors = np.unique(np.array(refined, int))
    # 去掉因窗口重叠而挤在一起的重复锚点
    keep = [anchors[0]]
    for a in anchors[1:]:
        if a - keep[-1] >= 0.5 * per:
            keep.append(a)
    anchors = np.array(keep, int)
    print(f"      锚点已对齐到长轴最短点: {len(anchors)} 个")

    box = [[] for _ in range(n_cyc)]
    cyc_ranges = []
    for i in range(len(anchors) - 1):
        a, b = int(anchors[i]), int(anchors[i + 1])
        if b - a < 0.5 * per or b > n_use:
            continue
        cyc_ranges.append((a, b))
        for t in range(a, b):
            k = int(round((t - a) / (b - a) * n_cyc)) % n_cyc
            box[k].append(t)
    fn = np.array([len(b) for b in box])
    if fn.min() == 0:
        raise RuntimeError(f"{tag}: 相位箱最小帧数 0")
    fw = np.array([np.median(w_fold_in[b], axis=0) for b in box])
    fL = np.array([np.median(L_fold_in[b]) for b in box])
    print(f"      相位折叠: {len(cyc_ranges)} 个完整周期, 每箱 {fn.min()}–{fn.max()} 帧")

    if fold_harm and fold_harm > 0:
        F = np.fft.rfft(fw, axis=0)
        F[fold_harm + 1:] = 0.0
        fw = np.fft.irfft(F, n=n_cyc, axis=0)
        FL = np.fft.rfft(fL)
        FL[fold_harm + 1:] = 0.0
        fL = np.fft.irfft(FL, n=n_cyc)
        print(f"      相位轴 {fold_harm} 阶傅里叶截断")
    else:
        fw = np.array([smooth_phase(fw[:, k]) for k in range(n_s)]).T
        fL = smooth_phase(fL)

    # ---------------- 收缩指标
    # 相位原点统一取**长轴最短**(收缩峰), 而不是运动信号的峰: 运动峰是"速度
    # 最大"的时刻, 落在快速缩短段中间(实测已在缩短了约 40%), 拿它当零点算
    # 达峰时间会得到 35 ms 这种没有生理意义的数。从最短点起算, 前后都清楚。
    ph = np.arange(n_cyc) / n_cyc
    i_min = int(np.argmin(fL))
    i_max = int(np.argmax(fL))
    L_diast = float(np.percentile(fL, 95))
    L_syst = float(fL.min())
    amp = max(L_diast - L_syst, 1e-6)
    FS = amp / L_diast                       # 缩短分数

    def walk(start, step, test):
        """从 start 沿 step 方向走(循环), 返回第一个满足 test 的偏移量。"""
        for j in range(1, n_cyc):
            i = (start + step * j) % n_cyc
            if test(fL[i]):
                return j
        return n_cyc

    # 收缩起点: 从最短点往回走, 到长度恢复到 95% 舒张值
    j_on = walk(i_min, -1, lambda v: v >= L_diast - 0.05 * amp)
    # 舒张 50% / 90%: 从最短点往前走
    j_50 = walk(i_min, +1, lambda v: v >= L_syst + 0.5 * amp)
    j_90 = walk(i_min, +1, lambda v: v >= L_syst + 0.9 * amp)
    ms_per_bin = per / fps * 1000 / n_cyc
    t_short = j_on * ms_per_bin              # 缩短时程
    RT50 = j_50 * ms_per_bin
    RT90 = j_90 * ms_per_bin
    w_diast = fw[i_max]
    w_syst = fw[i_min]
    thick = (w_syst - w_diast) / np.maximum(w_diast, 1e-6)
    print(f"      长轴 {L_diast:.1f}(舒张) → {L_syst:.1f}(收缩) px, "
          f"缩短分数 {100*FS:.2f}%")
    print(f"      收缩时程 {t_short:.0f} ms, RT50 {RT50:.0f} ms, RT90 {RT90:.0f} ms"
          f" (每相位箱 {ms_per_bin:.1f} ms)")
    print(f"      半宽中段: 舒张 {w_diast[n_s//2]:.1f} → 收缩 "
          f"{w_syst[n_s//2]:.1f} px ({100*thick[n_s//2]:.1f}%)")

    # ---------------- 落盘
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(
        os.path.join(out, f"contours_{tag}.npz"),
        w=w_all.astype(np.float32), w_up=wup_all.astype(np.float32),
        w_lo=wlo_all.astype(np.float32), clip=clip_all,
        cnt=cnt_all, L=L_all.astype(np.float32), L_med=L_med.astype(np.float32),
        W=Wd_all.astype(np.float32), angle=ang_all.astype(np.float32),
        cx=cx_all.astype(np.float32), cy=cy_all.astype(np.float32),
        area=area_all.astype(np.float32), touch=touch,
        motion=motion.astype(np.float32),
        peaks=anchors.astype(np.int32), fps=fps, T=n_use,
        thr_hi=thr_hi, thr_lo=thr_lo, size=(W_img, H_img), n_s=n_s)
    np.savez_compressed(
        os.path.join(out, f"folded_{tag}.npz"),
        w=fw.astype(np.float32), L=fL.astype(np.float32),
        w_diast=w_diast.astype(np.float32),
        w_syst=w_syst.astype(np.float32),
        n_frames=fn.astype(np.int32), n_phase=n_cyc, n_s=n_s,
        period_frames=float(per), bpm=float(bpm), fps=fps,
        anchors=anchors.astype(np.int32),
        i_min=int(i_min), i_max=int(i_max),
        cx=float(np.nanmedian(cx_all)), cy=float(np.nanmedian(cy_all)),
        clip_station=(clip_all.any(axis=(0, 2))))

    # ---------------- 叠加图: 舒张相与收缩相
    cap = cv2.VideoCapture(path)
    shots = []
    for kk, name in ((i_max, "舒张相"), (i_min, "收缩相")):
        ts = box[kk]
        if not ts:
            continue
        t = int(ts[len(ts) // 2])
        cap.set(cv2.CAP_PROP_POS_FRAMES, t)
        ok, fr = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        m = AD.segment_adult_v2(g, thr_hi, thr_lo)
        vis = cv2.cvtColor(cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX),
                           cv2.COLOR_GRAY2BGR)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cs, -1, (0, 220, 120), 1)
        r = AD.principal_axes(m)
        if r is not None:
            c = r["center"]
            v = r["major"] * r["L"] / 2
            cv2.line(vis, tuple(np.int32(c - v)), tuple(np.int32(c + v)),
                     (60, 180, 255), 1)
        cv2.putText(vis, f"{tag} {name} t={t}", (4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1,
                    cv2.LINE_AA)
        shots.append(vis)
    cap.release()
    if shots:
        cv2.imwrite(os.path.join(out, f"overlay_{tag}.png"), np.vstack(shots))

    # ---------------- 折叠波形图
    fig, ax = plt.subplots(2, 2, figsize=(14, 8))
    phx = np.arange(n_cyc) / n_cyc
    for k in range(0, n_s, max(1, n_s // 8)):
        ax[0, 0].plot(phx, fw[:, k], lw=1.2, label=f"s={k/(n_s-1):.2f}")
    ax[0, 0].set_xlabel("相位")
    ax[0, 0].set_ylabel("半宽 w / px")
    ax[0, 0].set_title(f"{tag}: 折叠后 w(s) 剖面")
    ax[0, 0].legend(fontsize=7, ncol=2)
    ax[0, 0].grid(alpha=0.3)

    ax[0, 1].plot(phx, fL, "r-o", ms=4)
    ax[0, 1].axhline(L_diast, ls=":", c="gray", lw=1)
    ax[0, 1].axhline(L_syst, ls=":", c="gray", lw=1)
    ax[0, 1].set_xlabel("相位")
    ax[0, 1].set_ylabel("长轴 L / px")
    ax[0, 1].set_title(f"L(相位): 缩短分数 {100*FS:.1f}%, {bpm:.1f} BPM")
    ax[0, 1].grid(alpha=0.3)

    # 逐周期叠加(检验节律稳定性)
    for (a, b) in cyc_ranges:
        tt = np.linspace(0, 1, b - a)
        ax[1, 0].plot(tt, L_med[a:b], lw=0.6, alpha=0.5)
    ax[1, 0].set_xlabel("周期内相位")
    ax[1, 0].set_ylabel("长轴 L / px")
    ax[1, 0].set_title(f"逐周期 L 波形({len(cyc_ranges)} 个周期)")
    ax[1, 0].grid(alpha=0.3)

    ax[1, 1].plot(phx, fw[i_min] - fw[i_max], "-o", ms=3, label="收缩−舒张")
    ax[1, 1].axhline(0, color="gray", lw=0.8)
    ax[1, 1].set_xlabel("s (沿长轴)")
    ax[1, 1].set_ylabel("Δw / px")
    ax[1, 1].set_title("各站位收缩期增厚量")
    ax[1, 1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"fold_{tag}.png"), dpi=120)
    plt.close(fig)

    # ---------------- 元信息
    info = dict(
        tag=tag, video=os.path.basename(path), T=int(n_use),
        fps=float(fps), size=[W_img, H_img],
        thr_hi=float(thr_hi), thr_lo=float(thr_lo),
        n_s=int(n_s), n_phase=int(n_cyc),
        period_frames=float(per), period_sec=float(per / fps),
        bpm=float(bpm), bpm_ac=float(det["bpm_ac"]),
        bpm_psd=float(det["bpm_psd"]), bpm_pk=float(det["bpm_pk"]),
        freq_resolution_bpm=float(60 * fps / n_use),
        n_peaks=int(len(anchors)), n_cycles=int(len(cyc_ranges)),
        L_diast=float(L_diast), L_syst=float(L_syst),
        L_mean=float(np.mean(fL)), FS=float(FS),
        L_modulation=float((fL.max() - fL.min()) / fL.mean()),
        RT50_ms=float(RT50), RT90_ms=float(RT90),
        t_short_ms=float(t_short), ms_per_phase_bin=float(ms_per_bin),
        W_mean=float(np.nanmedian(Wd_all)),
        W_min=float(np.nanpercentile(Wd_all, 2)),
        W_max=float(np.nanpercentile(Wd_all, 98)),
        thick_mid=float(thick[n_s // 2]),
        thick_max=float(np.nanmax(thick)),
        w_modulation=float((fw[i_min].mean() - fw[i_max].mean())
                           / fw[i_max].mean()),
        area_diast=float(np.median(area_all)),
        area_modulation=float((np.percentile(area_all, 98)
                               - np.percentile(area_all, 2))
                              / max(area_all.mean(), 1)),
        angle_median=float(np.nanmedian(np.mod(ang_all, 180))),
        touch_top=int(touch[:, 0].sum()), touch_bottom=int(touch[:, 1].sum()),
        touch_left=int(touch[:, 2].sum()), touch_right=int(touch[:, 3].sum()),
        n_clip_station=int(n_clip_s), n_clip_both=int(n_clip_both),
        seg_ok=int(ok_n),
        L_W_ratio=float(np.mean(fL) / np.nanmedian(Wd_all)))
    with open(os.path.join(out, f"info_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"      长轴/短轴 = {info['L_W_ratio']:.2f}, "
          f"角度中位 {info['angle_median']:.1f}°")
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default="CTR,ISO,VERA")
    ap.add_argument("--out", default="output/adult")
    ap.add_argument("--n-s", type=int, default=64)
    ap.add_argument("--n-phase", type=int, default=64)
    ap.add_argument("--fold-harm", type=int, default=0,
                    help="相位轴傅里叶截断阶数; 0=不截断(成年心肌细胞默认)")
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    all_info = {}
    for tag in [t.strip() for t in args.tags.split(",") if t.strip()]:
        path, cn = VIDEOS[tag]
        if not os.path.exists(path):
            print(f"跳过 {tag}: 文件不存在 {path}")
            continue
        all_info[tag] = process(tag, path, args.out, n_s=args.n_s,
                                n_cyc=args.n_phase,
                                max_frames=args.max_frames,
                                fold_harm=args.fold_harm)
        all_info[tag]["label_cn"] = cn

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "info_all.json"), "w",
              encoding="utf-8") as f:
        json.dump(all_info, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 78)
    print(f"{'组':5s} {'频率':>9s} {'周期/s':>8s} {'缩短分数':>8s} "
          f"{'收缩/ms':>8s} {'RT50/ms':>8s} {'长/宽':>6s}")
    for tag, v in all_info.items():
        print(f"{tag:5s} {v['bpm']:6.2f}BPM {v['period_sec']:8.4f} "
              f"{100*v['FS']:7.2f}% {v['t_short_ms']:8.0f} {v['RT50_ms']:8.0f} "
              f"{v['L_W_ratio']:6.2f}")


if __name__ == "__main__":
    main()
