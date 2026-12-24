# -*- coding: utf-8 -*-
"""
01_extract_contours.py — 实践要求①
从显微视频截取至少一个完整跳动周期, 提取并平滑二维轮廓。

流程分两趟流式处理, 避免把整段高分辨率视频读进内存:
  第一趟: 逐帧分割 -> 投影面积信号 -> 周期检测(自相关 + PSD + 峰间隔三重交叉验证)
  第二趟: 只重新读取所选周期内的帧 -> 轮廓提取 + 极坐标 S-G 平滑

输出 (output/contours/):
  overlay_t{t:04d}.png   轮廓叠加图
  smoothed_cycle.npz     完整跳动周期的平滑轮廓
  masks_cycle.npz        周期内二值 mask
  area_signal.png        面积-时间信号与周期检测
  cycle_info.json        周期、频率等元信息
"""
import argparse
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):   # Windows 控制台编码适配
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal as sg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (segment_frame, extract_contour, smooth_contour_arclen,
                    smooth_contour_polar, poly_to_radial,
                    temporal_smooth_radial)
import bio

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------- 视频工具
def video_info(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"无法打开视频: {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return n, float(fps), w, h


def iter_frames(path, idx=None):
    """逐帧读取灰度图; idx 给定时只产出这些帧号(需升序)。"""
    cap = cv2.VideoCapture(path)
    want = None if idx is None else set(int(i) for i in idx)
    t = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if want is None or t in want:
            yield t, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        t += 1
        if want is not None and t > max(want):
            break
    cap.release()


# ---------------------------------------------------------------- 周期检测
def align_cycle_start(pts, ref):
    """
    把弧长等距点集的起点循环平移, 使其与参考帧的点对应关系最优。

    为什么需要: 弧长参数化的采样起点由 findContours 返回的首点决定, 各帧
    之间是任意的(实测相邻帧循环位移中位数 18/256 点, 最大 255)。若直接对
    弧长点做时间维平滑, 会把细胞不同部位混在一起平均, 实测面积调制从
    16.3% 虚增到 28.5%。循环对齐后相邻帧同名点平均距离从 27.5 px 降到
    5.7 px, 点对应关系才真正建立。

    用复数序列的循环互相关找最优位移(等价于最小化对应点距离平方和)。
    """
    a = pts[:, 0] + 1j * pts[:, 1]
    b = ref[:, 0] + 1j * ref[:, 1]
    cc = np.fft.ifft(np.fft.fft(a) * np.conj(np.fft.fft(b)))
    return np.roll(pts, -int(np.argmax(cc.real)), axis=0)


def align_cycle(pts_arr):
    """逐帧对齐到上一帧(链式), 保证整段周期点序一致。"""
    out = np.array(pts_arr, float, copy=True)
    for k in range(1, len(out)):
        out[k] = align_cycle_start(out[k], out[k - 1])
    return out


def smooth_cycle_temporal(pts, window=9, poly=3, med=5):
    """
    周期内的时间维平滑(作用于已对齐的弧长等距点集 x(s)/y(s))。

    分两步:
    1) 时间维中值滤波(med) — 去除单帧闪烁。分割在个别帧会突然吞进或吐出
       一小块区域(实测面积在 33.5k/36.8k 两个平台间单帧跳变), 这种尖峰
       是 S-G 平滑压不住的, 中值滤波能干净地剔除而不模糊缓慢的收缩过程。
    2) 循环 Savitzky-Golay(poly) — 平滑残余抖动, 保留搏动波形。

    注意: 本函数只用于 2D 交付物(叠加图 / 弧长点)。三维网格用的是 r(θ)
    空间的时间平滑(temporal_smooth_radial), 因为那里需要角度对齐。
    """
    pts = np.asarray(pts, float)
    N, M = pts.shape[0], pts.shape[1]

    if med and med >= 3:
        h = med // 2
        p_m = np.empty_like(pts)
        for k in range(N):
            idx = [(k + d) % N for d in range(-h, h + 1)]
            p_m[k] = np.median(pts[idx], axis=0)
        pts = p_m

    if window and window >= 5:
        pad = window // 2
        p_s = np.empty_like(pts)
        for i in range(M):
            for j in range(2):
                col = pts[:, i, j]
                ext = np.concatenate([col[-pad:], col, col[:pad]])
                p_s[:, i, j] = sg.savgol_filter(ext, window, poly)[pad:-pad]
        pts = p_s

    return pts


def radial_from_points(pts_arr, centers, n_theta=256):
    """把弧长等距点集逐帧转成 r(θ), 供三维网格与时间平滑使用。"""
    return np.stack([poly_to_radial(pts_arr[k], centers[k], n_theta)[1]
                     for k in range(len(pts_arr))])


def detect_period(areas, fps, lo_hz=0.2, hi_hz=5.0):
    """
    三重交叉验证的周期检测。
    返回 dict: 各方法估计 + 选定的周期(帧) + 峰值索引。
    自相关最稳健(对波形形状不敏感), PSD 与峰间隔用于交叉验证。
    """
    a = np.asarray(areas, dtype=float)
    y = sg.detrend(a)
    y = y - y.mean()
    n = len(y)

    # --- 1) 自相关
    ac = sg.correlate(y, y, mode="full")[n - 1:]
    ac = ac / (ac[0] + 1e-15)
    lag_lo, lag_hi = int(fps / hi_hz), min(int(fps / lo_hz), n - 2)
    seg = ac[lag_lo:lag_hi]
    # 取自相关在合理范围内的第一个显著局部极大, 避免选到 2 倍周期
    pk_ac, _ = sg.find_peaks(seg, height=0.2)
    if pk_ac.size:
        lag = lag_lo + int(pk_ac[0])             # 第一个峰 = 基周期
    else:
        lag = lag_lo + int(np.argmax(seg))

    # --- 2) PSD 主频(带内), 但取自相关给出的基频邻域内的峰
    f, Pw = sg.welch(y, fs=fps, nperseg=min(n, 1024))
    band = (f >= lo_hz) & (f <= hi_hz)
    fb, Pb = f[band], Pw[band]
    f_psd = fb[int(np.argmax(Pb))]

    # --- 3) 峰间隔(用自相关周期定最小距离, 避免把谐波当峰)
    period0 = float(lag)
    z = (a - a.mean()) / (a.std() + 1e-9)
    z = sg.medfilt(z, 5)
    pk, _ = sg.find_peaks(z, distance=max(2, int(0.6 * period0)),
                          prominence=0.2)
    if len(pk) >= 2:
        gaps = np.diff(pk)
        # 只保留接近基周期的间隔(去掉漏检造成的 2 倍间隔)
        keep = gaps[gaps < 1.6 * period0]
        period_pk = float(np.median(keep)) if keep.size else float(np.median(gaps))
    else:
        period_pk = period0

    return dict(period_ac=float(lag), period_psd=float(fps / f_psd),
                period_pk=period_pk, f_psd=float(f_psd),
                bpm_ac=60.0 * fps / lag, bpm_psd=60.0 * f_psd,
                bpm_pk=60.0 * fps / period_pk,
                peaks=pk, ac=ac, lag=lag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?",
                    default="9-D2-2_2026-10-18-110618-0000.avi")
    ap.add_argument("--out", default="output/contours")
    ap.add_argument("--step", type=int, default=1,
                    help="分割抽样步长(帧); 1 = 逐帧")
    ap.add_argument("--n-points", type=int, default=256, help="平滑轮廓点数")
    ap.add_argument("--n-cycle-frames", type=int, default=40,
                    help="完整周期重采样帧数(动画用)")
    ap.add_argument("--polarity", default="auto",
                    choices=["auto", "dark", "bright"])
    ap.add_argument("--temporal-window", type=int, default=9,
                    help="周期内时间维平滑窗口(帧); 0 = 不平滑")
    ap.add_argument("--temporal-med", type=int, default=5,
                    help="周期内时间维中值滤波窗口(帧); 0 = 不去尖峰")
    ap.add_argument("--phase-fold", dest="phase_fold", action="store_true",
                    default=True,
                    help="按收缩峰锚定做跨周期相位折叠(默认开), "
                         "得到跨周期平均搏动波形")
    ap.add_argument("--no-phase-fold", dest="phase_fold", action="store_false",
                    help="关闭相位折叠, 只输出单个周期的逐帧轮廓")
    ap.add_argument("--fold-smooth", type=int, default=0,
                    help="相位折叠后沿相位轴的循环 S-G 窗口; 0 = 不平滑")
    ap.add_argument("--fold-harm", type=int, default=4,
                    help="相位折叠后沿相位轴的傅里叶截断阶数; 0 = 不截断")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    T, fps, W, H = video_info(args.video)
    print(f"[1/6] 视频: {args.video}")
    print(f"      {T} 帧, {fps:.3f} fps, {W}x{H}, 时长 {T/fps:.3f} s")
    print(f"      频率分辨率 df = fps/T = {fps/T:.4f} Hz = {60*fps/T:.2f} BPM")

    # ---------------- 第一趟: 面积信号
    print("[2/6] 第一趟: 逐帧分割, 计算投影面积信号 …")
    idx = list(range(0, T, args.step))
    if args.polarity == "auto":
        # 用前若干帧分别在两种极性下试分割, 取面积信号周期性更强者
        probe_idx = idx[:: max(1, len(idx) // 60)][:60]
        scores = {}
        for pol in ("dark", "bright"):
            ar = []
            for t, g in iter_frames(args.video, probe_idx):
                ar.append(segment_frame(g, polarity=pol).sum())
            ar = np.asarray(ar, float)
            if ar.max() <= 0 or ar.std() < 1e-6:
                scores[pol] = -1.0
                continue
            z = (ar - ar.mean()) / ar.std()
            sp = np.abs(np.fft.rfft(z)) ** 2
            scores[pol] = float(sp[1:].max() / (sp[1:].sum() + 1e-9))
            print(f"      极性 {pol:6s}: 面积 {ar.min():.0f}–{ar.max():.0f}, "
                  f"周期性得分 {scores[pol]:.4f}")
        polarity = max(scores, key=scores.get)
    else:
        polarity = args.polarity
    print(f"      采用极性: "
          f"{'暗细胞/亮背景(明场)' if polarity=='dark' else '亮细胞/暗背景'}"
          f"  [{'自动' if args.polarity=='auto' else '指定'}]")

    areas = np.zeros(len(idx), float)
    for i, (t, g) in enumerate(iter_frames(args.video, idx)):
        areas[i] = segment_frame(g, polarity=polarity).sum()
        if (i + 1) % 200 == 0:
            print(f"      已处理 {i+1}/{len(idx)} 帧")
    valid = areas > 0
    print(f"      有效分割 {valid.sum()}/{len(areas)} 帧, "
          f"面积 {areas.min():.0f}–{areas.max():.0f} px² "
          f"(调制 {100*(areas.max()-areas.min())/max(areas.mean(),1):.2f}%)")

    # ---------------- 周期检测
    print("[3/6] 周期检测(自相关 / PSD / 峰间隔) …")
    fs = fps / args.step
    det = detect_period(areas, fs)
    print(f"      自相关 : 周期 {det['period_ac']*args.step:.1f} 帧 "
          f"({det['period_ac']/fs:.4f} s) -> {det['bpm_ac']:.2f} BPM")
    print(f"      PSD    : 主频 {det['f_psd']:.4f} Hz -> {det['bpm_psd']:.2f} BPM")
    print(f"      峰间隔 : 周期 {det['period_pk']*args.step:.1f} 帧 "
          f"-> {det['bpm_pk']:.2f} BPM")
    print(f"      检出 {len(det['peaks'])} 个收缩峰")

    period_frames = det["period_ac"] * args.step
    bpm = 60.0 * fps / period_frames
    n_cycles = T / period_frames

    # 选一个最接近中位周期的完整周期
    pk = det["peaks"]
    if len(pk) >= 2:
        gaps = np.diff(pk) * args.step
        i = int(np.argmin(np.abs(gaps - period_frames)))
        f0, f1 = int(pk[i] * args.step), int(pk[i + 1] * args.step)
    else:
        f0 = int(0.1 * T)
        f1 = int(min(T - 1, f0 + period_frames))
    print(f"      选定完整周期: 帧 {f0} → {f1} ({f1-f0} 帧, "
          f"{(f1-f0)/fps:.4f} s), 全片约 {n_cycles:.2f} 个周期")

    # ---------------- 第二趟: 轮廓
    print("[4/6] 第二趟: 提取并平滑周期内每一帧的轮廓 …")
    n_cyc = args.n_cycle_frames
    t_cyc = np.linspace(f0, f1, n_cyc, endpoint=False).astype(int)
    pts_list, centers, masks_cyc = [], [], []
    cnts_list = []
    for t, g in iter_frames(args.video, t_cyc):
        mask = segment_frame(g, polarity=polarity)
        cnt = extract_contour(mask)
        if cnt is None or len(cnt) < 30:
            print(f"      警告: 帧 {t} 无有效轮廓, 跳过")
            continue
        pts, center, _, _ = smooth_contour_polar(cnt, n_points=args.n_points)
        pts_list.append(pts)
        centers.append(center)
        masks_cyc.append(mask)
        cnts_list.append(cnt.astype(np.float64))
    if len(pts_list) < n_cyc * 0.8:
        raise RuntimeError(f"有效轮廓帧数不足 ({len(pts_list)}/{n_cyc})")
    pts_arr = np.stack(pts_list)
    centers_arr = np.asarray(centers)
    masks_arr = np.stack(masks_cyc)
    t_used = t_cyc[: len(pts_list)]
    print(f"      得到 {len(pts_list)} 帧平滑轮廓, 每帧 {args.n_points} 点")

    # ---------------- 相位折叠: 跨周期平均
    # 单个周期内逐帧面积/半径的噪声(1-2 px)与搏动形变(5-8 px)同量级,
    # 任一单周期窗口都会被噪声扭成多相波形(实测 8 个候选窗口都有 50-72 次
    # 转折)。把全片各周期按相位对齐后逐相位取中位数, 可把噪声压低
    # sqrt(箱内帧数)≈5 倍, 得到"跨周期平均搏动波形"。这是心肌细胞/心电
    # 分析的标准做法(phase folding / cycle averaging), 代价是假设各周期
    # 形态一致。
    #
    # 对齐方式用"峰锚定"而非固定周期: 实测周期在 145-167 帧之间漂移
    # (峰间隔 [150,158,159,155,154,151,151,151]), 若按固定 P 折叠, 相位
    # 会随周期序号线性滑移, 把波形糊成基线漂移。改为逐周期用相邻两个收缩
    # 峰做归一化相位, 每个周期独立映射到 [0,1)。
    fold_pts, fold_centers, fold_masks, fold_radius = None, None, None, None
    if args.phase_fold:
        anchors = [int(p * args.step) for p in det["peaks"]]
        anchors = [a for a in anchors if 0 <= a < T]
        if len(anchors) < 3:
            print("      警告: 收缩峰不足 3 个, 跳过相位折叠")
        else:
            print(f"      相位折叠: {len(anchors)} 个收缩峰锚定, "
                  f"峰间隔 {np.diff(anchors).tolist()}")
            # 收集每个相位箱需要的帧号
            box_of_t = {}
            for i in range(len(anchors) - 1):
                a, b = anchors[i], anchors[i + 1]
                for t in range(a, b):
                    k = int(round((t - a) / (b - a) * n_cyc)) % n_cyc
                    box_of_t.setdefault(k, []).append(t)
            want = sorted({t for ts in box_of_t.values() for t in ts})
            rad_by_t, cen_by_t, msk_by_t = {}, {}, {}
            for t, g in iter_frames(args.video, want):
                mask = segment_frame(g, polarity=polarity)
                cnt = extract_contour(mask)
                if cnt is None or len(cnt) < 30:
                    continue
                _, center, r_u, _ = smooth_contour_polar(cnt,
                                                        n_points=args.n_points)
                rad_by_t[t] = r_u
                cen_by_t[t] = center
                msk_by_t[t] = mask
            f_pts, f_cen, f_msk, f_rad = [], [], [], []
            th = np.linspace(-np.pi, np.pi, args.n_points + 1)[:-1]
            for k in range(n_cyc):
                ok = [t for t in box_of_t.get(k, []) if t in rad_by_t]
                if len(ok) < 2:
                    raise RuntimeError(f"相位箱 {k} 有效帧不足 ({len(ok)})")
                r_med = np.median(np.stack([rad_by_t[t] for t in ok]), axis=0)
                c_med = np.median(np.stack([cen_by_t[t] for t in ok]), axis=0)
                f_pts.append(np.stack([c_med[0] + r_med * np.cos(th),
                                       c_med[1] + r_med * np.sin(th)], axis=-1))
                f_cen.append(c_med)
                f_rad.append(r_med)
                f_msk.append(msk_by_t[ok[len(ok) // 2]])
            fold_pts = np.stack(f_pts)
            fold_centers = np.asarray(f_cen)
            fold_radius = np.stack(f_rad)
            fold_masks = np.stack(f_msk)
            # 折叠后再沿相位轴做低阶傅里叶截断: 相位折叠已把噪声压低 ~5 倍,
            # 残余 ±0.3 px 抖动仍在收缩期平台上造成十余次转折。心肌细胞一个
            # 周期的 r(θ) 沿相位轴是平滑的单相收缩-舒张, 高次谐波纯属噪声。
            # 实测 4 阶重建与原波形的相关系数 0.9915、最大偏差 0.50 px,
            # 而转折数从 13 降到 6, 故用谐波截断而非 S-G(更可解释、更保形)。
            if args.fold_harm and args.fold_harm > 0:
                F = np.fft.rfft(fold_radius, axis=0)
                F[args.fold_harm + 1:] = 0.0
                fold_radius = np.fft.irfft(F, n=n_cyc, axis=0)
                th2 = np.linspace(-np.pi, np.pi, args.n_points + 1)[:-1]
                fold_pts = np.stack([
                    np.stack([fold_centers[k, 0] + fold_radius[k] * np.cos(th2),
                              fold_centers[k, 1] + fold_radius[k] * np.sin(th2)],
                             axis=-1) for k in range(n_cyc)])
            if args.fold_smooth and args.fold_smooth >= 5:
                w = args.fold_smooth
                pad = w // 2
                rs = np.empty_like(fold_radius)
                for j in range(fold_radius.shape[1]):
                    col = fold_radius[:, j]
                    ext = np.concatenate([col[-pad:], col, col[:pad]])
                    rs[:, j] = sg.savgol_filter(ext, w, 3)[pad:-pad]
                fold_radius = rs
                th2 = np.linspace(-np.pi, np.pi, args.n_points + 1)[:-1]
                fold_pts = np.stack([
                    np.stack([fold_centers[k, 0] + fold_radius[k] * np.cos(th2),
                              fold_centers[k, 1] + fold_radius[k] * np.sin(th2)],
                             axis=-1) for k in range(n_cyc)])
            fr_mean = fold_radius.mean(axis=1)
            n_per = [len(box_of_t.get(k, [])) for k in range(n_cyc)]
            fr_turns = np.sign(np.diff(fr_mean)); fr_turns = fr_turns[fr_turns != 0]
            print(f"      每相位箱 {min(n_per)}–{max(n_per)} 帧; "
                  f"折叠后平均半径 {fr_mean.min():.1f}–{fr_mean.max():.1f} px "
                  f"(调制 {100*(fr_mean.max()-fr_mean.min())/fr_mean.mean():.2f}%, "
                  f"转折 {int(np.sum(fr_turns[1:] != fr_turns[:-1]))} 次)")

    # 半径调制(平滑前)
    r_raw = np.hypot(pts_arr[:, :, 0] - centers_arr[:, 0, None],
                     pts_arr[:, :, 1] - centers_arr[:, 1, None])
    r_raw_mean = r_raw.mean(axis=1)
    rough_raw = np.abs(np.diff(r_raw_mean, 2)).mean() / r_raw_mean.std()

    # ---- 2D 交付物: 弧长等距点 + 循环对齐 + 时间维平滑
    # 弧长参数化不做角度投影, 形状保真(最远点保留 98%, 极坐标仅 76%),
    # 但采样起点各帧不同, 必须先循环对齐才能做时间维平滑。
    print("      弧长等距重采样 + 循环对齐 …")
    pts_arc = np.stack([smooth_contour_arclen(c, n_points=args.n_points)[0]
                        for c in cnts_list])
    pts_arc = align_cycle(pts_arc)
    d_unalign = np.mean([np.hypot(*(pts_arc[k] - pts_arc[k - 1]).T).mean()
                         for k in range(1, len(pts_arc))])
    if (args.temporal_window and args.temporal_window >= 3) or \
       (args.temporal_med and args.temporal_med >= 3):
        pts_2d = smooth_cycle_temporal(pts_arc,
                                       window=args.temporal_window,
                                       med=args.temporal_med)
    else:
        pts_2d = pts_arc
    print(f"      对齐后相邻帧同名点平均距离 {d_unalign:.1f} px")

    # ---- 三维用: 弧长点 -> r(θ) -> r(θ) 空间时间平滑
    # 必须在 r(θ) 空间平滑: 角度保证帧间点对应, 直接在弧长坐标做时间平均
    # 会把不同部位混在一起(实测面积调制从 15% 虚增到 28%)。
    r_arc = radial_from_points(pts_arc, centers_arr, n_theta=args.n_points)
    if (args.temporal_window and args.temporal_window >= 3) or \
       (args.temporal_med and args.temporal_med >= 3):
        r_s = temporal_smooth_radial(r_arc,
                                     window=args.temporal_window,
                                     med=args.temporal_med)
    else:
        r_s = r_arc
    r_mean = r_s.mean(axis=1)
    rough_sm = (np.abs(np.diff(r_mean, 2)).mean() / r_mean.std()
                if len(r_mean) > 2 else 0.0)
    area_2d = np.array([0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1))
                                  - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
                        for p in pts_2d])
    print(f"      时间维平滑 (中值 {args.temporal_med} + S-G 窗 "
          f"{args.temporal_window}): 粗糙度 {rough_raw:.3f} -> {rough_sm:.3f}")
    print(f"      平均半径 {r_mean.min():.1f}–{r_mean.max():.1f} px "
          f"(调制 {100*(r_mean.max()-r_mean.min())/r_mean.mean():.2f}%)")
    print(f"      轮廓面积 {area_2d.min():.0f}–{area_2d.max():.0f} px² "
          f"(调制 {100*(area_2d.max()-area_2d.min())/area_2d.mean():.2f}%, "
          f"mask 基准 {100*(np.ptp(masks_arr.sum(axis=(1,2)))/masks_arr.sum(axis=(1,2)).mean()):.2f}%)")

    # ---------------- 保存
    print("[5/6] 保存周期数据 …")
    np.savez_compressed(os.path.join(args.out, "smoothed_cycle.npz"),
                        pts=pts_2d, centers=centers_arr,
                        t_cyc=t_used, f0=f0, f1=f1, fps=fps,
                        radius=r_s, rough_raw=rough_raw, rough_smoothed=rough_sm,
                        area_2d=area_2d)
    np.savez_compressed(os.path.join(args.out, "masks_cycle.npz"),
                        masks=masks_arr, t_cyc=t_used, f0=f0, f1=f1, fps=fps)
    if fold_pts is not None:
        np.savez_compressed(os.path.join(args.out, "phase_folded.npz"),
                            pts=fold_pts, centers=fold_centers,
                            radius=fold_radius, masks=fold_masks,
                            period_frames=period_frames, bpm=bpm, fps=fps,
                            anchors=np.asarray(anchors))

    # 收缩相 / 舒张相 两个极端帧的叠加图
    i_min, i_max = int(np.argmin(r_mean)), int(np.argmax(r_mean))
    for k, tag in ((i_min, "收缩相"), (i_max, "舒张相")):
        t = int(t_used[k])
        for tt, g in iter_frames(args.video, [t]):
            img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(img, [pts_2d[k].astype(np.int32)], -1, (0, 200, 0), 2)
        cv2.putText(img, f"frame {t} ({tag}, r={r_mean[k]:.1f}px)",
                    (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        cv2.imwrite(os.path.join(args.out, f"overlay_t{t:04d}.png"), img)

    # ---------------- 绘图
    print("[6/6] 绘制面积信号与周期检测图 …")
    fig, axes = plt.subplots(3, 1, figsize=(11, 9))
    ts = np.asarray(idx) / fps
    axes[0].plot(ts, areas, "k-", lw=0.8, label="细胞投影面积")
    axes[0].plot(ts[pk], areas[pk], "r*", ms=10, label="收缩峰")
    axes[0].axvspan(f0 / fps, f1 / fps, color="orange", alpha=0.3,
                    label="选取的完整周期")
    axes[0].set_ylabel("面积 / px²"); axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)
    axes[0].set_title(f"投影面积信号: {len(pk)} 个收缩峰, 周期 {period_frames/fps:.3f} s "
                      f"= {bpm:.1f} BPM")

    y = sg.detrend(areas)
    f_s, P_s = sg.welch(y, fs=fs, nperseg=min(len(y), 1024))
    bm = (f_s >= 0.2) & (f_s <= 5.0)
    axes[1].plot(f_s[bm] * 60, P_s[bm], "b-")
    axes[1].axvline(bpm, color="r", ls="--", label=f"{bpm:.1f} BPM")
    axes[1].set_xlim(0, 180); axes[1].set_xlabel("搏动频率 / BPM")
    axes[1].set_ylabel("功率谱"); axes[1].legend(); axes[1].grid(alpha=0.3)

    lag_lo, lag_hi = int(fs / 5.0), min(int(fs / 0.2), len(det["ac"]) - 1)
    axes[2].plot(np.arange(lag_lo, lag_hi) / fs, det["ac"][lag_lo:lag_hi], "g-")
    axes[2].axvline(det["lag"] / fs, color="r", ls="--",
                    label=f"自相关 {det['bpm_ac']:.1f} BPM")
    axes[2].set_xlabel("滞后 / s"); axes[2].set_ylabel("自相关")
    axes[2].legend(); axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "area_signal.png"), dpi=150)
    plt.close(fig)

    info = dict(video=os.path.basename(args.video), T=int(T), fps=float(fps),
                size=[int(W), int(H)], polarity=polarity, step=int(args.step),
                n_peaks=int(len(pk)),
                period_frames=float(period_frames),
                period_sec=float(period_frames / fps),
                bpm=float(bpm),
                bpm_ac=float(det["bpm_ac"]), bpm_psd=float(det["bpm_psd"]),
                bpm_pk=float(det["bpm_pk"]),
                f_dominant_hz=float(det["f_psd"]),
                freq_resolution_bpm=float(60 * fps / T),
                n_cycles_available=float(n_cycles),
                cycle_frames=[int(f0), int(f1)],
                n_cycle_frames=int(len(pts_list)), n_points=int(args.n_points),
                area_min=float(areas.min()), area_max=float(areas.max()),
                area_modulation=float((areas.max() - areas.min()) / areas.mean()),
                radius_mean_min=float(r_mean.min()),
                radius_mean_max=float(r_mean.max()),
                radius_modulation=float((r_mean.max() - r_mean.min()) / r_mean.mean()))
    with open(os.path.join(args.out, "cycle_info.json"), "w",
              encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    # ---------------- 生物学/自洽性检查
    # 目的不是"调参调到通过", 而是让失败明显暴露: 分割跑偏时整条流程也能
    # 正常退出并生成文件, 只能靠这些量化的检查把它拦下来。
    print("\n[bio] 周期与波形检查 …")
    bchk = bio.checks_cycle(info)
    if fold_radius is not None:
        bchk += bio.checks_fold(fold_radius, anchors)
    for c in bchk:
        tag = {"ok": "  正常", "warn": "  警告", "error": "  错误",
               "info": "  说明"}[c["level"]]
        print(f"{tag} [{c['item']}] {c['detail']}")
    n_err, n_warn, verdict = bio.summarize(bchk)
    print(f"      检查结论: {verdict}")

    with open(os.path.join(args.out, "bio_check.json"), "w",
              encoding="utf-8") as f:
        json.dump({"verdict": verdict, "n_error": n_err, "n_warn": n_warn,
                   "checks": bchk}, f, ensure_ascii=False, indent=2)

    print(f"\n完成。搏动频率 {bpm:.2f} BPM, 周期 {period_frames/fps:.3f} s, "
          f"面积调制 {100*info['area_modulation']:.1f}%, "
          f"半径调制 {100*info['radius_modulation']:.1f}%")
    print("输出目录:", os.path.abspath(args.out))
    if n_err:
        print(f"\n!! 有 {n_err} 项检查未通过, 这份轮廓不宜用于建模。"
              f"详见 {os.path.join(args.out, 'bio_check.json')}")
        sys.exit(2)


if __name__ == "__main__":
    main()
