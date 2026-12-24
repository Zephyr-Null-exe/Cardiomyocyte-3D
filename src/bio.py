# -*- coding: utf-8 -*-
"""
bio.py — 生物学常数与合理性检查

两件事:
  1. 提供文献厚度值, 供 02_build_3d.py 计算模型高度(替代原来的 0.18×长轴 经验比)。
  2. 提供一套"生物合理性 + 自洽性"检查, 供 07_bio_check.py 与 02 调用。

文献来源(唯一):
  Rupert CE, Chang HH, Coulombe KLK. Hypertrophy Changes 3D Shape of
  hiPSC-Cardiomyocytes: Implications for Cellular Maturation in Regenerative
  Medicine. Cell Mol Bioeng. 2017;10(1):54-62. doi:10.1007/s12195-016-0462-7
  共聚焦 z-stack (0.43 µm 光学切片) 实测, 贴壁单细胞:
    对照 hiPSC-CM : 高度 11.41 ± 0.45 µm, 面积 1148 ± 149 µm²,
                    肌丝体积 5673 ± 651 µm³
    PE 刺激       : 高度  9.49 ± 0.42 µm, 面积 1950 ± 802 µm²
    老化 12 个月  : 高度  6.35 ± 0.26 µm, 面积 5139 ± 421 µm²,
                    肌丝体积 12962 ± 1050 µm³
    新生大鼠 NRVM : 高度  8.23 ± 0.22 µm (对照), 8.58 ± 0.19 µm (PE)

  注意: 该文献测的是单细胞"肌丝体积", 不是整个胞质体积, 所以 5673 µm³ 是
  一个偏保守的下界。用它做参照时, 实测值略高是正常的。

像素标定没有来自数据集(视频无元数据), 只能从形态学反推, 见 calibrate_um_per_px()。
"""

import math

# ---------------------------------------------------------------- 文献常数
BIO = {
    "height_um": {
        "control": 11.41,   # hiPSC-CM 对照
        "pe": 9.49,
        "aged": 6.35,
        "nrvm": 8.23,
    },
    "height_sem_um": {"control": 0.45, "pe": 0.42, "aged": 0.26, "nrvm": 0.22},
    "area_um2": {"control": 1148.0, "pe": 1950.0, "aged": 5139.0},
    "volume_um3": {"control": 5673.0, "aged": 12962.0},
    # 自发搏动频率的生理区间。hiPSC-CM 单层自发跳动常见 30–60 BPM,
    # 放宽到 20–90 只用来挡"数量级错了"的失败(如 300 BPM)。
    "bpm_range": (20.0, 90.0),
    # 收缩期面积/体积应变。文献报道 iPSC-CM 单层约 5–15%。
    "strain_pct": (3.0, 20.0),
    # 细胞核直径, 用于像素标定的其中一路。
    "nucleus_diam_um": (10.0, 20.0),
}

# 本课题实测的核尺寸与每细胞投影面积(见 report/课程报告.md 第 2 节)。
NUCLEUS_DIAM_PX = 21.5          # 24 个核的等效直径中位数
CELL_AREA_PX2 = 37059.0 / 24.0  # 簇面积 ÷ 核数 ≈ 1544 px²


def calibrate_um_per_px(nucleus_px=NUCLEUS_DIAM_PX, cell_area_px2=CELL_AREA_PX2):
    """
    双路标定像素物理尺寸, 返回 (s_nucleus, s_area, s_used)。

    路一(核径): 文献核径取区间中点 15 µm / 实测 21.5 px。
    路二(面积): 每细胞投影面积与文献对照 hiPSC-CM 的 1148 µm² 对齐,
                因面积是二维量, 长度换算取平方根。

    两路给 0.70 与 0.86, 取几何平均 0.78 µm/px。两者一致说明标定可信;
    若相差超过 1.6 倍, 说明视野里的对象与文献细胞不是同一尺度, 应报警。
    """
    lo, hi = BIO["nucleus_diam_um"]
    s_nucleus = 0.5 * (lo + hi) / float(nucleus_px)
    s_area = math.sqrt(BIO["area_um2"]["control"] / float(cell_area_px2))
    s_used = math.sqrt(s_nucleus * s_area)
    return s_nucleus, s_area, s_used


# ---------------------------------------------------------------- 检查工具
def _mk(level, item, detail):
    return {"level": level, "item": item, "detail": detail}


def checks_cycle(info, bpm_range=None):
    """
    周期/频率层面的检查。输入是 01 步产出的 cycle_info.json(dict)。
    返回 list[dict], level ∈ {ok, warn, error}。
    """
    out = []
    lo, hi = bpm_range or BIO["bpm_range"]
    df = float(info.get("freq_resolution_bpm") or 0.0)

    bpm = float(info.get("bpm") or 0.0)
    if not (lo <= bpm <= hi):
        out.append(_mk("error", "搏动频率生理区间",
                       f"{bpm:.2f} BPM 落在 [{lo:.0f}, {hi:.0f}] 之外, "
                       f"极可能是周期检测失败(噪声被当成搏动)"))
    else:
        out.append(_mk("ok", "搏动频率生理区间",
                       f"{bpm:.2f} BPM 在 [{lo:.0f}, {hi:.0f}] 内"))

    # 三法交叉验证: 自相关 / PSD / 峰间隔
    trio = {k: info.get(k) for k in ("bpm_ac", "bpm_psd", "bpm_pk")}
    trio = {k: float(v) for k, v in trio.items() if v is not None}
    if len(trio) >= 2:
        spread = max(trio.values()) - min(trio.values())
        tol = 2.0 * df if df > 0 else 0.15 * max(trio.values())
        txt = " / ".join(f"{k[4:]}={v:.2f}" for k, v in trio.items())
        if spread > tol:
            out.append(_mk("error", "三法频率一致",
                           f"{txt} BPM, 极差 {spread:.2f} 超过容差 {tol:.2f} "
                           f"(2×频率分辨率 {df:.2f})。说明面积信号里没有干净的"
                           f"单频成分, 各方法各自锁到了不同噪声"))
        else:
            out.append(_mk("ok", "三法频率一致",
                           f"{txt} BPM, 极差 {spread:.2f} ≤ 容差 {tol:.2f}"))

    # 周期帧数: 40 个相位箱至少要每箱 1 帧, 少于 20 帧则箱内无法平均
    pf = float(info.get("period_frames") or 0.0)
    if pf < 20:
        out.append(_mk("error", "周期帧数够建相位",
                       f"周期 {pf:.0f} 帧, 不足以支撑 40 个相位箱"))
    else:
        out.append(_mk("ok", "周期帧数够建相位", f"周期 {pf:.0f} 帧"))

    # 可用的完整周期数: 相位折叠要跨周期平均, 少于 2 个周期就没有平均效果
    nc = float(info.get("n_cycles_available") or 0.0)
    if nc < 2:
        out.append(_mk("warn", "可用周期数",
                       f"全片仅 {nc:.2f} 个周期, 相位折叠失去跨周期平均的意义"))
    else:
        out.append(_mk("ok", "可用周期数", f"{nc:.2f} 个周期"))

    # 面积调制: 过低说明分割没抓到形变, 过高说明分割被别的东西主导
    am = float(info.get("area_modulation") or 0.0) * 100.0
    if am < 2.0:
        out.append(_mk("warn", "面积调制",
                       f"{am:.2f}% 偏低, 可能分割边界过于僵硬, 形变被抹掉"))
    elif am > 35.0:
        out.append(_mk("warn", "面积调制",
                       f"{am:.2f}% 偏高(对照素材约 20%), 分割可能被伪足伸缩"
                       f"或视野漂移主导, 而非整体收缩"))
    else:
        out.append(_mk("ok", "面积调制", f"{am:.2f}%"))

    rm = float(info.get("radius_modulation") or 0.0) * 100.0
    if rm < 1.0:
        out.append(_mk("warn", "半径调制", f"{rm:.2f}% 偏低, 轮廓几乎不动"))
    elif rm > 25.0:
        out.append(_mk("warn", "半径调制", f"{rm:.2f}% 偏高"))
    else:
        out.append(_mk("ok", "半径调制", f"{rm:.2f}%"))

    # 峰个数: 少于 3 个就无法做峰锚定折叠
    npk = int(info.get("n_peaks") or 0)
    if npk < 3:
        out.append(_mk("warn", "收缩峰个数",
                       f"仅 {npk} 个峰, 峰锚定折叠退化为单一窗口"))
    else:
        out.append(_mk("ok", "收缩峰个数", f"{npk} 个"))
    return out


def checks_fold(radius, anchors=None):
    """
    折叠后波形检查: 一个心动周期应只有一次收缩-舒张, 即平均半径沿相位
    轴只应有 1 个极大和 1 个极小(转折不超过 6 次)。转折过多说明折叠没压住噪声。
    """
    import numpy as np
    out = []
    r = np.asarray(radius, float)
    if r.ndim != 2 or r.shape[0] < 8:
        return [_mk("warn", "折叠波形", "折叠半径形状异常, 跳过波形检查")]

    r_mean = r.mean(axis=1)
    d = np.sign(np.diff(r_mean))
    d = d[d != 0]
    turns = int(np.sum(d[1:] != d[:-1]))
    if turns <= 2:
        out.append(_mk("ok", "折叠波形单相",
                       f"平均半径转折 {turns} 次, 单峰单谷"))
    elif turns <= 6:
        out.append(_mk("ok", "折叠波形单相",
                       f"平均半径转折 {turns} 次, 可接受(有轻微肩部)"))
    else:
        out.append(_mk("warn", "折叠波形单相",
                       f"平均半径转折 {turns} 次, 明显多于一个心动周期应有的"
                       f"2 次, 折叠没把噪声压住"))

    mod = 100.0 * (r_mean.max() - r_mean.min()) / r_mean.mean()
    out.append(_mk("ok", "折叠后半径调制", f"{mod:.2f}%"))

    # 相邻相位帧的轮廓差: 折叠后应当平滑, 相邻相位半径差过大说明箱内中位数
    # 没起到作用
    step = np.abs(np.diff(r, axis=0)).mean()
    if step > 3.0:
        out.append(_mk("warn", "折叠后相位连续性",
                       f"相邻相位平均半径差 {step:.2f} px, 偏大, 波形可能有跳变"))
    else:
        out.append(_mk("ok", "折叠后相位连续性",
                       f"相邻相位平均半径差 {step:.2f} px"))

    if anchors is not None:
        n = len(np.asarray(anchors).ravel())
        if n < 3:
            out.append(_mk("warn", "折叠锚点", f"仅 {n} 个锚点"))
        else:
            out.append(_mk("ok", "折叠锚点", f"{n} 个收缩峰锚定"))
    return out


def checks_geometry(vol_px3, area_px2, h_px, major_px, um_per_px,
                    n_cells=24, shape="", proj_area_px2=None):
    """
    几何/生物学检查。输入是 02 步的产物(单位为像素), 换算到 µm 后与文献比。

    proj_area_px2: 轮廓投影面积(逐相位)。不给时用网格表面积/2 近似 —— 只在
    非常扁的形状下才成立, 所以调用方应尽量传真实投影面积。
    """
    import numpy as np
    out = []
    vol = np.asarray(vol_px3, float)
    area = np.asarray(area_px2, float)
    k = um_per_px ** 3

    major_um = major_px * um_per_px
    h_um = h_px * um_per_px
    aspect = h_um / major_um

    out.append(_mk("ok", "模型高度",
                   f"h = {h_um:.2f} µm ({h_px:.1f} px @ {um_per_px:.3f} µm/px), "
                   f"长轴 {major_um:.1f} µm, 高/长轴 = {aspect:.3f}"))

    # 厚度不该超过细胞铺展直径的一半, 否则模型像个球而不是贴在皿上的细胞
    if aspect > 0.5:
        out.append(_mk("error", "高径比",
                       f"高/长轴 = {aspect:.2f} > 0.5, 形状已不像贴壁细胞"))
    elif aspect > 0.25:
        out.append(_mk("warn", "高径比",
                       f"高/长轴 = {aspect:.2f} 偏厚, 文献单细胞约 0.30 但那是"
                       f"孤立圆缩细胞; 细胞簇铺展后应更扁"))
    else:
        out.append(_mk("ok", "高径比", f"{aspect:.2f}, 与贴壁铺展形态相符"))

    # 体积与"表面积×高度"的比值: 用形状自身的解析值核对, 判断网格是否
    # 按 thickness_profile 正确地闭合。
    #   stretch   顶面几乎平, V ≈ 0.85·A_proj·h
    #   dome      φ=√(1-u²), V = (2/3)·A_proj·h
    #   ellipsoid 上下对称,  V = (4/3)·A_proj·h
    # 而网格表面积 ≈ 2·A_proj(顶面 + 底面), 所以期望比值为上面各值的一半。
    expect = {"stretch": 0.425, "dome": 0.333, "ellipsoid": 0.667}.get(shape)
    mean_vol = float(vol.mean())
    mean_area = float(area.mean())
    ratio = mean_vol / (mean_area * h_px + 1e-9)
    if expect is None:
        out.append(_mk("info", "体积/表面积×高度", f"{ratio:.3f}"))
    elif abs(ratio - expect) / expect > 0.15:
        out.append(_mk("error", "体积/表面积×高度",
                       f"{ratio:.3f}, 与 {shape} 的解析期望 {expect:.3f} 相差 "
                       f"{100*abs(ratio-expect)/expect:.0f}%。网格体积与厚度剖面"
                       f"不自洽, 检查顶点高度是否按 φ(u) 正确赋值"))
    else:
        out.append(_mk("ok", "体积/表面积×高度",
                       f"{ratio:.3f}, 与 {shape} 解析期望 {expect:.3f} 相符"))

    # 投影面积自洽: 网格体积应当等于 ∫ φ(u) 与投影面积的某种组合,
    # 更直接的检查是体积与投影面积的相关性 —— 体积由 r(θ)² 决定,
    # 投影面积也由 r(θ)² 决定, 两者必须高度相关。
    if proj_area_px2 is not None:
        pa = np.asarray(proj_area_px2, float)
        if pa.size == vol.size and pa.std() > 1e-9 and vol.std() > 1e-9:
            c = float(np.corrcoef(pa, vol)[0, 1])
            if c < 0.98:
                out.append(_mk("warn", "体积与投影面积相关",
                               f"相关系数 {c:.4f} < 0.98, 体积不是单纯由轮廓"
                               f"面积驱动, 网格可能有问题"))
            else:
                out.append(_mk("ok", "体积与投影面积相关", f"r = {c:.5f}"))

    # 每细胞体积 vs 文献肌丝体积 5673 µm³ (下界)
    per_cell = mean_vol * k / float(n_cells)
    ref = BIO["volume_um3"]["control"]
    r = per_cell / ref
    if r > 4.0:
        out.append(_mk("error", "每细胞体积",
                       f"{per_cell:.0f} µm³/细胞, 是文献肌丝体积 {ref:.0f} µm³ "
                       f"的 {r:.1f} 倍, 厚度假设明显过大"))
    elif r > 2.0:
        out.append(_mk("warn", "每细胞体积",
                       f"{per_cell:.0f} µm³/细胞 = 文献 {ref:.0f} µm³ 的 "
                       f"{r:.1f} 倍, 偏大(椭球把体积加倍了)"))
    else:
        out.append(_mk("ok", "每细胞体积",
                       f"{per_cell:.0f} µm³/细胞, 为文献肌丝体积 {ref:.0f} µm³ "
                       f"的 {r:.2f} 倍"))

    # 收缩应变
    strain = 100.0 * (1.0 - vol.min() / vol.max())
    lo, hi = BIO["strain_pct"]
    if not (lo <= strain <= hi):
        out.append(_mk("warn", "收缩应变",
                       f"{strain:.2f}% 落在文献 {lo:.0f}–{hi:.0f}% 之外"))
    else:
        out.append(_mk("ok", "收缩应变", f"{strain:.2f}% 在 {lo:.0f}–{hi:.0f}% 内"))

    # 单峰单谷
    try:
        from scipy.signal import find_peaks
        v = vol
        p, _ = find_peaks(v, prominence=0.05 * (v.max() - v.min()))
        t, _ = find_peaks(-v, prominence=0.05 * (v.max() - v.min()))
        if len(p) != 1 or len(t) != 1:
            out.append(_mk("warn", "体积曲线单峰单谷",
                           f"极大 {len(p)} 个、极小 {len(t)} 个, 一个心动周期"
                           f"应各 1 个"))
        else:
            out.append(_mk("ok", "体积曲线单峰单谷",
                           f"极大 k={int(p[0])}, 极小 k={int(t[0])}"))
    except ImportError:
        pass

    if shape == "ellipsoid":
        out.append(_mk("info", "椭球假设的物理性",
                       "全椭球把一半体积放在 z<0(培养皿内部), 只能当作"
                       "'若细胞悬浮时的形状'来读, 不能当作贴壁形态"))
    return out


def summarize(checks):
    """返回 (n_error, n_warn, verdict_text)。"""
    ne = sum(1 for c in checks if c["level"] == "error")
    nw = sum(1 for c in checks if c["level"] == "warn")
    if ne:
        v = f"不通过：{ne} 项错误、{nw} 项警告"
    elif nw:
        v = f"有条件通过：{nw} 项警告"
    else:
        v = "通过：全部检查正常"
    return ne, nw, v
