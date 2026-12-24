# -*- coding: utf-8 -*-
"""
02_build_3d.py — 实践要求②
由二维轮廓 + 厚度假设生成三维示意网格, 支持三种假设:

  stretch   等厚拉伸: 顶面 z=h·φ(u), φ 内部为 1、边缘余弦收拢; 底面贴培养皿 z=0
  dome      贴壁圆顶: 顶面 z=h·√(1-u²); 底面 z=0
  ellipsoid 全椭球  : 顶面 z=+h·√(1-u²), 底面 z=-h·√(1-u²)

其中 u = ρ/r(θ) 为轮廓内归一化半径, r(θ) 为平滑轮廓的径向剖面。

厚度 h 的来源(2026-12 起):
  默认取文献实测值 —— Rupert CE et al. Cell Mol Bioeng 2017;10(1):54-62,
  共聚焦 z-stack 测得贴壁 hiPSC-CM 对照高度 11.41 ± 0.45 µm。
  像素标定由形态学双路反推(核径 + 每细胞投影面积), 见 bio.calibrate_um_per_px()。
  旧的"h = 0.18 × 长轴"经验比仍保留为 --height-ratio 备用, 但不再是默认路径。

网格构造(结构化极坐标网格, 天然封闭流形):
  顶点 = 极点(1 个) + 顶面各环(n_r 环 × n_theta) + 底面极点 + 底面内环;
  底面最外环直接复用顶面最外环的顶点索引, 因此顶/底在轮廓边缘处缝合,
  不存在开口边, 可直接用 vtkMassProperties 求体积。

输出 (output/meshes/):
  mesh_{shape}_frame{k:03d}.vtk    周期内各帧 3D 网格 (pyvista 可交互打开)
  points_{shape}.npz               各帧顶点 + 周期元信息 (动画用)
  volumes_{shape}.npz              体积 / 表面积随相位的演化
  volume_curve_{shape}.png         体积演化曲线
"""
import argparse
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):   # Windows 控制台编码适配
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import radial_profile
import bio as BIOLIB

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def thickness_profile(u, shape):
    """归一化半径 u∈[0,1] -> 归一化高度剖面 φ(u)∈[0,1]。"""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    if shape in ("ellipsoid", "dome"):
        return np.sqrt(np.maximum(1.0 - u ** 2, 0.0))
    if shape == "stretch":
        phi = np.ones_like(u)
        edge = u > 0.8
        phi[edge] = 0.5 * (1.0 + np.cos(np.pi * (u[edge] - 0.8) / 0.2))
        return phi
    raise ValueError(f"未知形状: {shape}")


def build_mesh(mask, center, shape, n_theta=144, n_r=16, height_ratio=0.18,
               radius=None, height=None):
    """
    由 mask 生成封闭的 pyvista.PolyData。
    radius 给定时(长度 n_theta 的 r(θ))直接使用, 否则由 mask 的径向剖面计算。
    传入 01 步骤时间维平滑后的 r(θ) 可避免逐帧分割抖动进入三维模型。
    height 给定时直接作为厚度(整个周期取同一值, 避免逐帧极值统计的抖动)。
    返回 (mesh, h)。
    """
    if radius is None:
        theta, r = radial_profile(mask, center, n_theta=n_theta)
    else:
        r = np.asarray(radius, float)
        if len(r) != n_theta:
            raise ValueError(f"radius 长度 {len(r)} != n_theta {n_theta}")
        theta = np.linspace(-np.pi, np.pi, n_theta + 1)[:-1]
    r = np.maximum(r, 2.0)                       # 防止除零
    # 厚度 h 由整周期的"典型"形状决定, 而不是逐帧的 r.max()。
    # 逐帧 r.max() 是极值统计量, 受单个像素级凸起支配(实测调制 16%,
    # 而真实半径信号只有 5%), 会让体积曲线叠加一层与搏动无关的锯齿。
    # 传 height 参数时直接使用(调用方按整周期统一取值)。
    if height is not None:
        h = float(height)
    else:
        major = 2.0 * float(np.percentile(r, 99))
        h = height_ratio * major

    u_rings = np.linspace(1.0 / n_r, 1.0, n_r)   # 由内到外, 最后一环 u=1 为轮廓边缘
    ct, st = np.cos(theta), np.sin(theta)

    # ---------------- 顶面顶点: 0 = 极点, 之后逐环
    top_xy = [np.array([center[0], center[1]], dtype=float)]
    top_ring = []                                # top_ring[iu] = 第 iu 环的顶点索引
    for iu, u in enumerate(u_rings, start=1):
        base = len(top_xy)
        xs = center[0] + u * r * ct
        ys = center[1] + u * r * st
        top_xy.extend(np.column_stack([xs, ys]))
        top_ring.append(list(range(base, base + n_theta)))
    top_xy = np.asarray(top_xy)
    n_top = len(top_xy)

    u_of_top = np.zeros(n_top)
    for iu, u in enumerate(u_rings, start=1):
        u_of_top[top_ring[iu - 1]] = u
    phi_top = thickness_profile(u_of_top, shape)
    top = np.column_stack([top_xy, h * phi_top])

    # ---------------- 底面顶点: 极点 + 内环(u<1); 最外环复用顶面最外环
    bot_xy = [np.array([center[0], center[1]], dtype=float)]
    bot_ring = []
    for iu, u in enumerate(u_rings[:-1], start=1):
        base = len(bot_xy)
        xs = center[0] + u * r * ct
        ys = center[1] + u * r * st
        bot_xy.extend(np.column_stack([xs, ys]))
        bot_ring.append([n_top + i for i in range(base, base + n_theta)])
    bot_xy = np.asarray(bot_xy)
    n_bot = len(bot_xy)

    u_of_bot = np.zeros(n_bot)
    for iu, u in enumerate(u_rings[:-1], start=1):
        bot_ring[iu - 1] = bot_ring[iu - 1]      # 索引已带 n_top 偏移
        u_of_bot[[i - n_top for i in bot_ring[iu - 1]]] = u
    phi_bot = thickness_profile(u_of_bot, shape)
    if shape == "ellipsoid":
        z_bot = -h * phi_bot
    else:
        z_bot = np.zeros(n_bot)                  # 贴壁: 底面为培养皿平面
    bot = np.column_stack([bot_xy, z_bot])

    pts = np.vstack([top, bot])
    rim = np.asarray(top_ring[-1])               # 顶/底共用的边缘环

    faces = []

    def tri(a, b, c):
        faces.append((3, int(a), int(b), int(c)))

    def quad(a, b, c, d):
        faces.append((4, int(a), int(b), int(c), int(d)))

    # ---------------- 顶面
    r1 = top_ring[0]
    for j in range(n_theta):
        j1 = (j + 1) % n_theta
        tri(0, r1[j], r1[j1])                    # 极点扇
    for iu in range(n_r - 1):                    # 环间四边形 -> 两个三角形
        inner, outer = top_ring[iu], top_ring[iu + 1]
        for j in range(n_theta):
            j1 = (j + 1) % n_theta
            tri(inner[j], outer[j], outer[j1])
            tri(inner[j], outer[j1], inner[j1])

    # ---------------- 底面(绕序相反); 最外环复用 rim
    b1 = bot_ring[0]
    for j in range(n_theta):
        j1 = (j + 1) % n_theta
        tri(n_top, b1[j1], b1[j])                # 极点扇(反向)
    for iu in range(len(bot_ring) - 1):
        inner, outer = bot_ring[iu], bot_ring[iu + 1]
        for j in range(n_theta):
            j1 = (j + 1) % n_theta
            tri(inner[j], outer[j1], outer[j])
            tri(inner[j], inner[j1], outer[j1])
    # 底面最外环与顶面 rim 缝合
    last = bot_ring[-1]
    for j in range(n_theta):
        j1 = (j + 1) % n_theta
        tri(last[j], rim[j1], rim[j])            # 反向
        tri(last[j], last[j1], rim[j1])

    faces = np.asarray(faces, dtype=np.int64)
    mesh = pv.PolyData(pts, faces.ravel())
    mesh = mesh.clean(tolerance=0.0)             # 只合并完全重合的点
    return mesh, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="ellipsoid",
                    choices=["stretch", "dome", "ellipsoid"])
    ap.add_argument("--masks", default="output/contours/masks_cycle.npz")
    ap.add_argument("--contours", default="output/contours/phase_folded.npz",
                    help="平滑后的轮廓(优先用于构造网格)。默认用 01 步骤"
                         "相位折叠得到的跨周期平均波形, 噪声比单周期低 ~5 倍")
    ap.add_argument("--out", default="output/meshes")
    ap.add_argument("--height-ratio", type=float, default=0.18,
                    help="厚度与长轴之比(旧的经验假设, 仅在 --height-from ratio 时生效)")
    ap.add_argument("--height-from", default="literature",
                    choices=["literature", "ratio"],
                    help="厚度来源: literature=文献实测高度(默认), "
                         "ratio=旧的 0.18×长轴 经验比")
    ap.add_argument("--height-um", type=float, default=None,
                    help="直接指定细胞高度(µm), 覆盖 --height-from")
    ap.add_argument("--um-per-px", type=float, default=None,
                    help="像素物理尺寸(µm/px), 不给则由形态学双路反推")
    ap.add_argument("--n-cells", type=int, default=24,
                    help="分割对象内的细胞核数(用于体积换算与生物检查)")
    ap.add_argument("--n-theta", type=int, default=144)
    ap.add_argument("--n-r", type=int, default=16)
    ap.add_argument("--no-smoothing", action="store_true",
                    help="不使用平滑轮廓, 直接从 mask 取径向剖面")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    data = np.load(args.masks)
    masks, t_cyc, f0, f1 = data["masks"], data["t_cyc"], data["f0"], data["f1"]
    fps = float(data["fps"])
    N = len(masks)
    print(f"[1/3] 形状假设: {args.shape}, 周期帧数 {N} (原帧 {f0}-{f1})")

    # 优先使用 01 步骤时间维平滑后的 r(θ): 逐帧分割边界抖动(1-2 px)与搏动
    # 形变(约 8 px)同数量级, 直接用 raw mask 会让体积曲线出现锯齿。
    radius_all = None
    centers_all = None
    if not args.no_smoothing and os.path.exists(args.contours):
        c = np.load(args.contours)
        if "radius" in c.files:
            radius_all = c["radius"]
            # r(θ) 是在折叠质心上测得的, 网格必须用同一质心, 否则模型会整体
            # 偏移(实测单帧最大 25.8 px), 且逐帧 mask 质心抖动(std 4.4 px)会被
            # 注入动画造成横向晃动。优先使用轮廓文件自带的质心。
            if "centers" in c.files and len(c["centers"]) == len(radius_all):
                centers_all = c["centers"]
            src = os.path.basename(args.contours)
            if "rough_raw" in c.files and "rough_smoothed" in c.files:
                print(f"      使用平滑轮廓 r(θ) [{src}]: {radius_all.shape} "
                      f"(粗糙度 {c['rough_raw']:.3f} -> {c['rough_smoothed']:.3f})")
            else:
                print(f"      使用相位折叠轮廓 r(θ) [{src}]: "
                      f"{radius_all.shape} (跨周期平均, 单相收缩)")
            if len(radius_all) != N:
                print(f"      警告: 轮廓帧数 {len(radius_all)} != mask 帧数 {N}, "
                      f"退回 raw mask")
                radius_all = None
    if radius_all is not None and radius_all.shape[1] != args.n_theta:
        print(f"      重采样 r(θ): {radius_all.shape[1]} -> {args.n_theta}")
        th_new = np.linspace(-np.pi, np.pi, args.n_theta + 1)[:-1]
        th_old = np.linspace(-np.pi, np.pi, radius_all.shape[1] + 1)[:-1]
        radius_all = np.stack([np.interp(th_new, th_old, rk, period=2 * np.pi)
                               for rk in radius_all])
    if radius_all is None:
        print("      使用 raw mask 径向剖面(未平滑)")

    print("[2/3] 生成各帧网格并计算体积/表面积 …")
    # 长轴长度(px): 用周期内"典型"轮廓(逐角点中位数)的 99 百分位半径,
    # 避免逐帧 r.max() 的极值抖动污染统计。
    if radius_all is not None:
        r_typ = np.percentile(radius_all, 99, axis=0)
        major_px = 2.0 * float(r_typ.max())
    else:
        major_px = None

    # ---------------- 厚度 h: 默认取文献实测值
    s_nuc, s_area, s_used = BIOLIB.calibrate_um_per_px()
    um_per_px = float(args.um_per_px) if args.um_per_px else s_used
    if args.height_um is not None:
        h_um = float(args.height_um)
        h_src = "命令行指定"
    elif args.height_from == "literature":
        h_um = BIOLIB.BIO["height_um"]["control"]
        h_src = "文献 Rupert 2017 对照 hiPSC-CM"
    else:
        h_um = None
        h_src = "经验比 0.18×长轴"

    if h_um is not None:
        h_common = h_um / um_per_px
        print(f"      像素标定: 核径路 {s_nuc:.3f} / 面积路 {s_area:.3f} "
              f"-> 采用 {um_per_px:.3f} µm/px")
        print(f"      厚度 h = {h_um:.2f} µm ({h_src}) "
              f"= {h_common:.1f} px")
        if major_px:
            print(f"      长轴 {major_px * um_per_px:.1f} µm, "
                  f"高/长轴 = {h_common / major_px:.3f}")
    else:
        h_common = args.height_ratio * 2.0 * float(r_typ.max())
        print(f"      厚度 h = {h_common:.1f} px "
              f"({args.height_ratio}×长轴, {h_src})")

    meshes, vols, areas, hs = [], [], [], []
    for k, mask in enumerate(masks):
        if centers_all is not None:
            center = (float(centers_all[k][0]), float(centers_all[k][1]))
        else:
            yy, xx = np.nonzero(mask)
            if yy.size == 0:
                raise RuntimeError(f"帧 {k} mask 为空")
            center = (xx.mean(), yy.mean())
        mesh, h = build_mesh(mask, center, args.shape,
                             n_theta=args.n_theta, n_r=args.n_r,
                             height_ratio=args.height_ratio,
                             radius=None if radius_all is None else radius_all[k],
                             height=h_common)
        if mesh.n_open_edges != 0:
            print(f"      警告: 帧 {k} 网格有 {mesh.n_open_edges} 条开口边")
        meshes.append(mesh)
        vols.append(mesh.volume)
        areas.append(mesh.area)
        hs.append(h)
    vols = np.asarray(vols, float)
    areas = np.asarray(areas, float)
    print(f"      体积 {vols.min():.0f}–{vols.max():.0f} px³, "
          f"表面积 {areas.min():.0f}–{areas.max():.0f} px²")

    # ---------------- 生物合理性检查
    # 轮廓投影面积(极坐标多边形面积), 用于核对体积是否由轮廓面积驱动
    proj_area = None
    if radius_all is not None:
        th_v = np.linspace(-np.pi, np.pi, args.n_theta + 1)[:-1]
        dth = np.diff(np.concatenate([th_v, th_v[:1]]))
        r_next = np.roll(radius_all, -1, axis=1)
        proj_area = 0.5 * np.abs(np.sum(radius_all * r_next * np.sin(dth), axis=1))

    print("[bio] 几何/生物学检查 …")
    gchk = BIOLIB.checks_geometry(vols, areas, float(np.mean(hs)),
                                  major_px or 0.0, um_per_px,
                                  n_cells=args.n_cells, shape=args.shape,
                                  proj_area_px2=proj_area)

    for c in gchk:
        tag = {"ok": "  正常", "warn": "  警告", "error": "  错误",
               "info": "  说明"}[c["level"]]
        print(f"{tag} [{c['item']}] {c['detail']}")
    ne, nw, verdict = BIOLIB.summarize(gchk)
    print(f"      几何检查结论: {verdict}")

    print("[3/3] 保存网格与体积曲线 …")
    for k, m in enumerate(meshes):
        m.save(os.path.join(args.out, f"mesh_{args.shape}_frame{k:03d}.vtk"))
    np.savez_compressed(os.path.join(args.out, f"volumes_{args.shape}.npz"),
                        volume=vols, area=areas, h=np.asarray(hs), t_cyc=t_cyc,
                        f0=f0, f1=f1, fps=fps,
                        um_per_px=um_per_px, h_um=float(np.mean(hs)) * um_per_px)
    # 动画需要周期元信息, 一并写入 points npz (03_animate.py 依赖这些键)
    np.savez_compressed(os.path.join(args.out, f"points_{args.shape}.npz"),
                        points=np.stack([m.points for m in meshes]),
                        t_cyc=t_cyc, f0=f0, f1=f1, fps=fps, shape=args.shape)

    # 生物检查结果落盘, 供 07_bio_check.py 汇总与报告引用
    report = {
        "shape": args.shape,
        "height_source": h_src,
        "height_um": float(np.mean(hs)) * um_per_px,
        "height_px": float(np.mean(hs)),
        "um_per_px": um_per_px,
        "um_per_px_nucleus": s_nuc,
        "um_per_px_area": s_area,
        "n_cells": args.n_cells,
        "volume_px3": [float(vols.min()), float(vols.max())],
        "area_px2": [float(areas.min()), float(areas.max())],
        "contraction_pct": 100.0 * (1.0 - vols.min() / vols.max()),
        "checks": gchk,
        "verdict": verdict,
        "n_error": ne,
        "n_warn": nw,
    }
    with open(os.path.join(args.out, f"bio_check_{args.shape}.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    phase = np.linspace(0, 1, N, endpoint=False)
    fig, ax1 = plt.subplots(figsize=(9, 4))
    v_norm = (vols - vols.min()) / (vols.max() - vols.min() + 1e-9) * 100
    a_norm = (areas - areas.min()) / (areas.max() - areas.min() + 1e-9) * 100
    ax1.plot(phase, v_norm, "r-o", ms=4, label="归一化体积")
    ax1.plot(phase, a_norm, "b-s", ms=4, label="归一化表面积")
    ax1.set_xlabel("跳动相位 (0-1 = 一个完整周期)")
    ax1.set_ylabel("归一化值 / %")
    ax1.set_title(f"三维模型体积/表面积随相位演化 (形状假设: {args.shape}, "
                  f"h = {np.mean(hs) * um_per_px:.1f} µm)")
    ax1.legend(); ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"volume_curve_{args.shape}.png"), dpi=150)
    plt.close(fig)

    # 物理单位下的体积曲线(µm³), 用于与文献肌丝体积对比
    k3 = um_per_px ** 3
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(phase, vols * k3, "r-o", ms=4, label="模型体积")
    ax.axhline(BIOLIB.BIO["volume_um3"]["control"] * args.n_cells,
               color="gray", ls="--", lw=1.2,
               label=f"文献 {BIOLIB.BIO['volume_um3']['control']:.0f} µm³/细胞"
                     f" × {args.n_cells}")
    ax.set_xlabel("跳动相位 (0-1 = 一个完整周期)")
    ax.set_ylabel("体积 / µm³")
    ax.set_title(f"物理单位下的模型体积 (形状假设: {args.shape})")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"volume_curve_um_{args.shape}.png"),
                dpi=150)
    plt.close(fig)

    print(f"完成。收缩幅度: 体积 {100*(1-vols.min()/vols.max()):.1f}%, "
          f"表面积 {100*(1-areas.min()/areas.max()):.1f}%")
    print(f"      物理尺度: h = {np.mean(hs) * um_per_px:.2f} µm, "
          f"体积 {vols.min() * k3:.0f}–{vols.max() * k3:.0f} µm³, "
          f"每细胞 {vols.mean() * k3 / args.n_cells:.0f} µm³")
    if ne:
        print(f"      !! 生物检查有 {ne} 项错误, 结果不宜直接采用")
        sys.exit(2)


if __name__ == "__main__":
    main()
