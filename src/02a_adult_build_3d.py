# -*- coding: utf-8 -*-
"""
02a_adult_build_3d.py — 成年心肌细胞(杆状)的三维网格

与 02_build_3d.py(iPSC 扁圆盘)的区别, 以及为什么必须另写一份
--------------------------------------------------------------
02 用的是**极坐标网格**: 一个极点 + 若干等角度环, 每环 n_theta 个点。
它对 iPSC 簇成立, 因为那是接近圆盘的东西(长宽比约 1.1), 等角度采样在圆周
上弧长几乎均匀。

成年心室肌细胞是杆状, 实测长宽比 CTR 2.59 / ISO 3.90 / VERA 4.13。从质心
往外量, 同一个 Δθ 在端部扫过的弧长是中部的 2.6–4.1 倍; 端部曲率半径只有
67–94 px, 中部 244–279 px。144 个 θ 分度里真正落在端部圆顶上的只有少数
几个, 圆顶会被切成多边形棱角; 想圆滑就得把 θ 开到六百以上, 而中部那一段
全是浪费。

更根本的问题是截面假设。极坐标网格隐含「过长轴的每个半平面里, 截面都是同
一条曲线」。iPSC 贴壁长成圆顶, 这个假设站得住; 成年杆状细胞贴壁是**扁**的,
底面贴着培养皿, 顶面微凸, 两侧圆角 —— 截面既不是圆也不是椭圆, 是一条扁带。
硬套圆顶会把细胞在短轴方向上撑成管子, 体积系统性偏大。

所以这里改用**沿长轴扫掠**:
  - 中轴取主轴方向, s ∈ [0,1] 沿长轴归一化;
  - 每个 s 处一个截面, 由半宽 a(s)(视频实测)和高度 h(s)(假设)决定;
  - 截面形状用超椭圆指数 n 控制: n=2 是椭圆(圆顶), n 越大顶越平、角越圆,
    n≈3–4 接近贴壁心肌细胞的扁带;
  - 两端用半径 a_end 的球冠收口, 因为实测端部是钝圆(半宽 25–31 px), 不是尖。

数据来源: 01a_adult_contours.py 的 folded_{tag}.npz
  w      (n_phase, n_s)  折叠后的半宽剖面, 已去慢漂移
  L      (n_phase,)      折叠后的长轴长度
  bpm / period_frames / fps / anchors

高度 h 没有视频依据(显式假设, 非文献实测)
------------------------------------------
视频只有二维投影, 高度必须来自假设或文献。本课题**没有找到可直接引用的
成年心肌细胞贴壁高度实测值** —— 文献里能查到的是长度与宽度(见下), 高度
只有「压扁后为数微米」这个定性共识。因此这里取 h = 5.0 µm, 并在报告里明写
为显式假设。

体积与 h 成正比: h 改成 4 或 7 µm, 三组体积同比缩放, 收缩百分比不变。
所以只有绝对体积依赖 h, 收缩分数、长/短轴比、端部与中段调制比都不依赖。

像素标定
--------
这批视频没有元数据, 放大倍率与 iPSC 那批不是同一台设备。bio.py 里由核径
和每细胞面积反推的 0.78 µm/px **不能**套过来: 488 px 的长轴按它算出来是
380 µm, 比任何心肌细胞都长三倍。

标定取**短轴**, 不取长轴: 成年心室肌细胞贴壁培养的短轴文献区间 20–30 µm,
取中点 25 µm; 用触边站位最少的一组(ISO, 0/64)做参考, 25 ÷ 114.748 px
= 0.2179 µm/px, 三组共用。长轴的文献区间本身相差 50%, 按长轴 120 µm 反推
会把 CTR 的短轴算成 40.4 µm, 比区间上限还宽三分之一, 立刻自相矛盾。

若能拿到拍摄参数或视野里已知尺寸的参照物, 用 --um-per-px 覆盖。

输出 (output/meshes_adult/):
  mesh_{tag}_phase{k:02d}.vtk   周期内各相位的网格
  points_{tag}.npz              各相位顶点 + 元信息(动画用)
  volumes_{tag}.npz             体积/表面积随相位演化
  rod_{tag}.png                 三联图: 剖面对照 / 体积曲线 / 相位对比
"""
import argparse
import json
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

TAGS = ("CTR", "ISO", "VERA")
CN = {"CTR": "对照", "ISO": "异丙肾上腺素", "VERA": "维拉帕米"}


# ----------------------------------------------------------------------------
# 截面与网格
# ----------------------------------------------------------------------------
def section_ring(x, a, h, n_th=48, n_exp=3.0):
    """
    在 x 处生成一个闭合截面环: 顶面超椭圆弧 + 底面直线(贴培养皿)。

    参数化: φ 从 0 到 π,
        y = a·sgn(cosφ)·|cosφ|^(2/n)
        z = h·|sinφ|^(2/n)
    n=2 时退化成半椭圆(半圆顶); n→∞ 逼近矩形(平顶 + 直角)。
    贴壁心肌细胞取 n≈3, 顶部略平、两侧圆角。

    顶点顺序: 从 y=+a (z=0) 沿顶部弧走到 y=−a (z=0), 再沿底面直线回到 y=+a。
    环长 2·n_th−2(两端点由顶/底共用, 不重复)。
    """
    phi = np.pi * np.arange(n_th) / (n_th - 1)
    cy, sz = np.cos(phi), np.sin(phi)
    y = a * np.sign(cy) * np.abs(cy) ** (2.0 / n_exp)
    z = h * np.abs(sz) ** (2.0 / n_exp)
    top = np.column_stack([np.full(n_th, x), y, z])
    bot = np.column_stack([np.full(n_th - 2, x), y[1:-1][::-1],
                           np.zeros(n_th - 2)])
    return np.vstack([top, bot])


def build_rod(w_s, L_px, h_px, n_th=48, n_cap=6, n_exp=3.0, a_floor=0.5):
    """
    由半宽剖面 w_s 和长轴长度 L_px 生成封闭的杆状 PolyData。

    w_s    (n_s,) 各站位半宽(px)
    L_px   长轴长度(px)
    h_px   中段最大高度(px)
    n_cap  两端球冠的分环数

    高度沿长轴的分布没有实测依据, 只能给假设: 取 h(s) ∝ a(s)^0.35, 即细的
    地方也薄一点, 中段达到 h_px。指数取 0.35 是为了让端部收口平缓 —— 用 1
    (线性)会让端部在很短的距离内从全高掉到零, 网格看起来像被切了一刀。
    """
    w = np.asarray(w_s, float)
    n_s = len(w)
    a_ref = max(float(np.percentile(w, 75)), a_floor)
    taper = np.clip(w / a_ref, 0.0, 1.0) ** 0.35
    hh = h_px * taper

    xs = np.linspace(0.0, L_px, n_s)
    a0, a1 = max(w[0], a_floor), max(w[-1], a_floor)
    h0, h1 = max(hh[0], 1e-3), max(hh[-1], 1e-3)

    rings = []
    # ---------------- 左球冠: 从尖端往回, x 递减
    for k in range(n_cap, 0, -1):
        psi = 0.5 * np.pi * k / (n_cap + 1)
        rings.append(section_ring(xs[0] - a0 * np.sin(psi),
                                  a0 * np.cos(psi), h0 * np.cos(psi),
                                  n_th, n_exp))
    # ---------------- 主体
    for i in range(n_s):
        rings.append(section_ring(xs[i], max(w[i], a_floor), max(hh[i], 1e-3),
                                  n_th, n_exp))
    # ---------------- 右球冠
    for k in range(1, n_cap + 1):
        psi = 0.5 * np.pi * k / (n_cap + 1)
        rings.append(section_ring(xs[-1] + a1 * np.sin(psi),
                                  a1 * np.cos(psi), h1 * np.cos(psi),
                                  n_th, n_exp))

    nr = len(rings)
    ring_len = rings[0].shape[0]
    tip_l = np.array([[xs[0] - a0, 0.0, 0.0]])
    tip_r = np.array([[xs[-1] + a1, 0.0, 0.0]])
    pts = np.vstack([tip_l] + rings + [tip_r])
    i_tip_l, i_tip_r = 0, len(pts) - 1

    faces = []

    def quad(a, b, c, d):
        faces.extend((4, int(a), int(b), int(c), int(d)))

    def tri(a, b, c):
        faces.extend((3, int(a), int(b), int(c)))

    def rid(i_ring, j):
        return 1 + i_ring * ring_len + (j % ring_len)

    # ---------------- 侧面
    for i in range(nr - 1):
        for j in range(ring_len):
            quad(rid(i, j), rid(i, j + 1), rid(i + 1, j + 1), rid(i + 1, j))
    # ---------------- 两端封口
    for j in range(ring_len):
        tri(i_tip_l, rid(0, j + 1), rid(0, j))
        tri(i_tip_r, rid(nr - 1, j), rid(nr - 1, j + 1))

    mesh = pv.PolyData(pts, np.asarray(faces, np.int64))
    mesh = mesh.clean(tolerance=0.0)
    return mesh


# ----------------------------------------------------------------------------
def diastolic_width(w_all):
    """舒张期短轴宽度(px): 每个站位取跨相位的高分位, 再取站位中位。"""
    return 2.0 * float(np.median(np.percentile(w_all, 95, axis=0)))


def calibrate(files, width_um):
    """
    三组视频共用一次像素标定。

    为什么必须共用: 三条视频出自同一台显微镜、同一批细胞、同为 640×200,
    物理像素尺寸必然相同。逐组各自标定会得出 CTR 0.152 / ISO 0.222 /
    VERA 0.220 µm/px 三个互不相容的答案 —— 那不是细胞不一样, 是标定被
    各组的形态差异带偏了。

    参考组怎么选: 取半宽剖面被画幅裁切最少的组。CTR 有 53/64 个站位触边,
    宽度是镜像补出来的, 不能当标尺; ISO 0 个站位触边, 是最干净的。
    """
    best, best_clip = None, None
    for tag, path in files.items():
        f = np.load(path)
        n_clip = int(np.sum(f["clip_station"])) if "clip_station" in f.files else 0
        w = diastolic_width(f["w"].astype(float))
        print(f"      候选参考组 {tag}: 舒张短轴 {w:.1f} px, "
              f"触边站位 {n_clip}/{f['w'].shape[1]}")
        if best_clip is None or n_clip < best_clip:
            best, best_clip = (tag, w), n_clip
    tag, w_px = best
    um_per_px = width_um / w_px
    print(f"      标定参考组 {tag} (触边 {best_clip} 个站位): "
          f"{width_um:.0f} µm / {w_px:.1f} px = {um_per_px:.4f} µm/px")
    return um_per_px, tag


def process(tag, src, out, n_phase_out=24, h_um=5.0, um_per_px=0.22,
            n_th=48, n_cap=6, n_exp=3.0):
    print("=" * 78)
    f = np.load(src)
    w_all = f["w"].astype(float)          # (n_phase, n_s)
    L_all = f["L"].astype(float)          # (n_phase,)
    clip_st = f["clip_station"] if "clip_station" in f.files else None
    n_phase, n_s = w_all.shape
    fps = float(f["fps"])
    per = float(f["period_frames"])
    bpm = float(f["bpm"])
    print(f"[{tag}] {CN.get(tag, '')}  {n_phase} 相位 × {n_s} 站位, "
          f"{bpm:.1f} BPM")

    # ---------------- 物理尺度: 标定由 main() 统一给出(见 calibrate)
    #
    # 视频从数据库打包而来, 没有元数据, 画面里也没有比例尺或已知直径的
    # 参照物, 所以标定只能来自文献 —— 与 iPSC 那条线用 Rupert 2017 的做法
    # 一致, 只是换成成年细胞的参数。
    #
    # 文献: 成年心室肌细胞贴壁培养, 短轴(宽度)20–30 µm —— 这是宽度文献,
    #       有出处; 长 100–150 µm 也常见于文献, 但区间本身相差 50%。
    #       高度 4–7 µm 没有找到可引用的实测值, 只是「数微米」的定性共识,
    #       故 h = 5 µm 在报告里明写为显式假设(见文件头)。
    # 短轴取区间中点 25 µm, 高度取 5 µm。
    #
    # 选短轴而不是长轴做标尺: 长轴的文献区间差 50%, 用它反推会把误差全压到
    # 短轴上。按长轴 120 µm 标定的实测后果是 CTR 短轴算出 40.4 µm, 比文献
    # 上限 30 µm 还宽三分之一, 立刻自相矛盾。
    L_med = float(np.median(L_all))
    W_px = diastolic_width(w_all)
    h_px = h_um / um_per_px
    L_um = L_med * um_per_px
    W_um = W_px * um_per_px
    print(f"      长轴 {L_med:.1f} px = {L_um:.1f} µm, "
          f"短轴 {W_px:.1f} px = {W_um:.1f} µm, 长/短 {L_med/W_px:.2f}")
    print(f"      高度 h = {h_um:.2f} µm = {h_px:.2f} px, "
          f"高/短 {h_um/W_um:.3f}")
    if not (60.0 <= L_um <= 200.0):
        print(f"      !! 长轴 {L_um:.0f} µm 超出成年心肌细胞 60–200 µm, "
              f"标定或分割有问题")
    if clip_st is not None and clip_st.any():
        print(f"      !! {int(clip_st.sum())}/{n_s} 个站位半宽触画幅, "
              f"宽度由镜像补出, 短轴与体积偏大(仅此组)")

    # ---------------- 相位抽样
    idx = np.unique(np.linspace(0, n_phase - 1, n_phase_out).round().astype(int))
    meshes, vols, areas, lmax = [], [], [], []
    for k in idx:
        m = build_rod(w_all[k], L_all[k], h_px, n_th=n_th, n_cap=n_cap,
                      n_exp=n_exp)
        if m.n_open_edges != 0:
            print(f"      警告: 相位 {k} 有 {m.n_open_edges} 条开口边")
        meshes.append(m)
        vols.append(float(m.volume))
        areas.append(float(m.area))
        lmax.append(float(m.bounds[1] - m.bounds[0]))
    vols = np.asarray(vols)
    areas = np.asarray(areas)
    print(f"      体积 {vols.min():.0f}–{vols.max():.0f} px³ "
          f"({vols.min()*um_per_px**3:.0f}–{vols.max()*um_per_px**3:.0f} µm³)")
    print(f"      收缩幅度: 体积 {100*(1-vols.min()/vols.max()):.1f}%, "
          f"表面积 {100*(1-areas.min()/areas.max()):.1f}%")

    os.makedirs(out, exist_ok=True)
    for k, m in zip(idx, meshes):
        m.save(os.path.join(out, f"mesh_{tag}_phase{k:02d}.vtk"))
    np.savez_compressed(
        os.path.join(out, f"points_{tag}.npz"),
        points=np.stack([m.points for m in meshes]),
        phase=idx / float(n_phase), bpm=bpm, fps=fps, period_frames=per,
        um_per_px=um_per_px, h_um=h_um, tag=tag)
    np.savez_compressed(
        os.path.join(out, f"volumes_{tag}.npz"),
        volume=vols, area=areas, phase=idx / float(n_phase),
        bpm=bpm, um_per_px=um_per_px, h_um=h_um,
        w=w_all[idx].astype(np.float32), L=L_all[idx].astype(np.float32))
    with open(os.path.join(out, f"info_{tag}.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(tag=tag, label=CN.get(tag, ""), bpm=bpm,
                       period_s=per / fps, n_phase_out=len(idx),
                       um_per_px=um_per_px, um_per_px_source="文献短轴 25 µm 反推, 三组共用",
                       h_um=h_um, h_px=h_px, L_px=L_med,
                       L_um=L_med * um_per_px, W_px=W_px,
                       W_um=W_px * um_per_px, section_n=n_exp,
                       volume_px3=[float(vols.min()), float(vols.max())],
                       volume_um3=[float(vols.min() * um_per_px ** 3),
                                   float(vols.max() * um_per_px ** 3)],
                       contraction_pct=float(100 * (1 - vols.min() / vols.max()))),
                  fh, ensure_ascii=False, indent=2)

    # ---------------- 图: 剖面对照 / 体积曲线 / 相位对比
    fig = plt.figure(figsize=(15, 9))
    ax = fig.add_subplot(2, 3, 1)
    for j in (0, n_phase // 4, n_phase // 2, 3 * n_phase // 4):
        ax.plot(np.linspace(0, 1, n_s), w_all[j], lw=1.2, label=f"相位 {j/n_phase:.2f}")
    ax.set_xlabel("沿长轴 s"); ax.set_ylabel("半宽 / px")
    ax.set_title(f"{tag}: 折叠后的半宽剖面"); ax.legend(fontsize=7); ax.grid(alpha=.3)

    ax = fig.add_subplot(2, 3, 2)
    ax.plot(idx / float(n_phase), vols * um_per_px ** 3, "r-o", ms=4)
    ax.set_xlabel("相位"); ax.set_ylabel("体积 / µm³")
    ax.set_title(f"体积演化 (h={h_um:.1f} µm)"); ax.grid(alpha=.3)

    ax = fig.add_subplot(2, 3, 3)
    ax.plot(idx / float(n_phase), areas * um_per_px ** 2, "b-s", ms=4)
    ax.set_xlabel("相位"); ax.set_ylabel("表面积 / µm²")
    ax.set_title("表面积演化"); ax.grid(alpha=.3)

    for col, kk in enumerate((int(np.argmax(vols)), int(np.argmin(vols)))):
        ax = fig.add_subplot(2, 3, 4 + col, projection="3d")
        # 侧面是四边形、端盖是三角形, faces 是混合步长; 先三角化再取。
        mt = meshes[kk].triangulate()
        p = mt.points * um_per_px
        ax.plot_trisurf(p[:, 0], p[:, 1], p[:, 2],
                        triangles=mt.faces.reshape(-1, 4)[:, 1:],
                        cmap="viridis", lw=0, antialiased=True)
        ax.set_box_aspect((np.ptp(p[:, 0]), np.ptp(p[:, 1]), np.ptp(p[:, 2])))
        ax.set_title(f"相位 {idx[kk]/n_phase:.2f} "
                     f"({'舒张' if col == 0 else '收缩'})")
        ax.set_xlabel("x / µm"); ax.set_ylabel("y / µm"); ax.set_zlabel("z / µm")
    fig.suptitle(f"{tag} ({CN.get(tag,'')}) 杆状扫掠网格")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"rod_{tag}.png"), dpi=120)
    plt.close(fig)

    return dict(tag=tag, bpm=bpm, um_per_px=um_per_px, h_um=h_um,
                L_um=L_med * um_per_px, W_um=W_px * um_per_px,
                volume_um3=[float(vols.min() * um_per_px ** 3),
                            float(vols.max() * um_per_px ** 3)],
                contraction_pct=float(100 * (1 - vols.min() / vols.max())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", default=",".join(TAGS))
    ap.add_argument("--src-dir", default="output/adult")
    ap.add_argument("--out", default="output/meshes_adult")
    ap.add_argument("--n-phase-out", type=int, default=24)
    ap.add_argument("--height-um", type=float, default=5.0)
    ap.add_argument("--um-per-px", type=float, default=None)
    ap.add_argument("--width-um", type=float, default=25.0,
                    help="标定用的短轴物理宽度(文献成年大鼠心室肌 20–30 µm 取中点)")
    ap.add_argument("--n-theta", type=int, default=48)
    ap.add_argument("--n-cap", type=int, default=6)
    ap.add_argument("--section-n", type=float, default=3.0)
    args = ap.parse_args()

    rows = []
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    files = {}
    for tag in tags:
        src = os.path.join(args.src_dir, f"folded_{tag}.npz")
        if not os.path.exists(src):
            print(f"跳过 {tag}: 缺少 {src}")
            continue
        files[tag] = src

    # 标定只做一次, 三组共用(理由见 calibrate 的 docstring)
    if args.um_per_px is not None:
        um_per_px = float(args.um_per_px)
        ref = "命令行指定"
        print(f"      像素标定 {um_per_px:.4f} µm/px ({ref})")
    elif files:
        um_per_px, ref = calibrate(files, args.width_um)
    else:
        um_per_px, ref = 0.22, "无输入"

    for tag, src in files.items():
        rows.append(process(tag, src, args.out, args.n_phase_out,
                            args.height_um, um_per_px,
                            args.n_theta, args.n_cap, args.section_n))

    if rows:
        print("=" * 78)
        print(f"{'组':<6}{'BPM':>8}{'长/µm':>9}{'短/µm':>9}{'高/µm':>8}"
              f"{'体积/µm³':>22}{'缩短':>8}")
        for r in rows:
            print(f"{r['tag']:<6}{r['bpm']:>8.1f}{r['L_um']:>9.1f}"
                  f"{r['W_um']:>9.1f}{r['h_um']:>8.1f}"
                  f"{r['volume_um3'][0]:>10.0f}–{r['volume_um3'][1]:<10.0f}"
                  f"{r['contraction_pct']:>7.1f}%")
        print(f"\n像素标定 {um_per_px:.4f} µm/px, 参考组 {ref}, "
              f"三组共用; 高度假设 {args.height_um:.1f} µm")
        with open(os.path.join(args.out, "info_all.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(dict(um_per_px=um_per_px, calib_ref=ref,
                           height_um=args.height_um, rows=rows),
                      fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
