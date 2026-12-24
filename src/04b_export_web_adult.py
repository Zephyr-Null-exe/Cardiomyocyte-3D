# -*- coding: utf-8 -*-
"""
04b_export_web_adult.py —— 把成年心肌细胞(CTR/ISO/VERA)的产物导出成网页数据。

与 04_export_web.py(iPSC 线)分开写, 因为两者的数据模型不同:
  iPSC    一个视频、三种厚度假设, 网格拓扑各不相同;
  成年    三条视频(三种药物处理)、每组一套杆状网格, 拓扑三组完全相同。

网页是双击用 file:// 打开的, 浏览器在 file:// 下禁止 fetch 本地文件,
所以网格数据全部内联成 JS 字面量; 视频用相对路径 <video src> 引用。

输出:
  web/assets/data_adult.js        网格 + 体积 + 折叠轮廓(JS 字面量, base64 二进制)
  web/videos/adult_{tag}_cycle.mp4   一个完整周期(源帧率, 可循环)
  web/videos/adult_{tag}_full.mp4    整段 60 s(降采样到 25 fps、560 宽)

量化: 顶点用 int16 存, 相对包围盒线性映射。成年细胞长轴约 540 px,
int16 有 65536 级, 精度约 0.008 px, 远小于像素本身。
"""
import argparse
import base64
import json
import os
import subprocess
import sys

import numpy as np
import pyvista as pv

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")
MESH = os.path.join(OUT, "meshes_adult")
ADULT = os.path.join(OUT, "adult")
WEB = os.path.join(ROOT, "web")
VIDSRC = os.path.join(ROOT, "ADULT-CM_CTR_ISO_VERA")
TAGS = ["CTR", "ISO", "VERA"]
CN = {"CTR": "未处理对照", "ISO": "异丙肾上腺素", "VERA": "维拉帕米"}


def log(msg):
    print(msg, flush=True)


# ----------------------------------------------------------------------------
# 拓扑
# ----------------------------------------------------------------------------
def load_topology(tag="CTR"):
    """
    三组网格拓扑完全一致(7146 顶点 / 7238 面, 其中 188 个三角、7050 个四边形),
    所以只导出一次, 三组共用。网页端统一按三角形渲染, 这里先三角化。
    """
    path = os.path.join(MESH, f"mesh_{tag}_phase00.vtk")
    m = pv.read(path)
    t = m.triangulate()
    faces = t.faces
    assert faces[0] == 3
    tri = faces.reshape(-1, 4)[:, 1:]
    assert (faces.reshape(-1, 4)[:, 0] == 3).all(), "三角化后仍有非三角面片"
    log(f"  拓扑: {t.n_points} 顶点 / {len(tri)} 三角面 (原 {m.n_points}/{m.n_faces})")
    return tri.astype(np.uint32), int(t.n_points)


# ----------------------------------------------------------------------------
# 几何变换
# ----------------------------------------------------------------------------
def rotate_to_video(points, angle_deg):
    """
    把网格从自身局部坐标转到视频坐标: 长轴按 angle 旋转。

    points (F,V,3) 的 x 是沿长轴、y 是横向、z 是高度(底面 z=0)。
    旋转后 x/y 与视频像素坐标同向, 网页端再按 (x, z, y) 映射到 three.js。
    先平移到包围盒中心, 避免旋转把模型甩出视野。
    """
    p = points.astype(np.float64).copy()
    lo = p.reshape(-1, 3).min(axis=0)
    hi = p.reshape(-1, 3).max(axis=0)
    p[:, :, 0] -= (lo[0] + hi[0]) / 2.0
    p[:, :, 1] -= (lo[1] + hi[1]) / 2.0
    th = np.radians(angle_deg)
    c, s = np.cos(th), np.sin(th)
    x, y = p[:, :, 0].copy(), p[:, :, 1].copy()
    p[:, :, 0] = x * c - y * s
    p[:, :, 1] = x * s + y * c
    return p


def quantize(points):
    lo = points.reshape(-1, 3).min(axis=0)
    hi = points.reshape(-1, 3).max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    q = (points - lo) / span * 65535.0 - 32768.0
    return np.rint(q).astype(np.int16), lo, span


# ----------------------------------------------------------------------------
# 数据
# ----------------------------------------------------------------------------
def cycle_window(tag):
    """取时间中位附近的一个完整周期(相邻两个收缩峰之间)。"""
    f = np.load(os.path.join(ADULT, f"contours_{tag}.npz"))
    peaks = f["peaks"]
    T = int(f["T"])
    k = int(np.argmin(np.abs(peaks - T // 2)))
    a, b = int(peaks[k]), int(peaks[k + 1])
    cx = float(np.mean(f["cx"][a:b]))
    cy = float(np.mean(f["cy"][a:b]))
    ar = np.radians(f["angle"][a:b].astype(float))
    ang = float(np.degrees(np.arctan2(np.sin(ar).mean(), np.cos(ar).mean())))
    return dict(a=a, b=b, n=b - a, cx=cx, cy=cy, angle=ang,
                fps=float(f["fps"]), T=T)


def export_group(tag, meta, tri, n_vert, angle):
    pts_npz = np.load(os.path.join(MESH, f"points_{tag}.npz"))
    vol_npz = np.load(os.path.join(MESH, f"volumes_{tag}.npz"))
    info = json.load(open(os.path.join(MESH, f"info_{tag}.json"), encoding="utf-8"))
    ainfo = json.load(open(os.path.join(ADULT, f"info_{tag}.json"), encoding="utf-8"))
    points = rotate_to_video(pts_npz["points"], angle)
    assert points.shape[1] == n_vert, f"{tag}: {points.shape[1]} != {n_vert}"

    q, lo, span = quantize(points)
    b64 = base64.b64encode(q.tobytes()).decode("ascii")

    upp = float(info["um_per_px"])
    vol = vol_npz["volume"] * upp ** 3
    area = vol_npz["area"] * upp ** 2
    meta["shapes"][tag] = {
        "label": CN[tag],
        "nFrames": int(points.shape[0]),
        "nVerts": int(points.shape[1]),
        "phase": [round(float(x), 5) for x in vol_npz["phase"]],
        "bboxMin": [round(float(x), 4) for x in lo],
        "bboxSpan": [round(float(x), 4) for x in span],
        "volume": [round(float(v), 1) for v in vol],
        "area": [round(float(a), 1) for a in area],
        "volContraction": round(100 * (1 - vol.min() / vol.max()), 2),
        "areaContraction": round(100 * (1 - area.min() / area.max()), 2),
        "payload": b64,
    }
    log(f"  {tag}: 内联 {len(b64)/1024/1024:.2f} MB (base64), "
        f"体积 {vol.min():.0f}–{vol.max():.0f} µm³")

    # ---- 折叠轮廓(网页在视频上画青色轮廓)
    f = np.load(os.path.join(ADULT, f"folded_{tag}.npz"))
    w = f["w"].astype(float)          # (n_phase, n_s)
    L = f["L"].astype(float)
    win = cycle_window(tag)
    meta["contour"][tag] = {
        "nPhase": int(w.shape[0]),
        "nS": int(w.shape[1]),
        "w": [[round(float(x), 2) for x in row] for row in w],
        "L": [round(float(x), 2) for x in L],
        "center": [round(win["cx"], 2), round(win["cy"], 2)],
        "angle": round(win["angle"], 2),
        "clipStation": [bool(x) for x in f["clip_station"]],
        "iMin": int(f["i_min"]),
    }
    ainfo = json.load(open(os.path.join(ADULT, f"info_{tag}.json"), encoding="utf-8"))
    meta["cycle"][tag] = {
        "bpm": round(float(ainfo["bpm"]), 3),
        "periodFrames": float(f["period_frames"]),
        "periodSec": round(float(f["period_frames"]) / float(f["fps"]), 4),
        "fps": float(f["fps"]),
        "cycleFrames": [win["a"], win["b"]],
        "nCycleFrames": win["n"],
        "nCycles": int(ainfo["n_cycles"]),
        "T": int(ainfo["T"]),
        "iMin": int(f["i_min"]),
    }
    meta["facts"][tag] = {
        "bpm": round(float(ainfo["bpm"]), 2),
        "periodSec": round(float(ainfo["period_sec"]), 3),
        "Ldiast": round(float(ainfo["L_diast"]) * upp, 1),
        "Lsyst": round(float(ainfo["L_syst"]) * upp, 1),
        "W": round(float(ainfo["W_mean"]) * upp, 1),
        "h": float(info["h_um"]),
        "umPerPx": round(upp, 4),
        "FS": round(100 * float(ainfo["FS"]), 2),
        "Lmod": round(100 * float(ainfo["L_modulation"]), 2),
        "Wmod": round(100 * float(ainfo["w_modulation"]), 2),
        "volRange": [round(float(vol.min()), 0), round(float(vol.max()), 0)],
        "volContraction": round(100 * (1 - vol.min() / vol.max()), 2),
        "clipStation": int(ainfo["n_clip_station"]),
        "nS": int(ainfo["n_s"]),
        "nPhase": int(ainfo["n_phase"]),
        "nPhaseOut": int(info["n_phase_out"]),
        "ratio": round(float(ainfo["L_W_ratio"]), 2),
        "areaDiast": round(float(ainfo["area_diast"]) * upp ** 2, 0),
        "areaMod": round(100 * float(ainfo["area_modulation"]), 2),
        "rt50": round(float(ainfo["RT50_ms"]), 1),
        "tShort": round(float(ainfo["t_short_ms"]), 1),
        "msPerBin": round(float(ainfo["ms_per_phase_bin"]), 2),
        "thickMax": round(100 * float(ainfo["thick_max"]), 2),
        "thickMid": round(100 * float(ainfo["thick_mid"]), 2),
        "angle": round(win["angle"], 1),
        "touchTop": int(ainfo["touch_top"]),
        "touchBottom": int(ainfo["touch_bottom"]),
    }
    return win


# ----------------------------------------------------------------------------
# 视频
# ----------------------------------------------------------------------------
def transcode(src, dst, vf, fps, frames, crf):
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [exe, "-y", "-loglevel", "error", "-i", src]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-r", str(fps), "-frames:v", str(int(frames)),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", crf,
            "-movflags", "+faststart", "-an", dst]
    subprocess.run(cmd, check=True)
    return os.path.getsize(dst)


def export_videos(meta, only_cycle=False, reuse=False):
    vdir = os.path.join(WEB, "videos")
    os.makedirs(vdir, exist_ok=True)
    for tag in TAGS:
        src = os.path.join(VIDSRC, f"ADULT-CM_{tag}.avi")
        if not os.path.exists(src) and not reuse:
            log(f"  ! 缺视频 {src}")
            continue
        c = meta["cycle"][tag]
        fps = c["fps"]
        a, b = c["cycleFrames"]
        n = b - a
        # 源帧率、钉死帧数: 时长 = n/fps, 与相位周期严格相等。
        # 不降帧率, 否则 45–71 ms 的快速缩短(9–14 帧)会被抽掉一半。
        p1 = os.path.join(vdir, f"adult_{tag}_cycle.mp4")
        if reuse and os.path.exists(p1):
            s1 = os.path.getsize(p1)
            log(f"  adult_{tag}_cycle.mp4 复用 {s1/1024:.0f} KB")
        else:
            s1 = transcode(src, p1, None, fps, n, "20")
            log(f"  adult_{tag}_cycle.mp4 {s1/1024:.0f} KB  {n} 帧 @ {fps:.0f} fps"
                f" = {n/fps:.3f}s")
        meta["videos"][tag] = {"cycle": {
            "file": f"videos/adult_{tag}_cycle.mp4", "frames": n,
            "fps": fps, "seconds": round(n / fps, 4),
            "native": [640, 200],
            "frameRange": [a, b]}}
        if only_cycle:
            continue
        # 整段 60 s: 降到 25 fps、560 宽。主要用来看节律是否稳定与
        # 漂移, 不需要全帧率; 单周期那条保持源帧率。
        T = int(c["T"])
        n_full = int(round(T / fps * 25))
        p2 = os.path.join(vdir, f"adult_{tag}_full.mp4")
        if reuse and os.path.exists(p2):
            s2 = os.path.getsize(p2)
            log(f"  adult_{tag}_full.mp4  复用 {s2/1024/1024:.2f} MB")
        else:
            s2 = transcode(src, p2, "scale=560:-2", 25, n_full, "27")
            log(f"  adult_{tag}_full.mp4  {s2/1024/1024:.2f} MB  {n_full} 帧 @ 25 fps"
                f" = {n_full/25:.2f}s")
        meta["videos"][tag]["full"] = {
            "file": f"videos/adult_{tag}_full.mp4", "frames": n_full,
            "fps": 25, "seconds": round(n_full / 25, 3)}


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-video", action="store_true", help="跳过视频转码")
    ap.add_argument("--only-cycle", action="store_true", help="只转单周期")
    ap.add_argument("--reuse", action="store_true",
                    help="视频已在 web/videos 则跳过转码, 只补元数据")
    ap.add_argument("--out", default=os.path.join(WEB, "assets", "data_adult.js"))
    args = ap.parse_args()

    tri, n_vert = load_topology()
    meta = {"tags": TAGS, "shapes": {}, "contour": {}, "cycle": {},
            "facts": {}, "videos": {},
            "tri": base64.b64encode(tri.tobytes()).decode("ascii"),
            "nTris": int(len(tri))}

    log("[1/3] 网格 + 轮廓 + 指标")
    for tag in TAGS:
        win = cycle_window(tag)
        export_group(tag, meta, tri, n_vert, win["angle"])

    log("[2/3] 视频")
    if args.no_video:
        log("  跳过")
        for tag in TAGS:
            meta["videos"][tag] = {}
    else:
        export_videos(meta, only_cycle=args.only_cycle)

    log("[3/3] 写 data_adult.js")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("// 由 src/04b_export_web_adult.py 生成，勿手改\n")
        f.write("window.DSH_ADULT = ")
        json.dump(meta, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")
    log(f"完成: {args.out}  {os.path.getsize(args.out)/1024/1024:.2f} MB")


if __name__ == "__main__":
    main()
