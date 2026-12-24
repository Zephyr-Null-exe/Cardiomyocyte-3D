# -*- coding: utf-8 -*-
"""
04_export_web.py —— 把 01/02/03 的产物导出成网页可用的数据。

网页是单文件 HTML，双击用 file:// 打开。file:// 下浏览器禁止 fetch 本地
文件，所以网格数据全部内联进 HTML；视频用 <video src="videos/..."> 相对
路径引用（不受该限制），换视频只要替换文件。

输出:
  web/assets/data.js        网格 + 体积曲线 + 轮廓（JS 字面量，base64 二进制）
  web/videos/cycle_*.mp4    一个完整跳动周期（帧 203-355），可循环
  web/videos/full_*.mp4     原始整段 14.9 s
"""
import base64
import json
import os
import subprocess
import sys

import numpy as np
import pyvista as pv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "output")
WEB = os.path.join(ROOT, "web")
SHAPES = ["stretch", "dome", "ellipsoid"]


def log(msg):
    print(msg, flush=True)


def load_topology(shape):
    """从一帧 vtk 读三角面索引。拓扑逐帧恒定（已验证 40 帧全部 4466/8928）。"""
    path = os.path.join(OUT, "meshes", f"mesh_{shape}_frame000.vtk")
    mesh = pv.read(path)
    faces = mesh.faces
    assert faces[0] == 3, f"面片不是纯三角: 首元素 {faces[0]}"
    tri = faces.reshape(-1, 4)[:, 1:]
    assert (faces.reshape(-1, 4)[:, 0] == 3).all(), "存在非三角面片"
    log(f"  {shape}: {mesh.n_points} 顶点 / {len(tri)} 三角面")
    return tri.astype(np.uint32), int(mesh.n_points)


def quantize_vertices(points):
    """
    (F, V, 3) float64 -> int16 + 全局 offset/scale。
    x/y 在 500-950 px、z 在 0-65 px 量级；int16 共 65536 级，
    对 x 轴约 0.006 px 精度，远小于像素本身。
    """
    lo = points.reshape(-1, 3).min(axis=0)
    hi = points.reshape(-1, 3).max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    q = (points - lo) / span * 65535.0 - 32768.0
    return np.rint(q).astype(np.int16), lo.astype(np.float64), span.astype(np.float64)


def export_shape(shape, meta):
    pts_npz = np.load(os.path.join(OUT, "meshes", f"points_{shape}.npz"))
    vol_npz = np.load(os.path.join(OUT, "meshes", f"volumes_{shape}.npz"))
    points = pts_npz["points"]
    tri, n_vert = load_topology(shape)
    if points.shape[1] != n_vert:
        raise RuntimeError(f"{shape}: points {points.shape[1]} != vtk {n_vert}")

    q, lo, span = quantize_vertices(points)
    blob = tri.tobytes() + q.tobytes()
    b64 = base64.b64encode(blob).decode("ascii")

    vol = vol_npz["volume"]
    area = vol_npz["area"]
    upp = float(vol_npz["um_per_px"]) if "um_per_px" in vol_npz.files else None
    k3 = upp ** 3 if upp else None
    meta["shapes"][shape] = {
        "nFrames": int(points.shape[0]),
        "nVerts": int(points.shape[1]),
        "nTris": int(len(tri)),
        "bboxMin": lo.tolist(),
        "bboxSpan": span.tolist(),
        "volume": [round(float(v), 1) for v in vol],
        "area": [round(float(a), 1) for a in area],
        "h": round(float(np.mean(vol_npz["h"])), 2),
        "hUm": round(float(np.mean(vol_npz["h"])) * upp, 2) if upp else None,
        "volRange": [round(float(vol.min()), 1), round(float(vol.max()), 1)],
        "volRangeUm3": ([round(float(vol.min()) * k3, 0),
                         round(float(vol.max()) * k3, 0)] if k3 else None),
        "volContraction": round(100 * (1 - vol.min() / vol.max()), 2),
        "areaContraction": round(100 * (1 - area.min() / area.max()), 2),
        "payload": b64,
    }
    log(f"  {shape}: 内联 {len(b64)/1024:.0f} KB (base64)")


def export_contour(meta):
    f = np.load(os.path.join(OUT, "contours", "phase_folded.npz"))
    r = f["radius"]
    c = f["centers"]
    meta["contour"] = {
        "nFrames": int(r.shape[0]),
        "nPoints": int(r.shape[1]),
        # 半径以折叠质心为原点，网页按质心 + r(θ) 重建二维轮廓
        "radius": [[round(float(x), 3) for x in row] for row in r],
        "centers": [[round(float(c[k][0]), 2), round(float(c[k][1]), 2)]
                    for k in range(len(c))],
        "rMean": [round(float(x), 3) for x in r.mean(axis=1)],
        "anchors": [int(a) for a in f["anchors"]],
    }
    log(f"  轮廓: {r.shape[0]} 相位 × {r.shape[1]} 点, 质心已导出")


def export_meta(meta):
    ci = json.load(open(os.path.join(OUT, "contours", "cycle_info.json"),
                        encoding="utf-8"))
    keep = ["video", "T", "fps", "size", "polarity", "step", "n_peaks",
            "period_frames", "period_sec", "bpm", "bpm_psd", "f_dominant_hz",
            "freq_resolution_bpm", "n_cycles_available", "cycle_frames",
            "n_cycle_frames", "n_points", "area_min", "area_max",
            "area_modulation", "radius_mean_min", "radius_mean_max",
            "radius_modulation"]
    meta["cycle"] = {k: ci[k] for k in keep if k in ci}
    # 生物检查结论(01 步与 02 步各一份), 网页用来显示可信度
    bio1 = os.path.join(OUT, "contours", "bio_check.json")
    if os.path.exists(bio1):
        meta["bioCycle"] = json.load(open(bio1, encoding="utf-8"))
    bio2 = {}
    for s in ("stretch", "dome", "ellipsoid"):
        p = os.path.join(OUT, "meshes", f"bio_check_{s}.json")
        if os.path.exists(p):
            bio2[s] = json.load(open(p, encoding="utf-8"))
    if bio2:
        meta["bioGeom"] = bio2
    log(f"  周期信息: {meta['cycle']['bpm']:.2f} BPM, "
        f"帧 {meta['cycle']['cycle_frames']}")


def transcode_video(src, dst, vf, fps, crf="23", start=None, frames=None):
    """用 imageio 自带的 ffmpeg 转码。

    `-t` 按源时间截断，输出帧数随重采样取整，时长与相位对不齐；
    改用 `-frames:v` 钉死帧数，只要 fps 取源帧率（152 帧 / 90 fps），
    时长就是 152/90 = 1.68889 s，与相位周期严格相等。
    """
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [exe, "-y", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.6f}"]
    cmd += ["-i", src, "-vf", vf, "-r", str(fps)]
    if frames is not None:
        cmd += ["-frames:v", str(int(frames))]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", crf,
            "-movflags", "+faststart", "-an", dst]
    subprocess.run(cmd, check=True)
    return os.path.getsize(dst)


def export_videos(meta):
    vdir = os.path.join(WEB, "videos")
    os.makedirs(vdir, exist_ok=True)
    ci = meta["cycle"]
    avi = os.path.join(ROOT, ci["video"])
    if not os.path.exists(avi):
        log(f"  ! 源视频不存在，跳过: {avi}")
        return
    fps = float(ci["fps"])
    f0, f1 = ci["cycle_frames"]
    t0 = f0 / fps
    # 40 个相位均匀铺在 [f0, f1) 上，一个周期正好 152 帧。保持源帧率、
    # 钉死 152 帧，时长 = 152/90.0009 = 1.68889 s，与相位周期严格相等；
    # 若降到 60 fps 再按时间截断，会多出 1-2 帧，模型就会越走越偏。
    n_cycle = f1 - f0

    # 裁到细胞团区域（phase_folded 的轮廓质心 + 半径包络，留足边距）
    r = np.asarray(meta["contour"]["radius"])
    c = np.asarray(meta["contour"]["centers"])
    pad = 70
    x0 = int(max(0, np.floor(c[:, 0].min() - r.max() - pad)))
    x1 = int(min(ci["size"][0], np.ceil(c[:, 0].max() + r.max() + pad)))
    y0 = int(max(0, np.floor(c[:, 1].min() - r.max() - pad)))
    y1 = int(min(ci["size"][1], np.ceil(c[:, 1].max() + r.max() + pad)))
    # 宽高取偶数，libx264 要求
    w, h = (x1 - x0) // 2 * 2, (y1 - y0) // 2 * 2
    log(f"  裁切区域 x[{x0},{x0+w}] y[{y0},{y0+h}] -> {w}x{h}")
    meta["crop"] = {"x": x0, "y": y0, "w": w, "h": h}
    meta["fps"] = fps

    crop = f"crop={w}:{h}:{x0}:{y0}"
    p1 = os.path.join(vdir, "cycle.mp4")
    n1 = transcode_video(avi, p1, crop, fps, crf="20",
                         start=t0, frames=n_cycle)
    log(f"  videos/cycle.mp4  {n1/1024/1024:.2f} MB  "
        f"{n_cycle} 帧 @ {fps:.1f} fps = {n_cycle/fps:.3f}s")

    # 整段：缩到 720 宽，保留全部跳动供对照。同样钉死帧数，
    # 否则按时间重采样会多出几帧，播放速度与原始时间轴有 0.4% 偏差。
    p2 = os.path.join(vdir, "full.mp4")
    n_full = int(round(ci["T"] / fps * 30))
    n2 = transcode_video(avi, p2, f"{crop},scale=720:-2", 30, crf="24",
                         frames=n_full)
    log(f"  videos/full.mp4   {n2/1024/1024:.2f} MB  "
        f"{n_full} 帧 @ 30fps = {n_full/30:.3f}s")

    meta["videos"] = {
        "cycle": {"file": "videos/cycle.mp4", "frames": n_cycle,
                  "fps": fps, "seconds": round(n_cycle / fps, 4),
                  "frameRange": [f0, f1]},
        "full": {"file": "videos/full.mp4", "frames": n_full,
                 "fps": 30, "seconds": round(n_full / 30, 3)},
    }


def main():
    os.makedirs(WEB, exist_ok=True)
    meta = {"shapes": {}}
    log("[1/4] 网格数据")
    for s in SHAPES:
        export_shape(s, meta)
    log("[2/4] 二维轮廓")
    export_contour(meta)
    log("[3/4] 周期信息")
    export_meta(meta)
    log("[4/4] 视频转码")
    export_videos(meta)

    out = os.path.join(WEB, "assets", "data.js")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("// 由 src/04_export_web.py 生成，勿手改\n")
        f.write("window.DSH_DATA = ")
        json.dump(meta, f, ensure_ascii=False, separators=(",", ":"))
        f.write(";\n")
    log(f"\n完成: {out}  {os.path.getsize(out)/1024/1024:.2f} MB")


if __name__ == "__main__":
    main()
