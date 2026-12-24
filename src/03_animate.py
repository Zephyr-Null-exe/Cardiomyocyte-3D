# -*- coding: utf-8 -*-
"""
03_animate.py — 实践要求③
完成收缩舒张动画及旋转缩放, 与原视频对照。

输出 (output/):
  animation_3d_{shape}.mp4    3D 跳动动画: 3 个完整周期, 相机环绕旋转,
                             收缩期推近/舒张期拉远, 与原视频等速同步
  comparison_{shape}.mp4      对照视频: 左=原显微视频帧+轮廓, 右=同步 3D 模型
  stills_{shape}/             若干相位静帧 (报告插图)

交互模式 (--interactive): 打开 pyvista 窗口, 鼠标自由旋转/缩放,
                          下方滑杆控制跳动相位。
"""
import argparse
import os
import sys

if hasattr(sys.stdout, "reconfigure"):   # Windows 控制台编码适配
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import cv2
import pyvista as pv
import imageio.v2 as imageio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CYCLE_LOOPS = 3          # 动画包含的完整周期数
ORBIT_DEG = 300.0        # 整个动画中相机环绕角度
EL_MIN, EL_MAX = 14.0, 34.0   # 相机俯仰角范围(度)
ZOOM_AMP = 0.10          # 收缩期推近幅度


def read_frames(path, idx):
    """只读取指定的帧号(避免把整段高分辨率视频读进内存)。"""
    want = sorted(set(int(i) for i in idx))
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"无法打开视频: {path}")
    out, t = {}, 0
    tmax = want[-1]
    while t <= tmax:
        ok, frame = cap.read()
        if not ok:
            break
        if t in want:
            out[t] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        t += 1
    cap.release()
    missing = [t for t in want if t not in out]
    if missing:
        raise RuntimeError(f"以下帧读取失败: {missing[:5]}")
    return out


def make_animation(video_path, shape, interactive=False, out="output",
                   window=760):
    mesh_dir = os.path.join(out, "meshes")
    pts_data = np.load(os.path.join(mesh_dir, f"points_{shape}.npz"))
    points_all = pts_data["points"]
    t_cyc = pts_data["t_cyc"]
    f0, f1 = int(pts_data["f0"]), int(pts_data["f1"])
    fps_orig = float(pts_data["fps"])
    N = len(points_all)

    template = pv.read(os.path.join(mesh_dir, f"mesh_{shape}_frame000.vtk"))
    vol_data = np.load(os.path.join(mesh_dir, f"volumes_{shape}.npz"))
    vols = np.asarray(vol_data["volume"], dtype=float)
    v_norm = (vols - vols.min()) / (vols.max() - vols.min() + 1e-9)

    cycle_sec = (f1 - f0) / fps_orig
    out_fps = float(np.clip(N / cycle_sec, 15.0, 60.0))
    print(f"形状假设 {shape}: 原始周期 {cycle_sec:.3f} s, "
          f"{N} 帧/周期 -> 输出 {out_fps:.1f} fps")

    # ---------------- 交互模式
    if interactive:
        pl = pv.Plotter(window_size=(window, window))
        pl.set_background("white")
        actor = pl.add_mesh(template.copy(deep=True), color="#d9534f",
                            smooth_shading=True, specular=0.35,
                            specular_power=25)
        pl.add_axes(line_width=2)
        pl.add_text(f"3D model ({shape})", position="upper_left",
                    font_size=12, color="black")

        def update(k):
            actor.mapper.dataset.points = points_all[k].copy()
            pl.render()

        update(N // 2)
        pl.add_slider_widget(lambda v: update(int(v)), [0, N - 1],
                             value=N // 2, title="phase",
                             pointa=(0.15, 0.06), pointb=(0.85, 0.06))
        pl.add_text("left-drag: rotate | wheel: zoom | slider: phase",
                    position="lower_left", font_size=10, color="gray")
        pl.show()
        pl.close()
        return

    # ---------------- 离屏渲染
    pl = pv.Plotter(window_size=(window, window), off_screen=True)
    pl.set_background("white")
    actor = pl.add_mesh(template.copy(deep=True), color="#d9534f",
                        smooth_shading=True, specular=0.35,
                        specular_power=25)
    pl.add_axes(line_width=2)
    pl.add_text(f"3D model ({shape}) | iPSC-CM beating",
                position="upper_left", font_size=11, color="black")

    center = np.asarray(template.center, float)
    radius0 = 2.05 * float(template.length)

    def camera_pose(i_out, n_out, k):
        """球坐标环绕 + 俯仰摆动 + 收缩期推近。"""
        az = np.radians(25.0 + ORBIT_DEG * (i_out / max(n_out - 1, 1)))
        el = np.radians(EL_MIN + (EL_MAX - EL_MIN) *
                        (0.5 + 0.5 * np.sin(2 * np.pi * i_out / n_out)))
        r = radius0 * (1.0 - ZOOM_AMP * v_norm[k])
        pl.camera.position = (center[0] + r * np.cos(el) * np.cos(az),
                              center[1] + r * np.cos(el) * np.sin(az),
                              center[2] + r * np.sin(el))
        pl.camera.focal_point = tuple(center)
        pl.camera.up = (0, 0, 1)

    def update(k):
        actor.mapper.dataset.points = points_all[k].copy()
        pl.render()

    n_out = N * CYCLE_LOOPS
    still_dir = os.path.join(out, f"stills_{shape}")
    os.makedirs(still_dir, exist_ok=True)
    frames_rgb = []
    still_marks = {0: "舒张期", N // 4: "收缩中期", N // 2: "收缩期",
                   3 * N // 4: "舒张中期"}
    for i_out in range(n_out):
        k = i_out % N
        update(k)
        camera_pose(i_out, n_out, k)
        img = pl.screenshot(return_img=True)
        frames_rgb.append(img)
        if i_out < N and k in still_marks:
            cv2.imwrite(os.path.join(still_dir, f"phase{k:02d}.png"),
                        cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    pl.close()

    anim_path = os.path.join(out, f"animation_3d_{shape}.mp4")
    imageio.mimsave(anim_path, frames_rgb, fps=out_fps, codec="libx264",
                    quality=8, macro_block_size=8)
    print(f"  3D 动画 -> {anim_path} ({len(frames_rgb)} 帧)")

    # ---------------- 与原视频对照
    print("  生成对照视频 …")
    cont = np.load(os.path.join(out, "contours", "phase_folded.npz"))
    pts_cyc = cont["pts"]
    frames_gray = read_frames(video_path, t_cyc)

    # 左侧只裁出细胞所在区域(带边距), 否则 1600x1200 视野里细胞只占很小一角
    pad = 60
    x0 = int(np.floor(pts_cyc[:, :, 0].min())) - pad
    x1 = int(np.ceil(pts_cyc[:, :, 0].max())) + pad
    y0 = int(np.floor(pts_cyc[:, :, 1].min())) - pad
    y1 = int(np.ceil(pts_cyc[:, :, 1].max())) + pad
    fh, fw = frames_gray[int(t_cyc[0])].shape
    x0, x1 = max(0, x0), min(fw, x1)
    y0, y1 = max(0, y0), min(fh, y1)
    print(f"  对照视频左侧裁剪: x[{x0},{x1}] y[{y0},{y1}] "
          f"({x1-x0}x{y1-y0} of {fw}x{fh})")

    comp = []
    for i_out in range(n_out):
        k = i_out % N
        t = int(t_cyc[k])
        left = cv2.cvtColor(frames_gray[t][y0:y1, x0:x1], cv2.COLOR_GRAY2RGB)
        cv2.polylines(left, [pts_cyc[k].astype(np.int32) - [x0, y0]], True,
                      (0, 255, 0), 2)
        h_l, w_l = left.shape[:2]
        cv2.putText(left, f"original video  frame {t}", (8, h_l - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        right = frames_rgb[i_out]
        scale = h_l / right.shape[0]
        right = cv2.resize(right, (int(right.shape[1] * scale), h_l),
                           interpolation=cv2.INTER_AREA)
        # 右侧标题由 pyvista 的 add_text 绘制, 这里不再重复叠加
        comp.append(np.hstack([left, right]))
    comp_path = os.path.join(out, f"comparison_{shape}.mp4")
    imageio.mimsave(comp_path, comp, fps=out_fps, codec="libx264",
                    quality=8, macro_block_size=8)
    print(f"  对照视频 -> {comp_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?",
                    default="9-D2-2_2026-10-18-110618-0000.avi")
    ap.add_argument("--shape", default="ellipsoid",
                    choices=["stretch", "dome", "ellipsoid", "all"])
    ap.add_argument("--interactive", action="store_true",
                    help="交互窗口模式(旋转/缩放/滑杆)")
    ap.add_argument("--out", default="output")
    ap.add_argument("--window", type=int, default=760)
    args = ap.parse_args()
    shapes = (["stretch", "dome", "ellipsoid"] if args.shape == "all"
              else [args.shape])
    for s in shapes:
        make_animation(args.video, s, interactive=args.interactive,
                       out=args.out, window=args.window)


if __name__ == "__main__":
    main()
