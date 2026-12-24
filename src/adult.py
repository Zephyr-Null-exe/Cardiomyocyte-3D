# -*- coding: utf-8 -*-
"""adult.py — 成年心肌细胞(单个杆状细胞)的专用分割

与 iPSC 细胞簇的区别: 成年心肌细胞是单个长杆状细胞, 内部有清晰横纹
(明场下呈周期性明暗条纹), 背景平滑无纹理。因此分割不用强度阈值,
而用**局部标准差(纹理能量)**: 细胞内有横纹 -> 局部 std 高; 背景平滑
-> 局部 std 低。实测三个视频的纹理对比度: 细胞区 20-30, 背景 2-4,
信噪比远高于强度对比(细胞与背景平均灰度只差 2-4 灰阶)。
"""
import numpy as np
import cv2


# 纹理图的窗口与平滑(经实测选定)
_TEX_WIN = 11
_TEX_SIGMA = 2.0


def texture_map(gray):
    """局部标准差图: 细胞横纹区域高, 平滑背景低。"""
    f = gray.astype(np.float32)
    mu = cv2.blur(f, (_TEX_WIN, _TEX_WIN))
    mu2 = cv2.blur(f * f, (_TEX_WIN, _TEX_WIN))
    lsd = np.sqrt(np.maximum(mu2 - mu * mu, 0.0))
    return cv2.GaussianBlur(lsd, (0, 0), _TEX_SIGMA)


def estimate_threshold(tex_list):
    """
    从若干帧的纹理图估计一个**固定**阈值(不在每帧重新自适应)。

    为什么用固定阈值: 细胞收缩时纹理会局部加密/稀疏, 逐帧百分位阈值会
    跟着漂移, 导致面积信号里混进阈值噪声而不是真实形变。实测逐帧自适应
    阈值下面积调制 14.1%, 而真实形变贡献只有一半左右。
    """
    allv = np.concatenate([t.ravel() for t in tex_list])
    base = float(np.percentile(allv, 40))
    top = float(np.percentile(allv, 99.5))
    return base + 0.35 * (top - base)


def segment_adult(gray, thr, min_frac=0.02, max_frac=0.9):
    """
    单帧分割。返回 (mask, contour) —— contour 为最长外轮廓 (N,2), 无则 None。

    步骤: 纹理图 -> 固定阈值二值化 -> 闭运算(连上横纹间的空隙) ->
          开运算(去孤立纹理点) -> 取最大连通域 -> 填洞 -> 外轮廓。
    """
    tex = texture_map(gray)
    bw = (tex > thr).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k, iterations=4)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k, iterations=2)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    if n <= 1:
        return np.zeros_like(gray, bool), None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[i, cv2.CC_STAT_AREA])
    h, w = gray.shape
    if not (min_frac * h * w <= area <= max_frac * h * w):
        return np.zeros_like(gray, bool), None

    comp = (lab == i).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros_like(gray, bool), None
    c = max(cnts, key=cv2.contourArea)
    solid = np.zeros_like(comp)
    cv2.drawContours(solid, [c], -1, 1, -1)          # 填洞(细胞内部有暗斑)
    return solid.astype(bool), c.reshape(-1, 2)


def estimate_thresholds(tex_list):
    """
    滞后双阈值的两个门限(固定, 不逐帧自适应)。

    为什么需要两个: 单一阈值下, 细胞内部横纹疏密不均, 低纹理区被整块切掉,
    实测 ISO 组的细胞会被切成上下两半。改用"高阈值做种子 + 低阈值连通域生长"
    的滞后(hysteresis)策略后, 边界连续, 且种子仍由高阈值保证不溢出到背景。

    返回 (thr_hi, thr_lo)。
    """
    allv = np.concatenate([t.ravel() for t in tex_list])
    base = float(np.percentile(allv, 40))
    top = float(np.percentile(allv, 99.5))
    return base + 0.45 * (top - base), base + 0.12 * (top - base)


def hysteresis_mask(tex, thr_hi, thr_lo):
    """高阈值种子保留, 低阈值连通域生长。"""
    hi = (tex > thr_hi).astype(np.uint8)
    lo = (tex > thr_lo).astype(np.uint8)
    n, lab = cv2.connectedComponents(lo, 8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[hi > 0])] = True
    keep[0] = False
    return keep[lab]


def segment_adult_v2(gray, thr_hi, thr_lo, close_k=13, close_it=3):
    """
    滞后双阈值的单帧分割(成年心肌细胞主流程用这个)。

    步骤: 纹理图 -> 滞后双阈值 -> 闭运算(13x13, 3 次, 连上横纹间空隙) ->
          **与低阈值重新求交** -> 开运算 -> 取最大连通域 -> 外轮廓重绘实心掩膜。

    为什么闭运算之后还要再与一次低阈值: 闭运算会把掩膜向外膨胀到相邻的
    低纹理区(背景或细胞边缘的模糊过渡带), 实测 CTR 底边因此多出 ~100 列、
    面积多 3000 px, 且边界会随帧漂移。再与 `tex > thr_lo` 求交, 把膨胀出来的
    部分切回去, 边界就重新落在真实纹理边界上——三组的触边列数分别从
    152/281 降到 13/198(CTR)、0/0(ISO、VERA)。
    """
    tex = texture_map(gray)
    m = hysteresis_mask(tex, thr_hi, thr_lo).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=close_it)
    m = m & (tex > thr_lo).astype(np.uint8)
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k2, iterations=1)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return np.zeros_like(gray, bool)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = (lab == i).astype(np.uint8)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros_like(gray, bool)
    c = max(cnts, key=cv2.contourArea)
    solid = np.zeros_like(comp)
    cv2.drawContours(solid, [c], -1, 1, -1)
    return solid.astype(bool)


def principal_axes(mask):
    """
    主轴长宽(像素)。返回 dict 或 None。

    用主成分分析定长/短轴方向。长度取**全投影跨度**(最长像素到最短像素),
    而不是分位数跨度: 半宽剖面的 s 轴要精确覆盖细胞两端, 用分位数会把两端
    3–4% 的钝圆头切掉, 剖面在 s=0/1 处凭空出现 30–50 px 的半宽跳变。
    掩膜经过闭运算+开运算, 边界已平滑, 极值不会被单个噪声像素带偏
    (实测全跨度只比分位数跨度大 3–4%)。
    """
    yy, xx = np.nonzero(mask)
    if yy.size < 10:
        return None
    pts = np.column_stack([xx, yy]).astype(np.float64)
    c = pts.mean(axis=0)
    q = pts - c
    w, v = np.linalg.eigh(np.cov(q.T))
    major = v[:, int(np.argmax(w))]
    minor = v[:, int(np.argmin(w))]
    pm, pn = q @ major, q @ minor
    L = float(pm.max() - pm.min())
    W = float(pn.max() - pn.min())
    return dict(L=L, W=W, center=c, major=major, minor=minor,
                L_pct=float(np.percentile(pm, 99.5) - np.percentile(pm, 0.5)),
                W_pct=float(np.percentile(pn, 99.5) - np.percentile(pn, 0.5)),
                angle=float(np.degrees(np.arctan2(major[1], major[0]))))


def star_metric(mask, center=None):
    """
    衡量轮廓对质心是否为星形(单值 r(θ))。

    返回 (star_frac, n_multi) —— star_frac 为"该角度只穿过边界一次"的
    角度占比; n_multi 为出现多次穿越的角度箱数。三维建模用的 r(θ) 表示
    要求 star_frac 高, 否则射线多次穿边界, 压成单值会把凹口拉成弦。
    """
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return 0.0, 0
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float)
    if center is None:
        center = c.mean(axis=0)
    n_theta = 256
    theta = np.linspace(-np.pi, np.pi, n_theta + 1)[:-1]
    d = np.diff(np.vstack([c, c[:1]]), axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])
    if s[-1] <= 0:
        return 0.0, n_theta
    dense = 4000
    su = np.linspace(0, s[-1], dense + 1)[:-1]
    xs = np.interp(su, s, np.append(c[:, 0], c[0, 0]))
    ys = np.interp(su, s, np.append(c[:, 1], c[0, 1]))
    rel = np.column_stack([xs, ys]) - center
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    bins = np.digitize(ang, theta - np.pi / n_theta) % n_theta
    counts = np.bincount(bins, minlength=n_theta)
    # 每个角度箱里点数远超平均, 说明射线多次穿边界(有凹口)
    expected = dense / n_theta
    n_multi = int((counts > 2.2 * expected).sum())
    return float(1.0 - n_multi / n_theta), n_multi
