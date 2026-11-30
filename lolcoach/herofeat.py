"""候选特征提取（生产版）：给「背景差分闸门 + 霍夫」筛出来的候选算外观特征。

实现要点：所有统计都在候选周围的**局部窗口**里算。早期版本在整帧
367x367 上用 np.mgrid 建掩膜，每个候选要建 8 个全帧布尔数组，单帧耗时
116ms；改成 7r 见方的局部窗口后是 1~2ms 量级（窗口内像素少 100 倍）。

为什么不用单一阈值：单一特征在“白底计时数字 vs 金色描边英雄”上互相矛盾
（实测“差分覆盖率”高的反而是真英雄），所以取一组互补特征交给线性判别器。
"""
from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np


def _local(ref: np.ndarray, mask: np.ndarray, cx: float, cy: float, half: int):
    """取以 (cx,cy) 为中心、边长 2*half+1 的局部窗口，返回 (ref, mask, 原点)。"""
    h, w = ref.shape[:2]
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    side = 2 * half + 1
    sub = np.zeros((side, side, 3), np.uint8)
    smk = np.zeros((side, side), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    dx0, dy0 = max(0, -x0), max(0, -y0)
    cw = min(w - sx0, side - dx0)
    ch = min(h - sy0, side - dy0)
    if cw > 0 and ch > 0:
        sub[dy0:dy0 + ch, dx0:dx0 + cw] = ref[sy0:sy0 + ch, sx0:sx0 + cw]
        smk[dy0:dy0 + ch, dx0:dx0 + cw] = mask[sy0:sy0 + ch, sx0:sx0 + cw]
    return sub, smk, (x0, y0)


def candidate_features(ref: np.ndarray, mask: np.ndarray, cx: float, cy: float,
                       r_typ: float) -> Dict[str, float]:
    half = int(round(1.9 * r_typ)) + 2
    sub, smk, (x0, y0) = _local(ref, mask, cx, cy, half)
    lx, ly = cx - x0, cy - y0

    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    yy, xx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
    d2 = (xx - lx) ** 2 + (yy - ly) ** 2
    inner = d2 <= (0.72 * r_typ) ** 2
    mid = d2 <= r_typ ** 2
    ring = (d2 >= (0.78 * r_typ) ** 2) & (d2 <= (1.18 * r_typ) ** 2)
    outer = (d2 >= (1.35 * r_typ) ** 2) & (d2 <= (1.75 * r_typ) ** 2)

    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    si = S[inner].astype(np.float32)
    vi = V[inner].astype(np.float32)
    hi = H[inner][S[inner] >= 70]
    white = float(((S[inner] < 45) & (V[inner] > 150)).mean())
    hues = int(np.unique((hi.astype(np.int32) // 12).clip(0, 14)).size) if hi.size else 0

    f: Dict[str, float] = {
        "s_mean": float(si.mean()),
        "s_std": float(si.std()),
        "v_mean": float(vi.mean()),
        "v_std": float(vi.std()),
        "white": white,
        "hues": float(hues),
        "ring_s": float(S[ring].astype(np.float32).mean()),
        "outer_s": float(S[outer].astype(np.float32).mean()),
        "ring_s_rel": float(S[ring].astype(np.float32).mean()
                            - S[outer].astype(np.float32).mean()),
        "ring_v_rel": float(V[ring].astype(np.float32).mean()
                            - V[outer].astype(np.float32).mean()),
        "edge_in": float(mag[inner].mean()),
        "edge_mid": float(mag[mid].mean()),
        "mask_cov": float((smk[mid] > 0).mean()),
        "mask_cov_in": float((smk[inner] > 0).mean()),
    }

    # 圆心附近的连通块形状（白色计时数字是细笔画，外接框尺寸/填充率都不同）
    sel = (np.abs(xx - lx) <= 1.6 * r_typ) & (np.abs(yy - ly) <= 1.6 * r_typ)
    bl = (smk > 0) & sel
    if bl.any():
        ys, xs = np.where(bl)
        bw = int(xs.max() - xs.min()) + 1
        bh = int(ys.max() - ys.min()) + 1
        area = float(bl.sum())
        f["blob_area"] = area
        f["blob_fill"] = area / float(max(1, bw * bh))
        f["blob_ar"] = float(bw) / float(max(1, bh))
        f["blob_w"] = float(bw) / r_typ
        f["blob_h"] = float(bh) / r_typ
    else:
        f.update({"blob_area": 0.0, "blob_fill": 0.0, "blob_ar": 0.0,
                  "blob_w": 0.0, "blob_h": 0.0})

    # 8x8 归一化灰度缩略图：把“头像的纹理长什么样”直接交给线性模型。
    # 英雄头像是人物特写（有明暗结构），炮塔徽章/计时数字是平坦色块或细笔画，
    # 这层低分辨率纹理比任何手写统计量都更直接。
    g8 = cv2.resize(cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY), (8, 8),
                    interpolation=cv2.INTER_AREA).astype(np.float32)
    g8 = (g8 - g8.mean()) / (g8.std() + 1e-6)
    for k in range(64):
        f["px%d" % k] = float(g8[k // 8, k % 8])
    return f


FEATURES: List[str] = [
    "s_mean", "s_std", "v_mean", "v_std", "white", "hues",
    "ring_s", "outer_s", "ring_s_rel", "ring_v_rel",
    "edge_in", "edge_mid", "mask_cov", "mask_cov_in",
    "blob_area", "blob_fill", "blob_ar", "blob_w", "blob_h",
] + ["px%d" % k for k in range(64)]


def to_vector(f: Dict[str, float]) -> np.ndarray:
    return np.array([f[k] for k in FEATURES], np.float32)


def ring_team(ref: np.ndarray, cx: float, cy: float, r_typ: float,
              sat_min: int = 90, val_min: int = 70):
    """按描边色相判断阵营，返回 (team, 该色相占比)。"""
    half = int(round(1.3 * r_typ)) + 1
    sub, _m, (x0, y0) = _local(ref, np.zeros(ref.shape[:2], np.uint8), cx, cy, half)
    lx, ly = cx - x0, cy - y0
    yy, xx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
    d2 = (xx - lx) ** 2 + (yy - ly) ** 2
    ring = (d2 >= (0.78 * r_typ) ** 2) & (d2 <= (1.18 * r_typ) ** 2)
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0][ring], hsv[:, :, 1][ring], hsv[:, :, 2][ring]
    hot = (S > sat_min) & (V > val_min)
    if int(hot.sum()) < 8:
        return "unknown", 0.0
    hh = H[hot].astype(np.int32)
    blue = int(((hh >= 95) & (hh <= 135)).sum())
    red = int(((hh <= 12) | (hh >= 168)).sum())
    n = int(hot.sum())
    if blue >= red:
        return "ally", blue / n
    return "enemy", red / n


def patch(ref: np.ndarray, cx: float, cy: float, r_typ: float, sz: int = 32,
          pad: float = 1.9) -> np.ndarray:
    """取归一化候选图块（以圆心为中心，边长 pad*r_typ，缩放到 sz）。"""
    half = int(round(pad * r_typ))
    sub, _m, _o = _local(ref, np.zeros(ref.shape[:2], np.uint8), cx, cy, half)
    return cv2.resize(sub, (sz, sz), interpolation=cv2.INTER_AREA)
