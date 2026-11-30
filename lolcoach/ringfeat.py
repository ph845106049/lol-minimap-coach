"""环形特征：候选的**中心精修**与**径向剖面**判别特征。

为什么需要重启一轮特征工程
--------------------------
阶段一/二的 ring 后端用「8 扇区队色覆盖率」当唯一判据，问题是：
    1. 它只认红/蓝，白色/金色描边的自己人直接漏掉；
    2. 队色掩膜对「饱和的红棕爪印」「蓝色装饰环链」没有区分力；
    3. 霍夫圆给的中心常差 2-3px，环只有 2-3px 厚，采样一错位覆盖率就塌到 0。

但在 4x 放大图上看，英雄图标和所有干扰项的区别是**物理层面**的：
英雄图标 = 圆形头像盘 + 一圈**亮度明显高于内外两侧**的闭合描边。
塔是盾形（底宽顶尖）、野怪爪印无环、装饰环链内部是镂空图案、地形无环。

所以这里换判据，全部围绕「环」这件事本身：
    ring_lum      环带亮度中位数（描边应该比周围亮）
    ring_contrast ring_lum - 0.5*(内盘亮度 + 外圈亮度)
    ring_closure  48 个角度上的环亮度，低分位/中位——盾形、断弧过不了
    ring_sharp    环内外亮度过渡的陡峭度（真描边是 1-2px 硬边）
    core_*        内盘（0.62r）的纹理与人像特征

中心精修：在 ±0.35r 的偏移 × 0.82~1.22r 的半径网格上，最大化 ring_contrast。
"""
from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np

N_ANG = 48
_INV = 128.0


def _samples(gray: np.ndarray, cx: float, cy: float, radii: np.ndarray,
             n_ang: int = N_ANG) -> np.ndarray:
    """在若干半径上取 n_ang 个角度的灰度，返回 (len(radii), n_ang)。"""
    h, w = gray.shape[:2]
    ang = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    xs = np.clip((cx + radii[:, None] * ca[None, :]).astype(np.int32), 0, w - 1)
    ys = np.clip((cy + radii[:, None] * sa[None, :]).astype(np.int32), 0, h - 1)
    return gray[ys, xs].astype(np.float32)


def _disk_mean(gray: np.ndarray, cx: float, cy: float, r: float) -> float:
    h, w = gray.shape[:2]
    x0, x1 = max(0, int(cx - r)), min(w, int(cx + r) + 1)
    y0, y1 = max(0, int(cy - r)), min(h, int(cy + r) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    sub = gray[y0:y1, x0:x1].astype(np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    return float(sub[m].mean()) if m.any() else 0.0


def ring_response(gray: np.ndarray, cx: float, cy: float, r: float) -> float:
    """环响应：描边亮度 - 内外两侧平均亮度，用 128 归一。"""
    band = _samples(gray, cx, cy, np.array([r * 0.96, r, r * 1.04]), 36)
    ring = float(np.median(band))
    inner = _disk_mean(gray, cx, cy, r * 0.62)
    outer = float(np.median(_samples(gray, cx, cy, np.array([r * 1.5]), 36)))
    return (ring - 0.5 * (inner + outer)) / _INV


def refine(gray: np.ndarray, x: float, y: float, r: float,
           search: float = 0.35, n_pos: int = 5, n_rad: int = 3
           ) -> Tuple[float, float, float, float]:
    """中心/半径精修：在 ±search*r 位置 × 半径上最大化环响应。

    返回 (x, y, r, resp)。n_pos/n_rad 用于在批量导出时降档换速度。
    """
    best = (-9.9, x, y, r)
    off = np.linspace(-search, search, n_pos) * r if n_pos > 1 else np.array([0.0])
    rs_list = (np.linspace(0.88, 1.12, n_rad) if n_rad > 1 else np.array([1.0]))
    for dy in off:
        for dx in off:
            for rs in rs_list:
                rr = r * rs
                v = ring_response(gray, x + dx, y + dy, rr)
                if v > best[0]:
                    best = (v, x + dx, y + dy, rr)
    return best[1], best[2], best[3], best[0]


def features(patch_gray: np.ndarray, patch_hsv: np.ndarray,
             cx: float, cy: float, r: float) -> Dict[str, float]:
    """在**已精修**的中心/半径上取判别特征。patch 以 (cx,cy) 为中心。"""
    g = patch_gray.astype(np.float32)
    # ---- 环
    band = _samples(g, cx, cy, np.array([r * 0.96, r, r * 1.04]), N_ANG)
    per_ang = band.max(axis=0)                    # 每个角度取最亮一圈
    ring_lum = float(np.median(per_ang))
    ring_lo = float(np.percentile(per_ang, 15))    # 盾形/断弧会有大量暗角度
    ring_std = float(per_ang.std())
    inner = _disk_mean(g, cx, cy, r * 0.62)
    outer = float(np.median(_samples(g, cx, cy, np.array([r * 1.5]), 36)))
    # ---- 过渡陡峭度：环外 1.28r 与环内 0.78r 的亮度差
    near_in = float(np.median(_samples(g, cx, cy, np.array([r * 0.78]), 36)))
    near_out = float(np.median(_samples(g, cx, cy, np.array([r * 1.28]), 36)))
    sharp = (near_in + near_out) / 2.0 - ring_lum   # 环比紧邻两侧亮多少（正=亮环）

    # ---- 内盘（人像区）纹理
    h, w = g.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    core = (xx - cx) ** 2 + (yy - cy) ** 2 <= (r * 0.62) ** 2
    n_core = max(1, int(core.sum()))
    cg = g[core]
    core_mean = float(cg.mean())
    core_std = float(cg.std())
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    core_grad = float(np.hypot(gx, gy)[core].mean())
    hs = patch_hsv[:, :, 1][core].astype(np.float32)
    hv = patch_hsv[:, :, 2][core].astype(np.float32)
    hh = patch_hsv[:, :, 0][core]
    hot = hh[hs >= 70]
    core_hue_bins = int(np.unique((hot.astype(np.int32) // 10).clip(0, 17)).size) if hot.size else 0
    # 内盘的“暗/平”比例：眼位环、镂空装饰的核是空的
    flat = ((hs < 60) | (hv < 50)).mean()

    # ---- 人像 vs 图形：梯度方向熵 / 色相熵 / 主色独占度
    # 英雄头像是“照片”，边缘朝各个方向都有；塔徽章/数字/盾形是“图形”，
    # 梯度方向集中在少数几个角度上——这是二者最本质的差别。
    gc = np.hypot(gx, gy)[core]
    ang = np.arctan2(gy[core], gx[core])
    strong = gc > max(12.0, float(np.percentile(gc, 60)))
    if strong.sum() >= 12:
        bins = ((ang[strong] + np.pi) / (2 * np.pi) * 12).astype(np.int32).clip(0, 11)
        hist = np.bincount(bins, minlength=12).astype(np.float32)
        ph = hist / hist.sum()
        gdir_ent = float(-(ph[ph > 0] * np.log2(ph[ph > 0])).sum() / np.log2(12))
    else:
        gdir_ent = 0.0
    # 色相熵（18 分箱）：人像肤色/发色/衣色 → 分布宽；纯色塔 → 尖峰
    hb = (hh.astype(np.int32) // 10).clip(0, 17)
    hh_hist = np.bincount(hb, minlength=18).astype(np.float32)
    if hh_hist.sum() > 0:
        phh = hh_hist / hh_hist.sum()
        hue_ent = float(-(phh[phh > 0] * np.log2(phh[phh > 0])).sum() / np.log2(18))
        top_hue = float(phh.max())
    else:
        hue_ent, top_hue = 0.0, 1.0

    return {
        "gdir_ent": round(gdir_ent, 3),
        "hue_ent": round(hue_ent, 3),
        "top_hue": round(top_hue, 3),
        "ring_lum": round(ring_lum, 1),
        "ring_lo": round(ring_lo, 1),
        "ring_std": round(ring_std, 1),
        "ring_contrast": round(ring_lum - 0.5 * (inner + outer), 1),
        "ring_sharp": round(sharp, 1),
        "ring_cov": round(ring_lo / max(1.0, ring_lum), 3),   # 角向闭合度
        "core_mean": round(core_mean, 1),
        "core_std": round(core_std, 1),
        "core_grad": round(core_grad, 1),
        "core_hue_bins": core_hue_bins,
        "core_flat": round(float(flat), 3),
        # 环与内盘的亮度比：英雄头像内盘通常比环暗（环是亮描边）
        "io_ratio": round(ring_lum / max(1.0, inner), 3),
        "n_core": n_core,
    }


def extract(crop_bgr: np.ndarray, x: float, y: float, r: float,
            do_refine: bool = True) -> Tuple[Dict[str, float], Tuple[float, float, float]]:
    """对外主入口：返回 (特征 dict, 精修后的 (x,y,r))。"""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    if do_refine:
        x, y, r, _ = refine(gray, x, y, r)
    pad = int(np.ceil(r * 1.8)) + 2
    H, W = gray.shape[:2]
    x0, y0 = int(x) - pad, int(y) - pad
    x1, y1 = x0 + 2 * pad, y0 + 2 * pad
    # 贴边候选补边，保持坐标系不变
    gp = np.zeros((2 * pad, 2 * pad), np.float32)
    hp = np.zeros((2 * pad, 2 * pad, 3), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(W, x1), min(H, y1)
    if sx1 > sx0 and sy1 > sy0:
        gp[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = gray[sy0:sy1, sx0:sx1]
        hp[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = hsv[sy0:sy1, sx0:sx1]
    f = features(gp, hp, x - x0, y - y0, r)
    return f, (x, y, r)
