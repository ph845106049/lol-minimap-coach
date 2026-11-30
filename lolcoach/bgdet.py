"""时域中位数背景检测器（生产版）。

原理
----
小地图是**静态渲染**：地图底图、炮塔、野怪营地图标、装饰、文字在整局里
位置固定。因此取一段录像逐像素的中位数，就得到一张“纯背景图”。对当前帧做

    mask = |frame - bg| > thr

只剩「此刻覆盖在地图上的动态元素」——英雄图标是其中最主要的成分
（另有少量噪声：视野渐变、野怪计时、眼位、信号标记）。

这比在灰度图上做霍夫圆强得多：霍夫会把炮塔徽章、蓝色菱形装饰、
野怪爪印都当成圆，而这些东西在背景里，差分后为 0，直接消失。

对齐
----
ROILocator 给出的框在真实 HUD 上会有 5~8px 抖动（把侧条/外框算进来），
裁剪没有缩放、只有平移，所以用相位相关求亚像素平移后对齐即可。

用法（离线）：见 main.py 的 accept --backend bg。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Blob:
    cx: float
    cy: float
    r: float              # 等效半径 sqrt(area/pi)
    area: int
    x: int
    y: int
    w: int
    h: int
    fill: float           # 面积/外接框面积，圆形≈0.785
    parts: List[tuple] = None    # 拆分后的 (cx, cy, r) 列表

    def to_dict(self) -> dict:
        return {"cx": round(self.cx, 1), "cy": round(self.cy, 1),
                "r": round(self.r, 2), "area": self.area,
                "x": self.x, "y": self.y, "w": self.w, "h": self.h,
                "fill": round(self.fill, 3),
                "parts": [[round(v, 1) for v in p] for p in (self.parts or [])]}


def split_peaks(comp: np.ndarray, r_typ: float,
                core_frac: float = 0.72, merge_frac: float = 1.15) -> List[tuple]:
    """把一块连通区域拆成若干个「图标大小」的圆。

    两个英雄并排/重叠时，差分遮罩会连成一团。图标是等大的圆，对遮罩做
    距离变换后，每个圆心附近形成一个高度约等于图标半径的“脊”。

    注意要取**脊的连通块质心**而不是逐像素局部极大：图标带描边和光晕，
    遮罩比圆盘更宽，逐像素取极大沿脊会冒出 3~4 个伪圆心（实测过）。
    """
    if comp.size == 0:
        return []
    dt = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
    if float(dt.max()) < 2.0:
        return []
    ridge = (dt >= max(2.0, core_frac * r_typ)).astype(np.uint8)
    n, lab, st, ce = cv2.connectedComponentsWithStats(ridge, 8)
    cand = []
    for i in range(1, n):
        ys, xs = np.where(lab == i)
        if xs.size < 3:
            continue
        cand.append((float(ce[i][0]), float(ce[i][1]), float(dt[ys, xs].mean())))
    cand.sort(key=lambda t: -t[2])
    keep: List[tuple] = []
    for (cx, cy, rv) in cand:
        if any(np.hypot(cx - kx, cy - ky) < merge_frac * r_typ
               for (kx, ky, _r) in keep):
            continue
        keep.append((cx, cy, rv))
    return keep


class BgDetector:
    """背景差分检测器。bg 为参考背景（BGR uint8）。"""

    def __init__(self, bg: np.ndarray, bg_origin=(0, 0), thr: float = 42.0,
                 min_area: int = 110, max_area: int = 12000,
                 min_fill: float = 0.30, search: int = 12, split: bool = True,
                 r_typ: float = 0.030, bg_std: Optional[np.ndarray] = None,
                 std_k: float = 2.2, std_cap: float = 3.0):
        self.bg = bg
        self.bg_origin = (int(bg_origin[0]), int(bg_origin[1]))
        # 逐像素自适应阈值：河道水流动画、视野渐变会让某些像素长期抖动，
        # 用固定阈值会把它们当成目标。用同一批样本的时域标准差做底噪，
        # 阈值取 max(thr, std_k*std)，并设上限避免把真目标也一起放宽。
        if bg_std is None:
            self.thr_map = None
        else:
            self.thr_map = np.minimum(
                np.maximum(float(thr), std_k * bg_std.astype(np.float32)),
                float(std_cap) * float(thr)).astype(np.float32)
            self.thr_map = cv2.GaussianBlur(self.thr_map, (5, 5), 0)
        self.thr = float(thr)
        self.min_area = int(min_area)
        self.max_area = int(max_area)
        self.min_fill = float(min_fill)
        self.search = int(search)
        self.split = bool(split)
        self.r_typ = float(r_typ)
        h, w = bg.shape[:2]
        self.size = (w, h)
        self._bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self._bg_half = cv2.resize(self._bg_gray, (w // 2, h // 2),
                                   interpolation=cv2.INTER_AREA)
        self._shift_cache: Dict[tuple, Tuple[float, float]] = {}

    # ---------------- 对齐 ----------------
    def shift_for(self, origin) -> Tuple[float, float]:
        """由裁剪原点直接算出对齐平移（精确，无需搜索）。

        所有裁剪都取自同一块静止的屏幕区域，因此两个裁剪的内容只差一个
        平移，大小恰好等于两者原点之差。这比相位相关/搜索可靠得多：
        ROI 的抖动本身就是“原点变了”，直接读原点即可。
        """
        return (float(self.bg_origin[0] - origin[0]),
                float(self.bg_origin[1] - origin[1]))

    def estimate_shift(self, crop: np.ndarray, key: Optional[tuple] = None
                       ) -> Tuple[float, float]:
        """求 crop 内容相对 bg 的平移 (dx, dy)，满足 p_ref = p_crop - (dx, dy)。

        用最小绝对差直接搜索，而不是相位相关：相位相关的正负号约定容易
        搞反，而这里对错只差一个符号，错了会让整张图对不上却“看起来正常”。
        偏移量只会由 ROI 抖动产生（≤10px），按 ROI 缓存后只算一次。
        """
        if key is not None and key in self._shift_cache:
            return self._shift_cache[key]
        w, h = self.size
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gh = cv2.resize(g, (max(2, int(round(g.shape[1] / 2))),
                            max(2, int(round(g.shape[0] / 2)))),
                        interpolation=cv2.INTER_AREA)
        # 参考模板取背景中央一块，留出搜索余量
        m = 24
        t = self._bg_half[m:h // 2 - m, m:w // 2 - m]
        th, tw = t.shape
        best = (1e18, 0, 0)
        s = self.search
        for dy in range(-s, s + 1):
            y0 = m + dy // 2
            if y0 < 0 or y0 + th > gh.shape[0]:
                continue
            for dx in range(-s, s + 1):
                x0 = m + dx // 2
                if x0 < 0 or x0 + tw > gh.shape[1]:
                    continue
                v = float(np.abs(gh[y0:y0 + th, x0:x0 + tw] - t).mean())
                if v < best[0]:
                    best = (v, dx, dy)
        # 全分辨率精修（±2）
        _, bdx, bdy = best
        bb = (best[0], 2 * bdx, 2 * bdy)
        bt = self._bg_gray[2 * m:2 * m + 2 * th, 2 * m:2 * m + 2 * tw]
        for dy in range(2 * bdy - 3, 2 * bdy + 4):
            y0 = 2 * m + dy
            if y0 < 0 or y0 + bt.shape[0] > g.shape[0]:
                continue
            for dx in range(2 * bdx - 3, 2 * bdx + 4):
                x0 = 2 * m + dx
                if x0 < 0 or x0 + bt.shape[1] > g.shape[1]:
                    continue
                v = float(np.abs(g[y0:y0 + bt.shape[0], x0:x0 + bt.shape[1]] - bt).mean())
                if v < bb[0]:
                    bb = (v, dx, dy)
        out = (float(bb[1]), float(bb[2]))
        if key is not None:
            self._shift_cache[key] = out
        return out

    def to_ref(self, crop: np.ndarray, shift: Optional[Tuple[float, float]] = None
               ) -> np.ndarray:
        """把 crop 平移对齐到 bg 坐标系（输出与 bg 同尺寸）。"""
        w, h = self.size
        if shift is None:
            dx, dy = self.estimate_shift(crop)
        else:
            dx, dy = shift
        M = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], np.float32)
        return cv2.warpAffine(crop, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT)

    # ---------------- 检测 ----------------
    def detect(self, crop: np.ndarray, shift: Optional[Tuple[float, float]] = None
               ) -> List[Blob]:
        ref = self.to_ref(crop, shift)
        d = np.abs(ref.astype(np.int16) - self.bg.astype(np.int16)).sum(axis=2)
        if self.thr_map is None:
            m = (d > self.thr).astype(np.uint8) * 255
        else:
            m = (d > self.thr_map).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, _lab, st, ce = cv2.connectedComponentsWithStats(m, 8)
        out: List[Blob] = []
        for i in range(1, n):
            a = int(st[i, cv2.CC_STAT_AREA])
            if a < self.min_area or a > self.max_area:
                continue
            bw = int(st[i, cv2.CC_STAT_WIDTH])
            bh = int(st[i, cv2.CC_STAT_HEIGHT])
            fill = a / float(max(1, bw * bh))
            if fill < self.min_fill:
                continue
            b = Blob(cx=float(ce[i][0]), cy=float(ce[i][1]),
                     r=float(np.sqrt(a / np.pi)), area=a,
                     x=int(st[i, cv2.CC_STAT_LEFT]),
                     y=int(st[i, cv2.CC_STAT_TOP]), w=bw, h=bh, fill=fill)
            if self.split:
                comp = (_lab == i).astype(np.uint8) * 255
                b.parts = split_peaks(comp, self.r_typ * _S_OF(self.bg))
            out.append(b)
        return out

    def diff(self, ref: np.ndarray) -> np.ndarray:
        return np.abs(ref.astype(np.int16) - self.bg.astype(np.int16)).sum(axis=2)

    def mask_from(self, d: np.ndarray, scale: float = 1.0) -> np.ndarray:
        if self.thr_map is None:
            m = (d > self.thr * scale).astype(np.uint8) * 255
        else:
            m = (d > self.thr_map * scale).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return m

    def mask(self, crop: np.ndarray, shift: Optional[Tuple[float, float]] = None
             ) -> np.ndarray:
        ref = self.to_ref(crop, shift)
        d = np.abs(ref.astype(np.int16) - self.bg.astype(np.int16)).sum(axis=2)
        if self.thr_map is None:
            m = (d > self.thr).astype(np.uint8) * 255
        else:
            m = (d > self.thr_map).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return m


def disk_vote(mask: np.ndarray, r_typ: float, thr_frac: float = 0.55,
              min_dist: float | None = None) -> List[tuple]:
    """等大圆的圆心投票：把遮罩与半径 r_typ 的圆盘做相关，峰值即圆心。

    比“距离变换取局部极大”稳：图标带描边/光晕，遮罩比圆盘略大，
    距离变换会在圆脊上冒出多个极大；而圆盘相关只在一个位置取到最大值。
    两个英雄重叠成一团时，只要各自圆盘覆盖够多，仍会出现两个峰。
    """
    m = (mask > 0).astype(np.float32)
    r = max(3, int(round(0.88 * r_typ)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = ((xx * xx + yy * yy) <= r * r).astype(np.float32)
    resp = cv2.filter2D(m, -1, disk / disk.sum())
    dil = cv2.dilate(resp, np.ones((3, 3), np.float32))
    peaks = (resp >= thr_frac) & (resp >= dil - 1e-6)
    ys, xs = np.where(peaks)
    cand = sorted([(float(x), float(y), float(resp[y, x]))
                   for y, x in zip(ys, xs)], key=lambda t: -t[2])
    md = (min_dist or 1.05 * r_typ)
    out: List[tuple] = []
    for (cx, cy, v) in cand:
        if any(np.hypot(cx - kx, cy - ky) < md for (kx, ky, _v) in out):
            continue
        out.append((cx, cy, v))
    return out


def propose(ref: np.ndarray, mask: np.ndarray, r_typ: float, hough_k: float,
            snap: bool = True, nms: float = 1.0) -> List[Tuple[float, float, float]]:
    """在差分遮罩内给出候选圆心：霍夫提名 + 圆盘投票吸附 + 去重。

    抽成公共函数是为了保证**训练数据与线上完全同源**：早先训练集用霍夫
    原始圆心、线上用吸附后的圆心，同一批样本在训练时的输入分布和推理时
    不一致，模型在线上就会系统性偏低。
    """
    S = float(min(ref.shape[:2]))
    gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    rmin = max(6, int(round(0.024 * S)))
    rmax = max(rmin + 3, int(round(0.062 * S)))
    cc = cv2.HoughCircles(cv2.medianBlur(gray, 3), cv2.HOUGH_GRADIENT, dp=1.2,
                          minDist=max(8, int(0.8 * rmin)), param1=90,
                          param2=max(8.0, hough_k * S),
                          minRadius=rmin, maxRadius=rmax)
    md = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    rows = []
    for x, y, r in ([] if cc is None else cc[0]):
        xi, yi = int(round(x)), int(round(y))
        if 0 <= yi < md.shape[0] and 0 <= xi < md.shape[1] and md[yi, xi] > 0:
            rows.append((float(x), float(y), float(r)))
    if snap and rows:
        peaks = disk_vote(mask, r_typ)
        snapped = []
        for (x, y, r) in rows:
            best, bd = None, 1.25 * r_typ
            for (px, py, _v) in peaks:
                d = float(np.hypot(x - px, y - py))
                if d < bd:
                    best, bd = (px, py), d
            snapped.append((best[0], best[1], r_typ) if best else (x, y, r))
        rows = snapped
    rows.sort(key=lambda c: -c[2])
    keep: List[Tuple[float, float, float]] = []
    for c in rows:
        if any(np.hypot(c[0] - k[0], c[1] - k[1]) < nms * r_typ for k in keep):
            continue
        keep.append(c)
    return keep


def _S_OF(bg: np.ndarray) -> float:
    return float(min(bg.shape[:2]))


def _fit(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """把 img 居中放到 size（裁或补）——使两个数组尺寸一致。"""
    w, h = size
    ih, iw = img.shape[:2]
    out = np.zeros((h, w) + img.shape[2:], img.dtype)
    x0 = (iw - w) // 2
    y0 = (ih - h) // 2
    sx0, sy0 = max(0, x0), max(0, y0)
    dx0, dy0 = max(0, -x0), max(0, -y0)
    cw = min(iw - sx0, w - dx0)
    ch = min(ih - sy0, h - dy0)
    out[dy0:dy0 + ch, dx0:dx0 + cw] = img[sy0:sy0 + ch, sx0:sx0 + cw]
    return out


def robust_std(stack: np.ndarray, bg: np.ndarray, trim: float = 70.0) -> np.ndarray:
    """逐像素“背景噪声”标准差：先剔除样本里明显偏离中位数的那些帧。

    直接对样本取 std 是错的：英雄常出没的位置（车道、中路）会因为
    “英雄在场”而方差很大，自适应阈值被抬到 3*thr，结果**恰恰在最该
    检测的地方把英雄压掉**。这里先按 |sample - median| 剔除离群帧，
    剩下的只反映压缩噪声、视野渐变这类背景自身的抖动。
    """
    st = stack.astype(np.float32)
    dsum = np.abs(st - bg[None].astype(np.float32)).sum(axis=3)   # (N,H,W)
    keep = (dsum < trim).astype(np.float32)
    n = np.maximum(1.0, keep.sum(axis=0))
    m = (st * keep[..., None]).sum(axis=0) / n[..., None]
    v = ((st - m[None]) ** 2 * keep[..., None]).sum(axis=0) / n[..., None]
    return np.sqrt(np.maximum(0.0, v)).sum(axis=2)


def build_bg_from_crops(crops: List[np.ndarray], n_sel: int = 120) -> np.ndarray:
    """对一组已对齐的裁剪取逐像素中位数。"""
    if not crops:
        raise ValueError("empty")
    stack = np.stack(crops)
    sel = np.linspace(0, len(crops) - 1, min(n_sel, len(crops))).astype(int)
    return np.median(stack[sel], axis=0).astype(np.uint8)
