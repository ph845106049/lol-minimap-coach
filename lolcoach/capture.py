"""录像读取与小地图区域定位 / 裁剪。

ROI 定位（纯视觉、无模板、无模型）
--------------------------------
小地图在 HUD 里是一个**四边都有描边的正方形面板**，锚定在屏幕左下角或
右下角（游戏内可切换）。因此不再去猜“内部纹理”，而是找**四条笔直的边**：

1. 缩放到 540p，算梯度幅值并归一化；
2. 用积分图把“任意 1px 高/宽的线段上的平均梯度”变成 O(1) 查询；
3. 对候选方框的四条边，各自与“向外偏移 3/6 px 的平行线”比较，
   用相对反差（而不是绝对阈值）判断这条边是不是一条真正的直线边界；
4. 四边支持度的 (0.6*均值 + 0.4*最小值) 作为分数——任一边缺失即被否决；
5. 左右两个角落都搜，取高分者；粗搜后用全分辨率微调。

相比旧版（绝对边缘阈值 + 饱和度纹理方差），这套评分在真实 HUD 上
不会把“地图内部纹理块”当成小地图面板，也能处理左侧小地图布局。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class ROI:
    x: int
    y: int
    w: int
    h: int
    score: float = 0.0
    source: str = "auto"

    def crop(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.y:self.y + self.h, self.x:self.x + self.w]

    def to_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h,
                "score": round(self.score, 3), "source": self.source}

    @staticmethod
    def from_dict(d: dict) -> "ROI":
        return ROI(int(d["x"]), int(d["y"]), int(d["w"]), int(d["h"]),
                   float(d.get("score", 0.0)), d.get("source", "manual"))

    def iou(self, other: "ROI") -> float:
        ix = max(0, min(self.x + self.w, other.x + other.w) - max(self.x, other.x))
        iy = max(0, min(self.y + self.h, other.y + other.h) - max(self.y, other.y))
        inter = ix * iy
        union = self.w * self.h + other.w * other.h - inter
        return inter / float(union) if union > 0 else 0.0


class VideoSource:
    """视频文件封装，附带读取耗时（解码延迟）。"""

    def __init__(self, path: str):
        self.path = path
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开视频: {path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.index = 0

    def read(self) -> Tuple[Optional[np.ndarray], float]:
        t0 = time.perf_counter()
        ok, frame = self.cap.read()
        dt = (time.perf_counter() - t0) * 1000.0
        if not ok:
            return None, dt
        self.index += 1
        return frame, dt

    def frames(self) -> Iterator[Tuple[int, np.ndarray, float]]:
        while True:
            frame, dt = self.read()
            if frame is None:
                return
            yield self.index - 1, frame, dt

    def release(self) -> None:
        self.cap.release()

    def info(self) -> dict:
        return {"path": self.path, "fps": round(self.fps, 2), "width": self.width,
                "height": self.height, "frames": self.total}


# ---------------------------------------------------------------- 线峰评分
class _LineProbe:
    """用积分图 O(1) 取“一行/一列线段上的平均梯度”。"""

    def __init__(self, edge: np.ndarray):
        self.IE = cv2.integral(edge)
        self.h, self.w = edge.shape[:2]

    def row(self, y: int, x: int, s: int) -> float:
        y = min(max(y, 0), self.h - 1)
        x0, x1 = max(0, x), min(self.w, x + s)
        if x1 <= x0:
            return 0.0
        I = self.IE
        return float(I[y + 1, x1] - I[y, x1] - I[y + 1, x0] + I[y, x0]) / (x1 - x0)

    def col(self, x: int, y: int, s: int) -> float:
        x = min(max(x, 0), self.w - 1)
        y0, y1 = max(0, y), min(self.h, y + s)
        if y1 <= y0:
            return 0.0
        I = self.IE
        return float(I[y1, x + 1] - I[y0, x + 1] - I[y1, x] + I[y0, x]) / (y1 - y0)

    def box_score(self, x: int, y: int, s: int) -> float:
        """四边相对反差；任一边缺失（min 低）会被重罚。"""
        sides: List[float] = []
        for v, refs in (
            (self.row(y, x, s), (self.row(y - 3, x, s), self.row(y - 6, x, s))),
            (self.row(y + s - 1, x, s), (self.row(y + s + 2, x, s), self.row(y + s + 5, x, s))),
            (self.col(x, y, s), (self.col(x - 3, y, s), self.col(x - 6, y, s))),
            (self.col(x + s - 1, y, s), (self.col(x + s + 2, y, s), self.col(x + s + 5, y, s))),
        ):
            sides.append(float(np.clip((v - 0.5 * (refs[0] + refs[1])) * 6.0, 0.0, 1.0)))
        return 0.6 * float(np.mean(sides)) + 0.4 * float(np.min(sides))


def _line_candidates(band: np.ndarray, axis: int, line_len: int,
                     run_frac: float = 0.85) -> List[Tuple[int, int, float]]:
    """在一段带状区域内找“贯穿性长直线”，返回 [(索引, 连续长度, 平均梯度)]。

    真实 HUD 的小地图边框是多线装饰带（2-4 条平行线），单条线的相对反差
    会被相邻线抵消；同时梯形/文字/图标都是短结构。所以判据改成：
    **存在一段足够长、且 85% 以上像素梯度超阈值的连续线段**。
    用 boxFilter 求“滑动窗口内超阈像素比例”，再对每行/列取最大窗口，
    复杂度 O(n)，比逐像素扫连续段快且稳。
    """
    thr = max(18.0, float(np.percentile(band, 80)))
    b = (band > thr).astype(np.float32)
    h, w = b.shape
    L = max(16, int(line_len))
    ksize = (L, 1) if axis == 1 else (1, L)
    frac = cv2.boxFilter(b, -1, ksize, normalize=True, borderType=cv2.BORDER_REPLICATE)
    if axis == 1:
        score = frac.max(axis=1)
        pos = frac.argmax(axis=1)
        n = h
    else:
        score = frac.max(axis=0)
        pos = frac.argmax(axis=0)
        n = w
    out: List[Tuple[int, int, float]] = []
    for i in range(n):
        if score[i] < run_frac:
            continue
        p0 = int(pos[i])
        if axis == 1:
            seg = band[i, p0:p0 + L]
            length = L
        else:
            seg = band[p0:p0 + L, i]
            length = L
        out.append((i, length, float(seg.mean()) if seg.size else 0.0))
    return out


def _locate_once(ax: np.ndarray, ay: np.ndarray, g: np.ndarray, rc: dict,
                 line_frac: float) -> Optional[Tuple[float, int, int, int, str]]:
    """在给定的“直线长度”尺度下做一次定位；失败返回 None。"""
    H, W = ax.shape[:2]
    y0 = int(H * 0.35)
    best: Optional[Tuple[float, int, int, int, str]] = None
    for corner in rc.get("corners", ["br", "bl"]):
        x_lo, x_hi = (int(W * 0.60), W) if corner == "br" else (0, int(W * 0.40))
        band_y, band_x = ax[y0:H, x_lo:x_hi], ay[y0:H, x_lo:x_hi]
        if band_y.size == 0 or band_x.size == 0:
            continue
        Lr = max(16, int((x_hi - x_lo) * line_frac))
        Lc = max(16, int((H - y0) * line_frac))
        rows = [(y0 + i, st) for i, ln, st in _line_candidates(band_y, axis=1, line_len=Lr)]
        cols = [(x_lo + i, st) for i, ln, st in _line_candidates(band_x, axis=0, line_len=Lc)]
        tops = [r for r in rows if H * 0.35 <= r[0] <= H * 0.85]
        bots = [r for r in rows if r[0] >= H * 0.86]
        if not tops or not bots or len(cols) < 2:
            continue

        col_pairs = []
        for i2 in range(len(cols)):
            for j2 in range(i2 + 1, len(cols)):
                xl, xr = cols[i2][0], cols[j2][0]
                s_c = xr - xl
                if not (H * 0.15 <= s_c <= H * 0.50):
                    continue
                if corner == "br":
                    if xr < W * 0.95:
                        continue
                    margin = (W - xr) / float(W)
                else:
                    if xl > W * 0.04:
                        continue
                    margin = xl / float(W)
                col_pairs.append((s_c, xl, 0.5 * (cols[i2][1] + cols[j2][1]) - 4000.0 * margin))
        for s_c, xl, c_strength in col_pairs:
            row_pairs = []
            for top in tops:
                for bot in bots:
                    s_r = bot[0] - top[0]
                    if not (H * 0.15 <= s_r <= H * 0.50):
                        continue
                    rel = abs(s_r - s_c) / float(s_c)
                    if rel > 0.10:
                        continue
                    row_pairs.append((rel, 0.5 * (top[1] + bot[1]), top[0], bot[0]))
            if not row_pairs:
                continue
            row_pairs.sort(key=lambda t: (t[0] - 0.004 * t[1]))
            rel, r_strength, top_y, bot_y = row_pairs[0]
            s = int(round(0.5 * (s_c + (bot_y - top_y))))
            x, y = int(xl), int(bot_y - s)
            if x < 0 or y < 0 or x + s > W or y + s > H or s < 20:
                continue
            inner = g[y + 3:y + s - 3, x + 3:x + s - 3]
            if inner.size == 0 or inner.std() < 8:
                continue
            sc = 0.45 * r_strength + 0.35 * c_strength + 200.0 * (1.0 - rel / 0.10)
            if best is None or sc > best[0]:
                best = (sc, x, y, s, corner)
    return best


def auto_locate_roi(frame: np.ndarray, cfg: dict, debug: bool = False) -> ROI:
    """四边独立定位 + 多尺度阶梯 + “横竖边长一致”约束。

    真实 HUD 的小地图边框是多线装饰带，且不同玩家的界面缩放/叠加层差别很大，
    固定“直线长度阈值”不可能同时适配 300px 和 400px 的小地图。所以按
    0.55 -> 0.30 -> 0.18（相对搜索带尺寸）逐级放宽，取第一个自洽的解：
    左右两条贴边竖线给出边长，上下两条长横线给出同一数量级的边长。
    """
    rc = cfg["roi"]
    H, W = frame.shape[:2]
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    ax = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    ay = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))

    best = None
    used_frac = 0.0
    for frac in (0.55, 0.30, 0.18):
        best = _locate_once(ax, ay, g, rc, frac)
        if best is not None:
            used_frac = frac
            break

    if best is None:
        mgn = int(rc["fallback_margin"])
        s = int(rc["fallback_ratio"] * H)
        x, y = W - s - mgn, H - s - mgn
        if debug:
            print("[roi] fallback (无可信直线)")
        return ROI(max(0, x), max(0, y), s, s, 0.0, "fallback")

    sc, x, y, s, corner = best
    score = float(min(1.0, max(0.0, sc) / 120.0))
    pad = max(1, int(round(s * 0.015)))
    x, y, s = x + pad, y + pad, s - 2 * pad
    if debug:
        print(f"[roi] auto-{corner} line_frac={used_frac} strength={sc:.0f} rect=({x},{y},{s},{s})")
    x, y = max(0, min(x, W - 1)), max(0, min(y, H - 1))
    s = max(12, min(s, W - x, H - y))
    return ROI(int(x), int(y), int(s), int(s), score, f"auto-{corner}")


class ROILocator:
    """带缓存与防跳变的定位器。

    真实 HUD 会有升级闪光、小地图缩放、镜头晃动等干扰，逐帧重定位会让
    裁剪框抖动。这里每隔 `every` 帧重定位一次，并只在“新框与旧框重叠
    够多”或“分数明显更高”时接受，否则沿用旧框。
    """

    def __init__(self, cfg: dict, every: int = 45, min_iou: float = 0.55,
                 agree: int = 3):
        self.cfg = cfg
        self.every = max(1, int(every))
        self.min_iou = float(min_iou)
        self.agree = max(1, int(agree))
        self.roi: Optional[ROI] = None
        self.history: List[ROI] = []
        self.votes: List[ROI] = []
        self.refreshes = 0
        self.rejects = 0
        self.warmup = True          # 尚未锁定时每帧都尝试定位

    def _consensus(self) -> Optional[ROI]:
        """最近 N 次定位里，找连续 `agree` 个互相一致的框。

        单次定位在真实 HUD 上会偏 5~8px（例如把“举报”侧条算进小地图），
        而 HUD 本身是固定的——框一旦定下来就不该再动。用“连续多次一致”
        做门槛，既能吸掉单帧噪声，又能在真的换分辨率时及时跟上。
        """
        v = self.votes
        n = self.agree
        for k in range(len(v) - n, -1, -1):
            grp = v[k:k + n]
            if self._near(grp):
                return ROI(int(round(float(np.median([r.x for r in grp])))),
                           int(round(float(np.median([r.y for r in grp])))),
                           int(round(float(np.median([r.w for r in grp])))),
                           int(round(float(np.median([r.h for r in grp])))),
                           float(np.median([r.score for r in grp])), grp[-1].source)
        return None

    @staticmethod
    def _near(grp: List[ROI], tol: int = 2) -> bool:
        for i, a in enumerate(grp):
            for b in grp[i + 1:]:
                if (abs(a.x - b.x) > tol or abs(a.y - b.y) > tol or
                        abs(a.w - b.w) > tol or abs(a.h - b.h) > tol):
                    return False
        return True

    def update(self, frame: np.ndarray, idx: int, debug: bool = False) -> ROI:
        if self.roi is not None and not self.warmup and idx % self.every != 0:
            return self.roi
        cand = auto_locate_roi(frame, self.cfg, debug=False)
        self.history.append(cand)
        self.votes.append(cand)
        self.votes = self.votes[-8:]
        cons = self._consensus()
        if self.roi is None:
            # 还没有框：先接受单帧结果当“临时框”，一旦凑齐一致票就以它为准
            self.roi = cons or cand
            self.warmup = cons is None
        elif cons is not None:
            iou = cons.iou(self.roi)
            if iou < 0.97:
                # 只有连续多帧一致地指向新框时才换（分辨率切换/界面切换）
                self.roi = cons
                self.refreshes += 1
                self.warmup = False
            elif self.warmup:
                # 预热期：用一致票修正掉首帧的偏差
                self.roi = cons
                self.warmup = False
            else:
                self.rejects += 1
        else:
            self.rejects += 1
        if debug:
            print(f"[roi] frame {idx} -> {self.roi.to_dict()} "
                  f"(cons={'y' if cons else 'n'}, warmup={self.warmup})")
        return self.roi

    def stats(self) -> dict:
        sizes = [r.w for r in self.history]
        return {"located": len(self.history), "refreshes": self.refreshes,
                "rejects": self.rejects,
                "size_min": int(min(sizes)) if sizes else 0,
                "size_max": int(max(sizes)) if sizes else 0,
                "size_std": round(float(np.std(sizes)), 2) if sizes else 0.0}


def resolve_roi(frame: np.ndarray, cfg: dict, roi_json: str | None = None,
                roi_override: str | None = None, debug: bool = False) -> ROI:
    """优先级：命令行 x,y,w,h > roi json > config fixed > auto。"""
    H, W = frame.shape[:2]
    if roi_override:
        parts = [int(float(v)) for v in roi_override.replace(" ", "").split(",")]
        if len(parts) != 4:
            raise ValueError("--roi 需要 4 个整数: x,y,w,h")
        return ROI(*parts, score=1.0, source="cli")

    if roi_json:
        import json
        with open(roi_json, "r", encoding="utf-8") as f:
            return ROI.from_dict(json.load(f))

    rc = cfg["roi"]
    if rc["mode"] == "fixed":
        x, y, w, h = int(rc["x"]), int(rc["y"]), int(rc["w"]), int(rc["h"])
        if w > 0 and h > 0:
            return ROI(x, y, w, h, 1.0, "fixed")

    roi = auto_locate_roi(frame, cfg, debug=debug)
    roi.x = max(0, min(roi.x, W - 1))
    roi.y = max(0, min(roi.y, H - 1))
    roi.w = min(roi.w, W - roi.x)
    roi.h = min(roi.h, H - roi.y)
    return roi
