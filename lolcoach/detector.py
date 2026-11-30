"""英雄图标检测。

默认后端 color：HSV 队色分割 + 形态学 + 轮廓几何过滤。
优点是零模型、CPU 上 ~1ms/帧；代价是只能区分“敌/我”，
无法给出具体英雄名（需要模板或训练好的分类器，属第二阶段）。

可选后端 yolo：加载自定义 .pt（需自行标注训练），自动使用 CUDA。
本阶段仅保留接口，不内置权重。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Detection:
    x: float
    y: float
    r: float
    team: str
    conf: float
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    hero: Optional[str] = None
    hero_score: float = 0.0
    track_id: int = -1
    from_refine: bool = False

    def to_dict(self) -> dict:
        return {"x": round(self.x, 2), "y": round(self.y, 2), "r": round(self.r, 2),
                "team": self.team, "conf": round(self.conf, 3),
                "hero": self.hero, "hero_score": round(self.hero_score, 3),
                "track_id": int(self.track_id)}


def _team_mask(hsv: np.ndarray, ranges: List, sat_min: int, val_min: int) -> np.ndarray:
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    gate = cv2.inRange(hsv, (0, int(sat_min), int(val_min)), (180, 255, 255))
    return cv2.bitwise_and(mask, gate)


class ColorBlobDetector:
    backend = "color"

    def __init__(self, cfg: dict):
        d = cfg["detector"]
        self.teams = {k: v for k, v in d["teams"].items() if v.get("enabled", True)}
        if not self.teams:
            raise ValueError("detector.teams 中没有启用的队伍")
        self.sat_min = int(d["sat_min"])
        self.val_min = int(d["val_min"])
        self.close_iters = int(d["morph_close"])
        self.open_iters = int(d["morph_open"])
        self.min_area_ratio = float(d["min_area_ratio"])
        self.max_area_ratio = float(d["max_area_ratio"])
        self.min_fill = float(d["min_fill"])
        self.min_circ = float(d["min_circularity"])
        self.max_aspect = float(d["max_aspect"])
        self.nms_ratio = float(d["nms_ratio"])
        # 最小图标半径（相对 ROI 短边）：过滤菱形基地、色块边角产生的假峰
        self.min_r_ratio = float(d.get("min_r_ratio", 0.022))
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.last_masks: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ 主流程
    def detect(self, roi_bgr: np.ndarray, keep_masks: bool = True) -> List[Detection]:
        h, w = roi_bgr.shape[:2]
        if h < 16 or w < 16:
            return []
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        area_roi = float(h * w)
        min_r = max(3.0, self.min_r_ratio * min(h, w))

        dets: List[Detection] = []
        masks: Dict[str, np.ndarray] = {}
        for team, spec in self.teams.items():
            m = _team_mask(hsv, spec["hsv"], int(spec.get("sat_min", self.sat_min)),
                           int(spec.get("val_min", self.val_min)))
            if self.close_iters:
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.kernel, iterations=self.close_iters)
            if self.open_iters:
                m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.kernel, iterations=self.open_iters)
            masks[team] = m
            dets.extend(self._contours_to_dets(m, team, area_roi, min_r))

        dets = self._cross_team_nms(dets)
        dets.sort(key=lambda d: (d.team, d.x))
        if keep_masks:
            self.last_masks = masks
        return dets

    # ------------------------------------------------------------ 轮廓 -> 目标
    def _contours_to_dets(self, mask: np.ndarray, team: str, area_roi: float,
                          min_r: float = 3.0) -> List[Detection]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        amin, amax = self.min_area_ratio * area_roi, self.max_area_ratio * area_roi
        cands = []
        for c in contours:
            a = cv2.contourArea(c)
            if a < amin * 0.9 or a > amax * 2.5:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if w < 4 or h < 4:
                continue
            fill = a / float(w * h)
            if fill < self.min_fill:
                continue
            peri = cv2.arcLength(c, True)
            circ = 4.0 * np.pi * a / (peri * peri) if peri > 0 else 0.0
            cands.append({"c": c, "a": a, "bbox": (x, y, w, h), "fill": fill,
                          "aspect": max(w / h, h / w), "circ": circ})
        if not cands:
            return []

        # 以“典型单图标面积”为基准，判断哪些是多个图标粘连后的大团块
        units = [d["a"] for d in cands if d["aspect"] <= 1.5 and d["circ"] >= self.min_circ]
        unit_area = float(np.median(units)) if units else amax * 0.25

        out: List[Detection] = []
        for d in cands:
            big = d["a"] > 1.55 * unit_area
            if not big and (d["aspect"] > self.max_aspect or d["circ"] < self.min_circ):
                continue
            x, y, w, h = d["bbox"]
            sub = np.zeros((h, w), np.uint8)
            # 轮廓平移到局部坐标后再填充成实心圆盘（环状掩膜 -> 实心，便于距离变换）
            pts = d["c"].reshape(-1, 2) - np.array([x, y], np.int32)
            cv2.drawContours(sub, [pts.reshape(-1, 1, 2)], -1, 255, -1)
            for cx, cy, r in self._dt_peaks(sub, min_r=min_r):
                conf = float(min(1.0, 0.55 * d["circ"] + 0.45 * d["fill"]))
                out.append(Detection(float(x + cx), float(y + cy), float(r), team, conf,
                                     (int(x + cx - r), int(y + cy - r), int(2 * r), int(2 * r))))
        return out

    @staticmethod
    def _dt_peaks(sub_mask: np.ndarray, max_peaks: int = 3, min_r: float = 3.0,
                  second_ratio: float = 0.55) -> List[Tuple[float, float, float]]:
        """距离变换找内切圆心；粘连的两个图标会出现两个峰，从而实现拆分。"""
        dt = cv2.distanceTransform(sub_mask, cv2.DIST_L2, 5)
        peak = float(dt.max())
        if peak < 2.0:
            return []
        m = (dt >= max(2.0, peak * 0.62)).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        res: List[Tuple[float, float, float]] = []
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 3:
                continue
            ys, xs = np.where(lab == i)
            wts = dt[ys, xs]
            s = float(wts.sum())
            if s <= 0:
                continue
            cx = float((xs * wts).sum() / s)
            cy = float((ys * wts).sum() / s)
            r = float(dt[int(round(cy)), int(round(cx))])
            res.append((cx, cy, max(r, 3.0)))
        if not res:
            return []
        res.sort(key=lambda t: -t[2])
        r0 = res[0][2]
        return [t for t in res if t[2] >= max(min_r, second_ratio * r0)][:max_peaks]

    def _cross_team_nms(self, dets: List[Detection]) -> List[Detection]:
        """同一位置被两个队的掩膜同时命中时，只保留置信度更高的一个。"""
        dets = sorted(dets, key=lambda d: -d.conf)
        kept: List[Detection] = []
        for d in dets:
            dup = False
            for k in kept:
                dist = np.hypot(d.x - k.x, d.y - k.y)
                if k.team != d.team and dist < self.nms_ratio * (d.r + k.r):
                    dup = True
                    break
            if not dup:
                kept.append(d)
        return kept


class RingDetector:
    """英雄图标检测器（真实录像的主力后端）。

    真实客户端小地图上，英雄是 **20-30px 的圆形头像 + 2-4px 队色描边**。
    直接用 HSV 分割做轮廓法（ColorBlobDetector）在这里完全失效：描边断裂成
    圆弧，面积/圆度/填充率全部失真。

    第一版（纯“环状核卷积求队色覆盖率”）在真实帧上召回只有 1/6，原因有两个：
      1. 半径范围按 0.030-0.080 估算，实际图标只有 0.024-0.062，大尺度全在
         背景上产生误报；
      2. 平均覆盖率对“弧形河流 / 圆形地形 / 文字”这类不闭合的结构没有区分力。

    第二版改成“几何生成候选 + 颜色验证”：
      1. **霍夫圆**在梯度图上生成候选（与颜色无关，实测真图标 5/6 进候选池）；
      2. 环带按 8 个扇区分别统计队色覆盖率，要求 **≥6 个扇区闭合**
         （弧形河流、盾形塔图标、文字都过不了这一关）；
      3. 采样半径给 ±18% 容差（霍夫半径常有 2-3px 误差，环本身只有 2-3px 厚）；
      4. 径向梯度一致性（圆形描边必须使梯度指向圆心）；
      5. 队别 = 环带覆盖率更高的那一队；环带没有明显队色（灰白/金色描边，
         即自己的英雄）时，用环带+内部的色相投票兜底。
    纯 OpenCV，CPU 2-4ms/帧（307px 小地图），不依赖任何模型。
    """

    backend = "ring"

    def __init__(self, cfg: dict):
        d = cfg["detector"]
        rp = d.get("ring", {})
        # 优先用 ring.teams（真实客户端标定值），否则沿用全局 teams
        src = rp.get("teams") or d["teams"]
        self.teams = {k: v for k, v in src.items() if v.get("enabled", True)}
        if not self.teams:
            raise ValueError("detector 中没有启用的队伍")
        self.sat_min = int(d["sat_min"])
        self.val_min = int(d["val_min"])
        self.r_min_ratio = float(rp.get("r_min_ratio", 0.024))
        self.r_max_ratio = float(rp.get("r_max_ratio", 0.062))
        self.thickness_ratio = float(rp.get("thickness_ratio", 0.26))
        # 霍夫圆累加器阈值：与短边成正比，这样 720p~1440p 都能用同一套参数
        self.hough_k = float(rp.get("hough_k", 0.072))
        self.hough_dp = float(rp.get("hough_dp", 1.2))
        self.nms_dist_ratio = float(rp.get("nms_dist_ratio", 0.95))
        self.sector_num = int(rp.get("sector_num", 8))
        self.sector_min = float(rp.get("sector_min", 0.40))
        self.sector_need = int(rp.get("sector_need", 6))
        self.cover_min = float(rp.get("cover_min", 0.42))
        self.radial_min = float(rp.get("radial_min", 0.55))
        self.radial_samples = int(rp.get("radial_samples", 24))
        # 环带采样半径容差（相对霍夫半径）
        self.rim_lo = float(rp.get("rim_lo", 0.80))
        self.rim_hi = float(rp.get("rim_hi", 1.16))
        self.rim_steps = int(rp.get("rim_steps", 6))
        self.last_masks: Dict[str, np.ndarray] = {}
        self.last_stats: List[dict] = []
        self._ang = np.linspace(0, 2 * np.pi, self.sector_num * 4, endpoint=False)
        self._radii = np.linspace(self.rim_lo, self.rim_hi, self.rim_steps)
        # 预广播成 (rim_steps, 1) / (1, n_angles)，一次索引取到全部采样点
        self._k2 = self._radii.reshape(-1, 1)
        self._ang2 = self._ang.reshape(1, -1)
        self._cos, self._sin = np.cos(self._ang2), np.sin(self._ang2)

    # ------------------------------------------------------------ 队色掩膜
    def _team_index(
            self, hsv: np.ndarray
    ) -> Tuple[np.ndarray, List[str], Dict[str, np.ndarray]]:
        """把各队掩膜压成一张 int8 标签图（0=背景，1..N=队序号），
        这样每个候选只需一次索引就能拿到所有队的环带采样。"""
        names = list(self.teams.keys())
        cid = np.zeros(hsv.shape[:2], np.int8)
        masks: Dict[str, np.ndarray] = {}
        for i, team in enumerate(names, 1):
            spec = self.teams[team]
            m = _team_mask(hsv, spec["hsv"], int(spec.get("sat_min", self.sat_min)),
                           int(spec.get("val_min", self.val_min)))
            m = cv2.medianBlur(m, 3)
            masks[team] = m
            cid[m > 0] = i
        return cid, names, masks

    # ------------------------------------------------------------ 单点特征
    def _radial_batch(self, cx: np.ndarray, cy: np.ndarray, rr: np.ndarray) -> np.ndarray:
        """圆形描边对齐度（批量版）：沿半径采样，梯度方向应指向圆心。

        一次索引算完所有候选，比逐个候选算快一个数量级。
        """
        h, w = self._gx.shape[:2]
        n = self.radial_samples
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        xs = np.clip((cx[:, None] + rr[:, None] * np.cos(ang)).astype(np.int32), 0, w - 1)
        ys = np.clip((cy[:, None] + rr[:, None] * np.sin(ang)).astype(np.int32), 0, h - 1)
        gx, gy = self._gx[ys, xs], self._gy[ys, xs]
        mag = np.hypot(gx, gy)
        strong = mag > 16.0
        cnt = strong.sum(axis=1)
        dot = np.abs(gx * np.cos(ang) + gy * np.sin(ang)) / np.maximum(mag, 1e-6)
        ok = (dot > 0.55) & strong
        hit = ok.sum(axis=1).astype(np.float32)
        out = np.where(cnt >= n * 0.35, hit / np.maximum(cnt, 1), 0.0)
        return out

    def _hue_vote(self, hsv: np.ndarray, x: int, y: int, r: int) -> Tuple[str, float]:
        """兜底队别判定：环形区域内高饱和像素的色相投票（红系 -> enemy）。"""
        h, w = hsv.shape[:2]
        rad = int(round(r * 1.15))
        x0, x1 = max(0, x - rad), min(w, x + rad + 1)
        y0, y1 = max(0, y - rad), min(h, y + rad + 1)
        patch = hsv[y0:y1, x0:x1].astype(np.int32)
        if patch.size == 0:
            return "ally", 0.0
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disk = np.hypot(xx - x, yy - y) <= rad
        hue = patch[:, :, 0][disk]
        sat = patch[:, :, 1][disk]
        if sat.size == 0:
            return "ally", 0.0
        hot = hue[sat >= 90]
        if hot.size < 6:
            hot = hue[sat >= 60]
        if hot.size < 6:
            return "ally", 0.0
        red = int(((hot <= 18) | (hot >= 158)).sum())
        blue = int(((hot >= 80) & (hot <= 140)).sum())
        tot = max(1, red + blue)
        if red >= blue:
            return "enemy", red / tot
        return "ally", blue / tot

    # ------------------------------------------------------------ 主流程
    def detect(self, roi_bgr: np.ndarray, keep_masks: bool = True) -> List[Detection]:
        h, w = roi_bgr.shape[:2]
        if h < 24 or w < 24:
            return []
        S = min(h, w)
        min_r = max(6, int(round(self.r_min_ratio * S)))
        max_r = max(min_r + 3, int(round(self.r_max_ratio * S)))
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(gray, (3, 3), 0)
        self._gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        self._gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        cid, names, masks = self._team_index(hsv)
        self._cid = cid

        param2 = max(10.0, self.hough_k * S)
        min_dist = max(8, int(round(self.nms_dist_ratio * min_r)))
        circles = cv2.HoughCircles(cv2.medianBlur(gray, 3), cv2.HOUGH_GRADIENT,
                                   dp=self.hough_dp, minDist=min_dist,
                                   param1=90, param2=param2,
                                   minRadius=min_r, maxRadius=max_r)
        if keep_masks:
            self.last_masks = masks
        if circles is None:
            self.last_stats = []
            return []

        cir = np.round(circles[0]).astype(np.int64)
        cx, cy, rr = cir[:, 0], cir[:, 1], cir[:, 2]
        inside = ((cx >= rr) & (cy >= rr) & (cx < w - rr) & (cy < h - rr))
        cx, cy, rr = cx[inside], cy[inside], rr[inside]
        if cx.size == 0:
            self.last_stats = []
            return []

        # ---- 环带采样（一次索引拿到所有候选 × 所有半径 × 所有角度）
        xs = np.clip((cx[:, None, None] + rr[:, None, None] * self._k2 * self._cos).astype(np.int32),
                     0, w - 1)
        ys = np.clip((cy[:, None, None] + rr[:, None, None] * self._k2 * self._sin).astype(np.int32),
                     0, h - 1)
        sample = cid[ys, xs]                      # (N, rim_steps, n_angles)
        n_sec = self.sector_num
        cov = {}
        for i, team in enumerate(names, 1):
            hit = (sample == i).any(axis=1)        # (N, n_angles)
            cov[team] = hit.reshape(hit.shape[0], n_sec, -1).mean(axis=2)   # (N, n_sec)
        good = {t: (cov[t] >= self.sector_min).sum(axis=1) for t in names}
        med = {t: np.median(cov[t], axis=1) for t in names}
        # 队别 = 闭合扇区最多的那一队（同分时比覆盖率）
        rank = np.stack([good[t] * 2.0 + med[t] for t in names], axis=1)
        bi = rank.argmax(axis=1)
        radial = self._radial_batch(cx, cy, rr)

        best_good = np.take_along_axis(np.stack([good[t] for t in names], axis=1),
                                       bi[:, None], axis=1)[:, 0]
        best_med = np.take_along_axis(np.stack([med[t] for t in names], axis=1),
                                      bi[:, None], axis=1)[:, 0]
        accept = (best_good >= self.sector_need) & (best_med >= self.cover_min) \
            & (radial >= self.radial_min)

        cands: List[Tuple[float, str, int, int, int]] = []
        stats: List[dict] = []
        for k in range(cx.size):
            t = names[int(bi[k])]
            stats.append({"x": int(cx[k]), "y": int(cy[k]), "r": int(rr[k]), "team": t,
                          "sectors": int(best_good[k]), "cov": round(float(best_med[k]), 3),
                          "radial": round(float(radial[k]), 3),
                          "accept": bool(accept[k])})
            if not accept[k]:
                continue
            conf = float(np.clip(0.55 * float(best_med[k])
                                 + 0.30 * float(best_good[k]) / n_sec
                                 + 0.15 * float(radial[k]), 0.0, 1.0))
            cands.append((conf, t, int(cx[k]), int(cy[k]), int(rr[k])))
        self.last_stats = stats

        cands.sort(key=lambda c: -c[0])
        dets: List[Detection] = []
        covered: List[Tuple[int, int, int]] = []
        for conf, team, x, y, r in cands:
            if any(np.hypot(x - ax, y - ay) < self.nms_dist_ratio * max(r, ar)
                   for ax, ay, ar in covered):
                continue
            covered.append((x, y, r))
            if conf < 0.55:
                # 描边不是明显队色（自己/被迷雾压暗）：用环形区域色相投票兜底
                team, _ = self._hue_vote(hsv, x, y, r)
            dets.append(Detection(float(x), float(y), float(r), team, conf,
                                  (x - r, y - r, 2 * r, 2 * r)))
        dets.sort(key=lambda d: (d.team, d.x))
        return dets


class YoloDetector:  # pragma: no cover - 需要用户自备权重
    """可选 YOLO 后端（第二阶段用）。权重为空时自动回退 color 后端。"""

    backend = "yolo"

    def __init__(self, cfg: dict, fallback: ColorBlobDetector):
        self.fallback = fallback
        self.model = None
        self.device = "cpu"
        self.names: Dict[int, str] = {}
        ycfg = cfg["detector"]["yolo"]
        self.conf = float(ycfg["conf"])
        self.imgsz = int(ycfg["imgsz"])
        weights = (ycfg.get("weights") or "").strip()
        if not weights:
            print("[warn] detector.backend=yolo 但未提供 weights，已回退 color 后端")
            return
        try:
            from ultralytics import YOLO  # type: ignore
        except Exception as exc:
            print(f"[warn] 未安装 ultralytics（{exc}），已回退 color 后端")
            return
        import torch
        self.device = "0" if (ycfg.get("device") in ("auto", "cuda", "0") and torch.cuda.is_available()) else "cpu"
        self.model = YOLO(weights)
        self.names = self.model.names

    @property
    def active(self) -> bool:
        return self.model is not None

    def detect(self, roi_bgr: np.ndarray, keep_masks: bool = False) -> List[Detection]:
        if self.model is None:
            return self.fallback.detect(roi_bgr, keep_masks=keep_masks)
        res = self.model.predict(roi_bgr, conf=self.conf, imgsz=self.imgsz,
                                 device=self.device, verbose=False)[0]
        out: List[Detection] = []
        for box in res.boxes:
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            cls_name = str(self.names.get(int(box.cls[0]), ""))
            team = "enemy" if "enemy" in cls_name.lower() else "ally"
            out.append(Detection((x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) / 2,
                                 team, float(box.conf[0]), (int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                                 hero=cls_name))
        self.last_masks = getattr(self.fallback, "last_masks", {})
        return out


def build_detector(cfg: dict):
    backend = cfg["detector"].get("backend", "ring")
    color = ColorBlobDetector(cfg)
    if backend == "yolo":
        return YoloDetector(cfg, color)
    if backend == "color":
        return color
    if backend == "bg":
        from .bghero import BgHeroDetector
        return BgHeroDetector(cfg)
    return RingDetector(cfg)
