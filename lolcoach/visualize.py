"""预览窗口：左侧放大小地图 + 检测框，右侧实时指标面板。

注意：OpenCV 自带字体不支持中文，HUD 内一律英文，避免乱码。
"""
from __future__ import annotations

from typing import Dict, List, Optional

import cv2
import numpy as np

from .detector import Detection

FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = (20, 22, 26)
PANEL = (30, 33, 39)
BORDER = (58, 63, 72)
TEXT = (238, 241, 245)
DIM = (138, 146, 158)
ACCENT = (110, 195, 255)
GRID = (44, 48, 56)

CANVAS_W, CANVAS_H = 1140, 666
MINI = 600
PX, PY = 16, 52          # 小地图面板左上角
PANEL_X, PANEL_W = 636, 488
BOTTOM_Y = 660


def _text(img, s: str, x: float, y: float, scale: float = 0.45,
          color=TEXT, thick: int = 1, align: str = "l") -> None:
    s = str(s)
    (tw, th), _ = cv2.getTextSize(s, FONT, scale, thick)
    if align == "r":
        x -= tw
    elif align == "c":
        x -= tw / 2
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, color, thick, cv2.LINE_AA)


def _hline(img, y: int, x0: int, x1: int, color=BORDER) -> None:
    cv2.line(img, (x0, y), (x1, y), color, 1, cv2.LINE_AA)


def _row(img, y: int, label: str, value: str, x0: int = PANEL_X,
         x1: int = PANEL_X + PANEL_W, scale: float = 0.44,
         vcolor=TEXT, lcolor=DIM) -> None:
    _text(img, label, x0, y, scale, lcolor)
    _text(img, value, x1, y, scale, vcolor, align="r")


class HUD:
    def __init__(self, cfg: dict, world_size: float, flip_y: bool = True):
        self.colors = {k: tuple(int(c) for c in v["color"])
                       for k, v in cfg["detector"]["teams"].items()}
        self.world_size = float(world_size)
        self.flip_y = bool(flip_y)
        self.history: List[float] = []

    # ------------------------------------------------------------------ 组件
    def _draw_minimap(self, canvas, roi_bgr: np.ndarray, dets: List[Detection],
                      masks: Optional[Dict[str, np.ndarray]], show_masks: bool) -> None:
        cv2.rectangle(canvas, (PX - 6, PY - 6), (PX + MINI + 6, PY + MINI + 6), BORDER, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (PX - 1, PY - 1), (PX + MINI + 1, PY + MINI + 1), (12, 13, 15), -1)

        view = cv2.resize(roi_bgr, (MINI, MINI), interpolation=cv2.INTER_LINEAR)
        if show_masks and masks:
            tint = np.zeros_like(view)
            for team, m in masks.items():
                mm = cv2.resize(m, (MINI, MINI), interpolation=cv2.INTER_NEAREST)
                tint[mm > 0] = self.colors.get(team, (255, 255, 255))
            view = cv2.addWeighted(view, 0.45, tint, 0.75, 0)
        canvas[PY:PY + MINI, PX:PX + MINI] = view

        # 归一化网格
        for f in (0.25, 0.5, 0.75):
            x = PX + int(MINI * f)
            y = PY + int(MINI * f)
            cv2.line(canvas, (x, PY), (x, PY + MINI), GRID, 1)
            cv2.line(canvas, (PX, y), (PX + MINI, y), GRID, 1)

        sx = MINI / float(roi_bgr.shape[1])
        sy = MINI / float(roi_bgr.shape[0])
        for d in dets:
            color = self.colors.get(d.team, (255, 255, 255))
            cx, cy = PX + d.x * sx, PY + d.y * sy
            r = max(7, int(d.r * max(sx, sy)) + 4)
            cv2.circle(canvas, (int(cx), int(cy)), r, color, 2, cv2.LINE_AA)
            cv2.line(canvas, (int(cx) - 4, int(cy)), (int(cx) + 4, int(cy)), color, 1)
            cv2.line(canvas, (int(cx), int(cy) - 4), (int(cx), int(cy) + 4), color, 1)
            prefix = "E" if d.team == "enemy" else "A"
            label = f"{prefix}{d.track_id}" if d.track_id > 0 else prefix
            if d.hero:
                label += " " + d.hero[:6]
            _text(canvas, label, cx + r + 2, cy - r - 2, 0.36, color, 1)

        _text(canvas, f"MINIMAP {roi_bgr.shape[1]}x{roi_bgr.shape[0]}", PX + 8, PY - 14, 0.40, DIM)
        _text(canvas, "0,0", PX + 6, PY + MINI - 6, 0.32, (110, 116, 126))
        _text(canvas, "1,1", PX + MINI - 26, PY + 16, 0.32, (110, 116, 126))

    def _draw_sparkline(self, canvas, y0: int, y1: int) -> None:
        x0, x1 = PANEL_X + 4, PANEL_X + PANEL_W - 4
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (24, 26, 31), -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), BORDER, 1)
        data = self.history[-180:]
        if len(data) < 2:
            _text(canvas, "latency trend", x0 + 8, y0 + 20, 0.34, DIM)
            return
        peak = max(1.0, float(np.percentile(data, 95)) * 1.3)
        # 60fps 预算参考线
        ref = 16.67 / peak
        ry = int(y1 - 6 - min(1.0, ref) * (y1 - y0 - 30))
        cv2.line(canvas, (x0 + 2, ry), (x1 - 2, ry), (70, 74, 84), 1)
        _text(canvas, "16.7ms", x1 - 6, ry - 3, 0.28, (96, 102, 112), align="r")
        pts = []
        n = len(data)
        for i, v in enumerate(data):
            px = x0 + 2 + int((x1 - x0 - 4) * i / max(1, n - 1))
            py = int(y1 - 6 - min(1.0, v / peak) * (y1 - y0 - 30))
            pts.append((px, py))
        cv2.polylines(canvas, [np.array(pts, np.int32)], False, ACCENT, 1, cv2.LINE_AA)
        _text(canvas, f"detect ms  now {data[-1]:.2f}  max {max(data):.2f}",
              x0 + 6, y0 + 18, 0.30, DIM)

    # ------------------------------------------------------------------ 合成
    def compose(self, roi_bgr: np.ndarray, dets: List[Detection], stats: dict,
                masks: Optional[Dict[str, np.ndarray]] = None,
                show_masks: bool = False, paused: bool = False) -> np.ndarray:
        canvas = np.full((CANVAS_H, CANVAS_W, 3), BG, np.uint8)
        cv2.rectangle(canvas, (PANEL_X - 8, 16), (PANEL_X + PANEL_W + 8, BOTTOM_Y - 24), PANEL, -1)
        cv2.rectangle(canvas, (PANEL_X - 8, 16), (PANEL_X + PANEL_W + 8, BOTTOM_Y - 24), BORDER, 1)

        self._draw_minimap(canvas, roi_bgr, dets, masks, show_masks)

        # ---- 右侧面板
        x0, x1 = PANEL_X, PANEL_X + PANEL_W
        _text(canvas, "LOL MINIMAP COACH", x0, 46, 0.58, TEXT)
        _text(canvas, "PHASE 1  /  VISION ONLY", x1, 46, 0.36, ACCENT, align="r")
        _text(canvas, "no memory read  no injection  no input", x0, 64, 0.34, DIM)
        _hline(canvas, 76, x0, x1)

        fps = stats.get("fps", 0.0)
        _row(canvas, 104, "FPS (pipeline)", f"{fps:.1f}", scale=0.54, vcolor=ACCENT)
        _row(canvas, 126, "FRAME", f"{stats.get('frame', 0)} / {stats.get('total', 0)}")
        roi = stats.get("roi")
        if roi is not None:
            _row(canvas, 146, "ROI (auto)",
                 f"{roi.x},{roi.y}  {roi.w}x{roi.h}  s={roi.score:.2f}", scale=0.40)
        _hline(canvas, 162, x0, x1)

        _text(canvas, "LATENCY  ms / frame", x0, 184, 0.36, DIM)
        _text(canvas, "mean", x1 - 96, 204, 0.32, DIM, align="r")
        _text(canvas, "p95", x1, 204, 0.32, DIM, align="r")
        lat = stats.get("lat", {})
        for i, (key, label) in enumerate([("decode", "DECODE"), ("detect", "DETECT (infer)"),
                                          ("post", "TRACK + DRAW"), ("total", "FRAME TOTAL")]):
            s = lat.get(key, {})
            y = 226 + i * 20
            color = ACCENT if key == "detect" else TEXT
            _text(canvas, label, x0, y, 0.42, DIM if key != "detect" else TEXT)
            _text(canvas, f"{s.get('mean', 0):.2f}", x1 - 96, y, 0.42, color, align="r")
            _text(canvas, f"{s.get('p95', 0):.2f}", x1, y, 0.42, color, align="r")
        _hline(canvas, 306, x0, x1)

        n_enemy = sum(1 for d in dets if d.team == "enemy")
        n_ally = len(dets) - n_enemy
        _text(canvas, "DETECTIONS", x0, 330, 0.42, TEXT)
        _text(canvas, f"enemy {n_enemy}", x1 - 176, 330, 0.42, self.colors.get("enemy", (0, 0, 255)), align="r")
        _text(canvas, f"ally {n_ally}", x1, 330, 0.42, self.colors.get("ally", (255, 0, 0)), align="r")
        _row(canvas, 350, "TRACKS", f"{stats.get('tracks', 0)}   churn {stats.get('switches', 0)}")
        _hline(canvas, 366, x0, x1)

        # 双栏坐标表
        rows = sorted(dets, key=lambda d: (d.team != "enemy", d.track_id))
        rows = rows[:10]
        _text(canvas, "ID  TEAM  MAP x,y     WORLD x,y", x0, 386, 0.31, DIM)
        _text(canvas, "ID  TEAM  MAP x,y     WORLD x,y", PANEL_X + 244, 386, 0.31, DIM)
        rw, rh = max(1, roi.w if roi is not None else 1), max(1, roi.h if roi is not None else 1)
        for i, d in enumerate(rows):
            col = 0 if i < 5 else 1
            xx = x0 + col * 244
            y = 406 + (i % 5) * 19
            color = self.colors.get(d.team, TEXT)
            cv2.circle(canvas, (xx + 4, y - 4), 3, color, -1, cv2.LINE_AA)
            prefix = "E" if d.team == "enemy" else "A"
            label = f"{prefix}{d.track_id}" if d.track_id > 0 else prefix
            _text(canvas, label, xx + 12, y, 0.36, TEXT)
            _text(canvas, "EN" if d.team == "enemy" else "AL", xx + 44, y, 0.32, color)
            nx, ny = d.x / rw, d.y / rh
            wx = nx * self.world_size
            wy = (1.0 - ny) * self.world_size if self.flip_y else ny * self.world_size
            _text(canvas, f"{nx:.2f},{ny:.2f}", xx + 76, y, 0.33, TEXT)
            _text(canvas, f"{int(wx)},{int(wy)}", xx + 148, y, 0.30, DIM)

        self._draw_sparkline(canvas, BOTTOM_Y - 158, BOTTOM_Y - 88)

        _hline(canvas, BOTTOM_Y - 76, x0, x1)
        _text(canvas, "keys: q quit   space pause   s snapshot   m mask overlay",
              x0, BOTTOM_Y - 54, 0.34, DIM)

        if paused:
            cx, cy = PX + MINI // 2, PY + MINI // 2
            cv2.rectangle(canvas, (cx - 58, cy - 22), (cx + 58, cy + 22), (0, 0, 0), -1)
            _text(canvas, "PAUSED", cx, cy + 7, 0.62, (80, 220, 255), align="c")
        return canvas

    def add_latency(self, ms: float) -> None:
        self.history.append(float(ms))
        if len(self.history) > 400:
            del self.history[:200]


def draw_roi_box(frame: np.ndarray, roi) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(out, (roi.x, roi.y), (roi.x + roi.w, roi.y + roi.h), (0, 200, 255), 2)
    _text(out, f"ROI {roi.source} {roi.w}x{roi.h} score={roi.score:.2f}",
          roi.x + 4, max(16, roi.y - 8), 0.5, (0, 220, 255))
    return out
