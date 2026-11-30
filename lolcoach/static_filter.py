"""静态目标抑制。

真实录像里最大的误报来源不是“长得像英雄”的动态物体，而是**固定不动的
地图装饰**：防御塔徽章、基地水晶、野区花纹、右上角那片环状装饰。它们在任何
单帧上都和英雄图标一样是“圆形 + 队色描边”，纯外观判据分不开。

但它们在整段录像里位置一模一样，而英雄一定会动。所以这里用最轻的时序判据
做二次过滤：

    在同一个 16px 网格内，**连续 N 帧都有检出、且这段连续期内的位置跨度
    <= 8px** -> 判为静态图标，丢弃。

只维护一张按网格聚合的小字典，每帧 O(检出数)，没有任何图像运算。
`gap_reset` 允许中间漏检几帧（检测本身有闪烁），超过就重新计时。

代价：**原地静止超过 N 帧的英雄会被误抑制**。16px 在 307px 小地图上约等于
780 游戏单位，2.5 秒内位移不到这个量级的英雄本来也不在参与战斗，
属于可接受的取舍；`static_frames` 可调，`--no-static` 可整段关闭。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class _Cell:
    run: int = 0            # 当前连续命中帧数
    hits: int = 0           # 累计命中次数（仅统计用）
    last: int = -999        # 最后一次命中的帧号
    min_x: float = 0.0
    max_x: float = 0.0
    min_y: float = 0.0
    max_y: float = 0.0


class StaticSuppressor:
    """按网格统计“连续静止检出”，过滤固定位置的地图装饰。"""

    def __init__(self, cell: int = 16, static_frames: int = 75,
                 jitter: float = 8.0, gap_reset: int = 15):
        self.cell = max(4, int(cell))
        self.static_frames = int(static_frames)
        self.jitter = float(jitter)
        self.gap_reset = int(gap_reset)
        self.cells: Dict[Tuple[int, int], _Cell] = {}
        self.suppressed = 0
        self.seen = 0
        self.marks: List[Tuple[int, int]] = []   # 判定为静态的格（供调试可视化）

    def _key(self, x: float, y: float) -> Tuple[int, int]:
        return int(x // self.cell), int(y // self.cell)

    def filter(self, dets: List, idx: int) -> List:
        """返回过滤后的检出，同时更新统计。dets 需有 x/y 属性。"""
        if not dets:
            return dets
        out = []
        for d in dets:
            k = self._key(d.x, d.y)
            c = self.cells.get(k)
            if c is None or idx - c.last > self.gap_reset:
                c = _Cell(1, 1, idx, d.x, d.x, d.y, d.y)
                self.cells[k] = c
            else:
                c.run += 1
                c.hits += 1
                c.last = idx
                c.min_x, c.max_x = min(c.min_x, d.x), max(c.max_x, d.x)
                c.min_y, c.max_y = min(c.min_y, d.y), max(c.max_y, d.y)
            self.seen += 1
            static = (c.run >= self.static_frames
                      and (c.max_x - c.min_x) <= self.jitter
                      and (c.max_y - c.min_y) <= self.jitter)
            if static:
                self.suppressed += 1
                if (k[0], k[1]) not in self.marks:
                    self.marks.append((k[0], k[1]))
                continue
            out.append(d)
        if len(self.cells) > 4096:
            for k in [k for k, c in self.cells.items() if idx - c.last > 900]:
                self.cells.pop(k, None)
        return out

    def static_boxes(self) -> List[Tuple[int, int, int, int]]:
        """已判定为静态的格子，转成像素矩形（调试/可视化用）。"""
        c = self.cell
        out = []
        for k, cell in self.cells.items():
            if (cell.run >= self.static_frames
                    and (cell.max_x - cell.min_x) <= self.jitter
                    and (cell.max_y - cell.min_y) <= self.jitter):
                out.append((k[0] * c, k[1] * c, c, c))
        return out

    def stats(self) -> dict:
        return {"suppressed": self.suppressed, "seen": self.seen,
                "ratio": round(self.suppressed / max(1, self.seen), 3),
                "cells": len(self.cells), "static_cells": len(self.static_boxes())}
