"""轻量质点跟踪：把逐帧检测串成带稳定 ID 的轨迹。

用途：输出“同一英雄的连续坐标”，为后续（第二阶段）意图/走位分析打基础。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .detector import Detection


@dataclass
class Track:
    tid: int
    team: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1
    age: int = 0          # 连续丢失帧数
    first_frame: int = 0
    last_frame: int = 0
    hero: str | None = None
    # 最近一次命中时的检测置信度。第二阶段事件引擎用它给事件置信度加权，
    # 不参与任何匹配计算，加这个字段对第一阶段的行为零影响。
    conf: float = 0.0

    @property
    def label(self) -> str:
        prefix = "E" if self.team == "enemy" else "A"
        return f"{prefix}{self.tid}"

    def to_dict(self) -> dict:
        return {"track_id": self.tid, "label": self.label, "team": self.team,
                "x": round(self.x, 2), "y": round(self.y, 2),
                "vx": round(self.vx, 2), "vy": round(self.vy, 2),
                "hits": self.hits, "age": self.age, "hero": self.hero,
                "conf": round(self.conf, 3)}


class CentroidTracker:
    def __init__(self, cfg: dict):
        t = cfg["tracker"]
        self.gate_scale = float(t["gate_scale"])
        self.max_age = int(t["max_age"])
        self.alpha = float(t["smooth"])
        self.tracks: Dict[int, Track] = {}
        self._next = {"enemy": 1, "ally": 1}
        self._key = 0

    def update(self, dets: List[Detection], frame_idx: int) -> List[Track]:
        for tr in self.tracks.values():
            tr.age += 1

        # 构造代价矩阵（同队 + 门限内）
        cand = []
        tids = list(self.tracks.keys())
        for ti, tid in enumerate(tids):
            tr = self.tracks[tid]
            for di, d in enumerate(dets):
                if d.team != tr.team:
                    continue
                dist = float(np.hypot(d.x - tr.x, d.y - tr.y))
                gate = self.gate_scale * max(d.r, 4.0) + 4.0
                if dist <= gate:
                    cand.append((dist, ti, di))
        cand.sort(key=lambda c: c[0])

        used_t, used_d = set(), set()
        for dist, ti, di in cand:
            if ti in used_t or di in used_d:
                continue
            tid = tids[ti]
            tr, d = self.tracks[tid], dets[di]
            px = tr.x + tr.vx
            py = tr.y + tr.vy
            nx = px + self.alpha * (d.x - px)
            ny = py + self.alpha * (d.y - py)
            tr.vx = nx - tr.x
            tr.vy = ny - tr.y
            tr.x, tr.y = nx, ny
            tr.hits += 1
            tr.age = 0
            tr.last_frame = frame_idx
            tr.conf = float(getattr(d, "conf", 0.0) or 0.0)
            if d.hero and not tr.hero:
                tr.hero = d.hero
            d.track_id = tr.tid
            used_t.add(ti)
            used_d.add(di)

        for di, d in enumerate(dets):
            if di in used_d:
                continue
            # 队色判定可能给出 unknown（图标被遮挡/描边被吃掉），
            # 这里必须按队伍懒初始化，否则 KeyError 直接把整条管线崩掉。
            nid = self._next.get(d.team, 1)
            self._next[d.team] = nid + 1
            self._key += 1
            self.tracks[self._key] = Track(
                tid=nid, team=d.team, x=d.x, y=d.y,
                first_frame=frame_idx, last_frame=frame_idx, hero=d.hero,
                conf=float(getattr(d, "conf", 0.0) or 0.0),
            )
            d.track_id = nid
        # 清理过期轨迹
        for tid in [t for t, tr in self.tracks.items() if tr.age > self.max_age]:
            del self.tracks[tid]

        return [tr for tr in self.tracks.values() if tr.age == 0]
