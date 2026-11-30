"""指标：帧率、推理延迟、相对 ground truth 的识别准确性。"""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class Meter:
    """滑动窗口延迟统计（毫秒）。"""

    def __init__(self, maxlen: int = 2000):
        self.values: deque = deque(maxlen=maxlen)

    def add(self, ms: float) -> None:
        self.values.append(float(ms))

    def __len__(self) -> int:
        return len(self.values)

    def stats(self) -> Dict[str, float]:
        if not self.values:
            return {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
        arr = np.fromiter(self.values, dtype=np.float64, count=len(self.values))
        return {"mean": float(arr.mean()), "median": float(np.median(arr)),
                "p95": float(np.percentile(arr, 95)), "max": float(arr.max())}


def _greedy_match(gt: Sequence[dict], pred: Sequence[dict], thresh: float):
    pairs = []
    for gi, g in enumerate(gt):
        for pi, p in enumerate(pred):
            d = math.hypot(g["x"] - p["x"], g["y"] - p["y"])
            if d <= thresh:
                pairs.append((d, gi, pi))
    pairs.sort(key=lambda t: t[0])
    used_g, used_p, matched = set(), set(), []
    for d, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matched.append((gi, pi, d))
    return matched, used_g, used_p


def evaluate(gt: dict, preds: Dict[int, List[dict]], dist_thresh: float,
             map_size: Optional[float] = None) -> dict:
    """gt 与 preds 均为“帧号 -> 目标列表”，坐标统一为整帧像素坐标。"""
    frames = gt.get("frames_data", [])
    gt_by_frame: Dict[int, List[dict]] = {int(f["i"]): f.get("champions", []) for f in frames}
    map_size = map_size or float(gt.get("map_size", 0) or 0)

    tp = fp = fn = 0
    errs: List[float] = []
    team_ok = 0
    team_total = 0
    per_team = {"enemy": [0, 0], "ally": [0, 0]}  # [tp, gt 数]
    switches = 0
    id_map: Dict[str, int] = {}
    frames_evaluated = 0

    # 只评估真正跑过的帧（支持 --max-frames 截断）
    for i in sorted(set(gt_by_frame.keys()) & set(preds.keys())):
        gts = gt_by_frame[i]
        ps = preds.get(i, [])
        matched, used_g, used_p = _greedy_match(gts, ps, dist_thresh)
        frames_evaluated += 1
        tp += len(matched)
        fp += len(ps) - len(used_p)
        fn += len(gts) - len(used_g)

        for g in gts:
            if g["team"] in per_team:
                per_team[g["team"]][1] += 1

        for gi, pi, d in matched:
            errs.append(d)
            g, p = gts[gi], ps[pi]
            team_total += 1
            if g["team"] == p["team"]:
                team_ok += 1
            if g["team"] in per_team:
                per_team[g["team"]][0] += 1
            gid = str(g.get("id", f"g{gi}"))
            pid = int(p.get("track_id", -1))
            if gid in id_map and id_map[gid] != pid:
                switches += 1
            id_map[gid] = pid

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    mean_err = float(np.mean(errs)) if errs else 0.0
    p95_err = float(np.percentile(errs, 95)) if errs else 0.0
    gt_total = sum(len(gt_by_frame[i]) for i in set(gt_by_frame) & set(preds))

    return {
        "frames_evaluated": frames_evaluated,
        "gt_total": gt_total,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "team_accuracy": round(team_ok / team_total, 4) if team_total else 0.0,
        "mean_pos_err_px": round(mean_err, 2),
        "p95_pos_err_px": round(p95_err, 2),
        "mean_pos_err_norm": round(mean_err / map_size, 5) if map_size else None,
        "id_switch_rate": round(switches / max(1, team_total), 4),
        "dist_thresh_px": round(dist_thresh, 2),
        "per_team_recall": {
            k: round(v[0] / v[1], 4) if v[1] else None for k, v in per_team.items()
        },
    }
