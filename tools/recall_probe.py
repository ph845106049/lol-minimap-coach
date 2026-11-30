"""第四阶段：消失事件召回率抽样探针（cross-backend 真值）。

精确率可以用「事件处有没有图标」来判，召回率必须有真值。本项目没有人工
逐帧标注的全量真值，因此采用**独立后端的轨迹法**构造交叉真值：

1. 在选定时间窗内，用 ``ring`` 检测器（系统主链路是 ``bg``，算法不同）
   逐帧检测敌方图标；
2. 帧间最近邻关联成轨迹（容差 14px，允许 <=0.35s 的短暂丢帧）；
3. 轨迹「连续可见 >= 8 帧，随后连续 >= 1500ms 不可见」→ 记一条真值消失
   （时刻取最后可见帧，位置取最后可见坐标）；
4. 与系统输出的 enemy vanish 事件按「时间 <=1.5s 且 距离 <=30px」匹配。

输出 ``recall.json``：每窗 gt/hit/sys/match、总表、漏报明细 ``missed``、
窗内未被真值解释的系统事件 ``extra``（第二视角的精确率交叉验证）。

注意：这是**跨后端交叉验证**，不是人工标注；ring 与 bg 各自的系统性偏差
会体现在报告里，因此结论按「估计值」呈现，不宣称绝对真值。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.capture import resolve_roi            # noqa: E402
from lolcoach.config import load_config             # noqa: E402
from lolcoach.detector import build_detector        # noqa: E402

MATCH_DT_MS = 1500.0
MATCH_DPX = 30.0
LINK_TOL = 14.0
LINK_GAP_S = 0.35
MIN_VISIBLE = 8
GAP_MS = 1500.0


class Tr:
    """一条 ring 轨迹：按帧保存 (frame, x, y)。"""

    __slots__ = ("tid", "pts", "last_f")

    def __init__(self, tid: int, f: int, x: float, y: float):
        self.tid = tid
        self.pts: List[Tuple[int, float, float]] = [(f, x, y)]
        self.last_f = f

    def add(self, f: int, x: float, y: float) -> None:
        self.pts.append((f, x, y))
        self.last_f = f


def _probe_window(cap, det, cfg, f0: int, f1: int, fps: float):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    tracks: List[Tr] = []
    next_id = 1
    frames_read = 0
    for fi in range(f0, f1):
        ok, fr = cap.read()
        if not ok:
            break
        frames_read += 1
        roi = resolve_roi(fr, cfg, None, None)
        crop = roi.crop(fr)
        dets = [d for d in det.detect(crop) if d.team == "enemy"]
        used = set()
        for d in dets:
            best, bd = None, 1e9
            max_gap = int(fps * LINK_GAP_S)
            for t in tracks:
                if t.tid in used or (fi - t.last_f) > max_gap:
                    continue
                dist = float(np.hypot(t.pts[-1][1] - d.x, t.pts[-1][2] - d.y))
                if dist <= LINK_TOL and dist < bd:
                    best, bd = t, dist
            if best is None:
                tracks.append(Tr(next_id, fi, d.x, d.y))
                used.add(next_id)
                next_id += 1
            else:
                best.add(fi, d.x, d.y)
                used.add(best.tid)
    if frames_read == 0:
        return [], 0, 0
    last_frame = f0 + frames_read - 1

    gts: List[dict] = []
    for t in tracks:
        if len(t.pts) < MIN_VISIBLE:
            continue
        # 轨迹内部长缺口：英雄离开视野后又回来
        for (fa, xa, ya), (fb, _xb, _yb) in zip(t.pts, t.pts[1:]):
            if (fb - fa) / fps * 1000.0 >= GAP_MS:
                gts.append({"last_f": fa, "x": xa, "y": ya,
                            "visible": len([p for p in t.pts if p[0] <= fa]),
                            "kind": "inner"})
        # 轨迹尾部静默到窗口结束
        last = t.pts[-1]
        if (last_frame - last[0]) / fps * 1000.0 >= GAP_MS:
            gts.append({"last_f": last[0], "x": last[1], "y": last[2],
                        "visible": len(t.pts), "kind": "tail"})
    gts.sort(key=lambda g: g["last_f"])
    dedup: List[dict] = []
    for g in gts:
        if dedup and g["last_f"] - dedup[-1]["last_f"] <= int(fps * 0.5) and \
                float(np.hypot(g["x"] - dedup[-1]["x"],
                               g["y"] - dedup[-1]["y"])) <= MATCH_DPX:
            continue
        dedup.append(g)
    return dedup, len(tracks), frames_read


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="每段: 名称=事件JSON=源视频")
    ap.add_argument("--windows", nargs="+", required=True,
                    help="每窗: 名称前缀=起始秒:结束秒")
    ap.add_argument("--out", default="out/stage4/recall")
    args = ap.parse_args()

    cfg = load_config(None)
    cfg["detector"]["backend"] = "ring"
    det = build_detector(cfg)
    runs = {}
    for spec in args.runs:
        name, ej, src = spec.split("=")
        rep = json.loads(Path(ej).read_text(encoding="utf-8"))
        runs[name] = {"src": src, "ev": rep["events"]}

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    total_gt = total_hit = total_sys = total_sys_hit = 0
    report = {"windows": [], "missed": [], "extra": []}

    for spec in args.windows:
        wname, span = spec.split("=")
        a, b = span.split(":")
        t0, t1 = float(a), float(b)
        rname = next((k for k in runs if wname.startswith(k)), None)
        if rname is None:
            print(f"!! 窗口 {wname} 无法匹配视频")
            continue
        r = runs[rname]
        cap = cv2.VideoCapture(r["src"])
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        gts, ntr, nfr = _probe_window(cap, det, cfg,
                                      int(t0 * fps), int(t1 * fps), fps)
        cap.release()

        sys_ev = [e for e in r["ev"]
                  if e["type"] == "vanish" and e["team"] == "enemy"
                  and t0 * 1000.0 <= float(e.get("last_seen_t_ms") or e["t_ms"]) < t1 * 1000.0]
        # 一对一匹配：先枚举候选对，按时间差升序贪心分配，避免多个真值
        # 争抢同一条系统事件（会把精确率虚高）。
        pairs = []
        for gi, g in enumerate(gts):
            gm = g["last_f"] / fps * 1000.0
            for ei, e in enumerate(sys_ev):
                em = float(e.get("last_seen_t_ms") or e["t_ms"])
                dt = abs(em - gm)
                if dt > MATCH_DT_MS:
                    continue
                dist = float(np.hypot(e["x"] - g["x"], e["y"] - g["y"]))
                if dist <= MATCH_DPX:
                    pairs.append((dt, dist, gi, ei))
        pairs.sort()
        hit, matched_ev = set(), set()
        for _dt, _dp, gi, ei in pairs:
            if gi in hit or ei in matched_ev:
                continue
            hit.add(gi)
            matched_ev.add(ei)
        for gi, g in enumerate(gts):
            if gi not in hit:
                report["missed"].append({
                    "window": wname,
                    "t_ms": round(g["last_f"] / fps * 1000.0),
                    "x": round(g["x"], 1), "y": round(g["y"], 1),
                    "visible": g["visible"], "kind": g["kind"]})
        for ei, e in enumerate(sys_ev):
            if ei not in matched_ev:
                report["extra"].append({"window": wname, "event_id": e["event_id"],
                                        "slot_id": e["slot_id"], "t_ms": e["t_ms"],
                                        "x": e["x"], "y": e["y"],
                                        "confidence": e["confidence"]})

        rw = {"window": wname, "video": rname, "t0": t0, "t1": t1,
              "frames": nfr, "tracks": ntr,
              "gt": len(gts), "gt_matched": len(hit),
              "sys": len(sys_ev), "sys_matched": len(matched_ev),
              "recall": round(len(hit) / max(1, len(gts)), 4),
              "precision": round(len(matched_ev) / max(1, len(sys_ev)), 4)}
        report["windows"].append(rw)
        total_gt += len(gts)
        total_hit += len(hit)
        total_sys += len(sys_ev)
        total_sys_hit += len(matched_ev)
        print(f"{wname:16s} gt={len(gts):3d} hit={len(hit):3d} "
              f"recall={rw['recall']:6.1%} | sys={len(sys_ev):3d} "
              f"match={len(matched_ev):3d} prec={rw['precision']:6.1%}")

    report["total"] = {"gt": total_gt, "gt_matched": total_hit,
                       "sys": total_sys, "sys_matched": total_sys_hit,
                       "recall": round(total_hit / max(1, total_gt), 4),
                       "precision": round(total_sys_hit / max(1, total_sys), 4)}
    print(f"{'合计':16s} gt={total_gt:3d} hit={total_hit:3d} "
          f"recall={report['total']['recall']:6.1%} | sys={total_sys:3d} "
          f"match={total_sys_hit:3d} prec={report['total']['precision']:6.1%}")
    (out_root / "recall.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
