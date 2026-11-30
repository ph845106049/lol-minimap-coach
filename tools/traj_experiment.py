"""离线轨迹实验：验证「累计位移」能不能把静止装饰整批剔掉。

思路
----
4x 放大图上看得很清楚：英雄图标和塔徽章的内圈是**同一个东西**（闭合亮环），
低层外观特征分不开。但它们有一个绝对的物理差异——
    塔 / 野怪营地 / 基地装饰 / 插件倒计时 / 眼位  →  **永远在同一个点**
    英雄                                        →  **只要动过一次就算数**

本脚本把整段录像的候选连成轨迹，统计每条轨迹的位移量，再看标注帧上的
正样本落在哪类轨迹里。

用法：
    python tools/traj_experiment.py --source data/real/clip_a.mp4 --start 13 \
        --frames 300 --every 2 --k 0.065
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lolcoach.capture import ROILocator, VideoSource     # noqa: E402
from lolcoach.config import load_config                  # noqa: E402


def hough(crop, k, rmin=0.024, rmax=0.062):
    h, w = crop.shape[:2]
    S = min(h, w)
    min_r = max(6, int(round(rmin * S)))
    max_r = max(min_r + 3, int(round(rmax * S)))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    c = cv2.HoughCircles(cv2.medianBlur(gray, 3), cv2.HOUGH_GRADIENT, dp=1.2,
                         minDist=max(8, int(0.8 * min_r)), param1=90,
                         param2=max(8.0, k * S), minRadius=min_r, maxRadius=max_r)
    return np.zeros((0, 3)) if c is None else np.round(c[0]).astype(np.int32)


class SimpleTracker:
    """只求“这条轨迹总共走了多远”，不做平滑、不做 ID 稳定性的精修。"""

    def __init__(self, gate: float = 0.016, max_age: int = 4):
        self.gate = gate      # 归一化坐标门限
        self.max_age = max_age
        self.tracks = []      # each: dict(pts=[(t,nx,ny,r)], last_t)

    def update(self, t: int, cands: list) -> list:
        """cands: [(nx, ny, r)]，返回每个候选命中的 track 索引。"""
        used = set()
        ids = []
        for (nx, ny, r) in cands:
            best, bd = -1, 1e9
            for k, tr in enumerate(self.tracks):
                if k in used or t - tr["last_t"] > self.max_age:
                    continue
                px, py = tr["pts"][-1][1], tr["pts"][-1][2]
                d = max(abs(nx - px), abs(ny - py))
                if d < self.gate and d < bd:
                    best, bd = k, d
            if best < 0:
                self.tracks.append({"pts": [(t, nx, ny, r)], "last_t": t})
                best = len(self.tracks) - 1
            else:
                self.tracks[best]["pts"].append((t, nx, ny, r))
                self.tracks[best]["last_t"] = t
            used.add(best)
            ids.append(best)
        return ids


def traj_stats(tr) -> dict:
    pts = tr["pts"]
    n = len(pts)
    xs = np.array([p[1] for p in pts])
    ys = np.array([p[2] for p in pts])
    ts = np.array([p[0] for p in pts])
    path = float(np.sum(np.hypot(np.diff(xs), np.diff(ys)))) if n > 1 else 0.0
    chord = float(np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))
    bbox = float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min()))
    med = np.array([np.median(xs), np.median(ys)])
    mad = float(np.median(np.hypot(xs - med[0], ys - med[1])))
    # 相邻帧位移的**中位数**：小地图缩放切换会让位置整体跳一下，
    # 但那只是少数帧；用中位数就能把塔的“不动”和英雄的“一直在动”分开。
    step_med = float(np.median(np.hypot(np.diff(xs), np.diff(ys)))) if n > 2 else 0.0
    return {"n": n, "life": int(ts[-1] - ts[0] + 1), "path": path,
            "chord": chord, "bbox": bbox, "mad": mad, "step_med": step_med,
            "nx": float(xs.mean()), "ny": float(ys.mean())}


HERO_LAB = ROOT / "data/real/lab_a.json"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=13.0)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--k", type=float, default=0.065)
    ap.add_argument("--out", default="out/probe/traj.json")
    args = ap.parse_args(argv)

    cfg = load_config(None)
    src = VideoSource(args.source)
    if args.start > 0:
        src.cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    i0 = int(args.start * src.fps)
    idx = i0 - 1
    n = 0
    trk = SimpleTracker()
    hit_of = {}      # (frame, cand_i) -> track id  （cand_i 按 y/x 排序，和标注图一致）
    frames_meta = []
    while n < args.frames:
        frame, _ = src.read()
        if frame is None:
            break
        idx += 1
        n += 1
        if (idx - i0) % args.every:
            continue
        roi = loc.update(frame, idx)
        crop = roi.crop(frame)
        S = min(crop.shape[:2])
        cs = hough(crop, args.k)
        rows = sorted([(int(x), int(y), int(r)) for x, y, r in cs],
                      key=lambda c: (round(c[1] / 12), c[0]))
        cands = [(x / S, y / S, r) for x, y, r in rows]
        ids = trk.update(idx, cands)
        for i, tid in enumerate(ids, 1):
            hit_of[(idx, i)] = tid
        frames_meta.append({"frame": idx, "S": S, "n": len(rows),
                            "roi": roi.to_dict()})
    src.release()

    stats = [traj_stats(t) for t in trk.tracks]
    print(f"frames={len(frames_meta)}  cands={len(hit_of)}  tracks={len(stats)}")
    L = np.array([s["life"] for s in stats])
    P = np.array([s["path"] for s in stats])
    print(f"life   p10={np.percentile(L,10):.0f} med={np.median(L):.0f} p90={np.percentile(L,90):.0f}")
    print(f"path   p10={np.percentile(P,10):.3f} med={np.median(P):.3f} p90={np.percentile(P,90):.3f}")

    labels = json.loads(HERO_LAB.read_text(encoding="utf-8"))
    # 标注帧必须落在采样帧上（every=2 时 f390/450/510/570/630 都是偶数，命中）
    print("\n标注候选所在轨迹：")
    print(f"{'frame':>6s} {'i':>3s} {'hero':>4s} {'life':>5s} {'path':>7s} "
          f"{'chord':>7s} {'bbox':>7s} {'mad':>6s}")
    tp = fp = fn = tn = 0
    for fk, ids in labels.items():
        if not isinstance(ids, list):
            continue
        f = int(fk)
        for i in ids:
            tid = hit_of.get((f, i))
            if tid is None:
                print(f"{f:6d} {i:3d}  (未在采样帧上)")
                continue
            s = stats[tid]
            print(f"{f:6d} {i:3d} {'Y':>4s} {s['life']:5d} {s['path']:7.3f} "
                  f"{s['chord']:7.3f} {s['bbox']:7.3f} {s['mad']:6.3f}")

    # 用“轨迹是否移动过”做判据，统计所有候选级 P/R
    print("\n轨迹判据（path >= th 判为动态）：")
    for th in (0.010, 0.020, 0.030, 0.050, 0.080):
        tp = fp = fn = 0
        for fk, ids in labels.items():
            if not isinstance(ids, list):
                continue
            f = int(fk)
            hero_set = set(ids)
            for (fr, i), tid in hit_of.items():
                if fr != f:
                    continue
                dyn = stats[tid]["path"] >= th
                is_hero = i in hero_set
                if dyn and is_hero:
                    tp += 1
                elif dyn and not is_hero:
                    fp += 1
                elif not dyn and is_hero:
                    fn += 1
        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        f1 = 2 * pr * rc / max(1e-9, pr + rc)
        print(f"  path>={th:.3f}  TP={tp:3d} FP={fp:3d} FN={fn:3d}  "
              f"P={pr:.3f} R={rc:.3f} F1={f1:.3f}")

    dump = {"tracks": stats,
            "hit": {f"{k[0]}:{k[1]}": v for k, v in hit_of.items()}}
    outp = ROOT / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(dump, ensure_ascii=False), encoding="utf-8")
    print("dump ->", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
