"""运动显著性实验：用中位数背景减除分离“会动的东西”。

原理
----
小地图的地形、塔、野怪营地、基地装饰**整局都不变**，只有英雄图标在移动。
所以最近 N 帧逐像素取中位数 = 一张“没有英雄的地图”，当前帧减它，
差值大的地方就是“此刻有东西在动”。

这对「圆形塔徽章 vs 英雄头像」是降维打击：两者单帧外观像到 CNN 都分不开，
但塔的差值恒为 0。

已知代价：站桩不动的英雄差值也是 0（会被当背景吸收）。所以它只能作为
**附加证据**，不能单独当判据——最终仍要和外观分、轨迹历史一起看。

用法：
    python tools/motion_experiment.py --source data/real/clip_a.mp4 --start 13 \
        --frames 1400 --every 2
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from lolcoach.capture import ROILocator, VideoSource     # noqa: E402
from lolcoach.config import load_config                  # noqa: E402
from lolcoach.ringfeat import refine                     # noqa: E402
from label_sheet import hough                            # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=13.0)
    ap.add_argument("--frames", type=int, default=1400)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--k", type=float, default=0.065)
    ap.add_argument("--bg", type=int, default=41, help="背景窗口（帧数，取中位数）")
    ap.add_argument("--labels", default="data/real/lab_a.json")
    ap.add_argument("--out", default="out/probe/motion.json")
    args = ap.parse_args(argv)

    cfg = load_config(None)
    src = VideoSource(str(ROOT / args.source))
    if args.start > 0:
        src.cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    labels = json.loads((ROOT / args.labels).read_text(encoding="utf-8"))
    i0 = int(args.start * src.fps)
    idx = i0 - 1
    n = 0
    buf = deque(maxlen=args.bg)
    last_size = None
    rows_out = []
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
        if crop.shape != last_size or last_size is None:
            if crop.shape != last_size:
                buf.clear()          # 小地图缩放/移动 → 旧背景作废
            last_size = crop.shape
        buf.append(crop.astype(np.int16))
        if len(buf) < 5:
            continue
        # 用“当前帧 - 窗口内最早一帧”代替中位数：中位数要对 41 张图做排序，
        # 每帧 0.3s 太慢；而静止背景在这两帧里完全一样，差值同样为 0。
        old = buf[0]
        if old.shape != crop.shape:
            continue
        diff = np.abs(crop.astype(np.int16) - old).sum(axis=2).astype(np.float32)
        diff = cv2.GaussianBlur(diff, (3, 3), 0)
        S = min(crop.shape[:2])
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        rows = sorted([(int(x), int(y), int(r)) for x, y, r in hough(crop, args.k)],
                      key=lambda c: (round(c[1] / 12), c[0]))
        heroes = set(labels.get(str(idx), []))
        for i, (x, y, r) in enumerate(rows, 1):
            nx, ny, nr, _ = refine(gray, float(x), float(y), float(r), n_pos=3, n_rad=2)
            yy, xx = np.mgrid[0:crop.shape[0], 0:crop.shape[1]]
            disk = (xx - nx) ** 2 + (yy - ny) ** 2 <= (nr * 0.9) ** 2
            mo = float(diff[disk].mean()) if disk.any() else 0.0
            rows_out.append({"frame": idx, "i": i, "hero": i in heroes,
                             "r_ratio": round(nr / S, 4), "motion": round(mo, 2)})
    src.release()

    pos = [r for r in rows_out if r["hero"]]
    neg = [r for r in rows_out if not r["hero"]]
    print(f"pos={len(pos)} neg={len(neg)}")
    for nm, arr in (("hero", pos), ("non ", neg)):
        v = np.array([r["motion"] for r in arr])
        if v.size:
            print(f"  {nm} motion p5={np.percentile(v,5):7.1f} p25={np.percentile(v,25):7.1f} "
                  f"med={np.median(v):7.1f} p75={np.percentile(v,75):7.1f} "
                  f"p95={np.percentile(v,95):7.1f}")
    print("\n按 motion 阈值：")
    allv = np.array([r["motion"] for r in rows_out])
    lab = np.array([r["hero"] for r in rows_out])
    for th in np.percentile(allv, [10, 25, 40, 50, 60, 75]):
        pred = allv >= th
        tp = float((pred & lab).sum())
        fp = float((pred & ~lab).sum())
        fn = float((~pred & lab).sum())
        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        print(f"  th={th:6.1f}  TP={tp:3.0f} FP={fp:3.0f} FN={fn:3.0f}  "
              f"P={pr:.3f} R={rc:.3f}")
    outp = ROOT / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rows_out), encoding="utf-8")
    print("->", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
