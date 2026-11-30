"""验证「时域中位数背景 + 差分」能否把静止物（塔/装饰/地形）整体消掉。

前提：小地图本身不滚动，是同一张静态图渲染的。因此对任意像素，
在整个片段里绝大多数时间都是地图底色，中位数即为纯背景。
英雄图标会移动，凡是“当前位置与背景不同”的地方就是动态覆盖物。

与之前 frame-diff 实验的区别：frame-diff 在两帧之间，英雄走得慢时
新旧位置重叠、差值只有一圈；中位数背景是全局最优估计，只留下当前
覆盖物本体，形状完整。

用法：
    python tools/bg_experiment.py --source data/real/clip_a.mp4 --start 13 \
        --frames 2000 --every 4 --show 400,720,1040
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lolcoach.capture import ROILocator          # noqa: E402
from lolcoach.config import load_config          # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=13.0)
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--show", default="400,720,1040")
    ap.add_argument("--bg-n", type=int, default=80, help="取多少张算中位数")
    ap.add_argument("--thr", type=float, default=42.0, help="差分阈值（BGR 绝对差之和）")
    ap.add_argument("--out", default="out/probe/bg")
    args = ap.parse_args(argv)

    outd = ROOT / args.out
    outd.mkdir(parents=True, exist_ok=True)
    cfg = load_config(None)
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    cap = cv2.VideoCapture(str(ROOT / args.source))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    i0 = int(args.start * fps)
    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)

    show = {int(v) for v in args.show.split(",") if v.strip()}
    sz = 368
    keep, want_show = [], {}
    idx = i0 - 1
    n = 0
    while n < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        n += 1
        roi = loc.update(frame, idx)
        crop = cv2.resize(roi.crop(frame), (sz, sz), interpolation=cv2.INTER_AREA)
        if idx in show:
            want_show[idx] = crop.copy()
        if (idx - i0) % args.every:
            continue
        keep.append(crop.astype(np.uint8))
    cap.release()
    print(f"collected {len(keep)} crops; sizes vary -> normalized to {sz}")

    sel = np.linspace(0, len(keep) - 1, min(args.bg_n, len(keep))).astype(int)
    bg = np.median(np.stack([keep[i] for i in sel]), axis=0).astype(np.uint8)
    cv2.imwrite(str(outd / "bg.png"), bg)
    print("bg ->", outd / "bg.png")

    for f, crop in want_show.items():
        diff = np.abs(crop.astype(np.int16) - bg.astype(np.int16)).sum(axis=2)
        mask = (diff > args.thr).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        nlab, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
        blobs = [(int(stats[i, cv2.CC_STAT_AREA]), cent[i]) for i in range(1, nlab)
                 if stats[i, cv2.CC_STAT_AREA] >= 60]
        print(f"f{f}: blobs>=60px = {len(blobs)} areas={[b[0] for b in blobs]}")
        # 三联图：原图 / 背景 / 差分遮罩
        tri = np.hstack([crop, bg, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
        z = cv2.resize(tri, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(outd / f"bg_f{f}.png"), z)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
