"""验证「贴屏边角锚定 + 固定尺寸裁剪」能否把 ROI 抖动完全消掉。

现象：ROILocator 给出的框在 (16,665,374) / (24,672,367) / (23,671,368) 之间跳，
但这三种框的**右下角都是 (391,1039)**——小地图紧贴屏幕右下角，定位误差
全部发生在左上（把“举报”侧条、外框一起算进去了）。

所以只要按“离屏幕最近的角”锚定、并固定裁剪尺寸，裁剪内容就逐像素对齐，
时域中位数背景才可能成立。这个锚定也顺便修正了定位误差本身。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lolcoach.capture import ROILocator, ROI       # noqa: E402
from lolcoach.config import load_config            # noqa: E402


def anchor_corner(roi: ROI, shape) -> str:
    """返回 roi 最贴近屏幕的角：tl/tr/bl/br。"""
    H, W = shape[:2]
    dl, dr = roi.x, W - (roi.x + roi.w)
    dt, db = roi.y, H - (roi.y + roi.h)
    vert = "t" if dt <= db else "b"
    horz = "l" if dl <= dr else "r"
    return vert + horz


def stable_crop(frame, roi: ROI, size: int, corner: str | None = None):
    H, W = frame.shape[:2]
    c = corner or anchor_corner(roi, frame.shape)
    x = roi.x if "l" in c else roi.x + roi.w - size
    y = roi.y if "t" in c else roi.y + roi.h - size
    # 若锚定角在左/上，尺寸差也要往右/下补，保证窗口尺寸恒定
    if "l" in c:
        x = roi.x
    if "t" in c:
        y = roi.y
    x0, y0 = max(0, min(W - size, x)), max(0, min(H - size, y))
    return frame[y0:y0 + size, x0:x0 + size], (x0, y0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=13.0)
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--show", default="390,720,1040")
    ap.add_argument("--bg-n", type=int, default=80)
    ap.add_argument("--thr", type=float, default=42.0)
    ap.add_argument("--min-area", type=int, default=120)
    ap.add_argument("--cache", default="out/probe/bgA.npz")
    ap.add_argument("--out", default="out/probe/bg2")
    args = ap.parse_args(argv)

    cfg = load_config(None)
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    cap = cv2.VideoCapture(str(ROOT / args.source))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    i0 = int(args.start * fps)
    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)

    show = {int(v) for v in args.show.split(",") if v.strip()}
    keep, want, origins = [], {}, {}
    sizes = []
    idx = i0 - 1
    n = 0
    while n < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        n += 1
        roi = loc.update(frame, idx)
        sizes.append(roi.w)
        if idx in show:
            want[idx] = (frame.copy(), roi)
    cap.release()
    size = int(round(float(np.median(sizes))))
    print(f"modal crop size = {size} (sizes seen: {sorted(set(sizes))})")

    # 第二遍：用固定 size + 锚定角收集
    cap = cv2.VideoCapture(str(ROOT / args.source))
    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)
    idx = i0 - 1
    n = 0
    loc2 = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                      min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    show_crop = {}
    corners = {}
    while n < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        n += 1
        roi = loc2.update(frame, idx)
        c = anchor_corner(roi, frame.shape)
        corners[c] = corners.get(c, 0) + 1
        sc, org = stable_crop(frame, roi, size, c)
        if sc.shape[0] != size or sc.shape[1] != size:
            continue
        if (idx - i0) % args.every == 0:
            keep.append(sc.copy())
        if idx in show:
            show_crop[idx] = sc.copy()
    cap.release()
    print("anchor corners:", corners, "crops:", len(keep))

    sel = np.linspace(0, len(keep) - 1, min(args.bg_n, len(keep))).astype(int)
    bg = np.median(np.stack([keep[i] for i in sel]), axis=0).astype(np.uint8)
    np.savez_compressed(ROOT / args.cache, bg=bg)
    outd = ROOT / args.out
    outd.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(outd / "bg.png"), bg)

    for f, crop in show_crop.items():
        diff = np.abs(crop.astype(np.int16) - bg.astype(np.int16)).sum(axis=2)
        m = (diff > args.thr).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        nl, lab, st, ce = cv2.connectedComponentsWithStats(m, 8)
        areas = [int(st[i, cv2.CC_STAT_AREA]) for i in range(1, nl)
                 if st[i, cv2.CC_STAT_AREA] >= args.min_area]
        print(f"f{f}: blobs={len(areas)} areas={sorted(areas, reverse=True)[:12]}")
        vis = crop.copy()
        for i in range(1, nl):
            if st[i, cv2.CC_STAT_AREA] < args.min_area:
                continue
            cv2.rectangle(vis, (st[i, 0], st[i, 1]),
                          (st[i, 0] + st[i, 2], st[i, 1] + st[i, 3]), (0, 255, 0), 1)
        tri = np.hstack([crop, bg, vis])
        z = cv2.resize(tri, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(outd / f"trio_f{f:06d}.png"), z)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
