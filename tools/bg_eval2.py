"""构建时域中位数背景，并在人工标注帧上验证背景差分的召回/精度。

用法：
    python tools/bg_eval2.py --source data/real/clip_a.mp4 --start 13 \
        --frames 2000 --every 3 --manifest out/lab2/a0/manifest.json \
        --labels data/real/lab_a.json --out out/probe/bg2_a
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

from lolcoach.capture import ROI, ROILocator            # noqa: E402
from lolcoach.config import load_config                  # noqa: E402
from lolcoach.bgdet import BgDetector, _fit, robust_std    # noqa: E402


def build(source, start, frames, every, n_sel, cache: Path, verbose=True):
    cfg = load_config(None)
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    cap = cv2.VideoCapture(str(ROOT / source))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    i0 = int(start * fps)
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    crops = []            # (crop, (x, y))
    idx = i0 - 1
    n = 0
    while n < frames:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        n += 1
        if (idx - i0) % every == 0:
            r = loc.update(frame, idx)
            crops.append((r.crop(frame).copy(), (int(r.x), int(r.y))))
    cap.release()
    if verbose:
        print(f"collected {len(crops)} crops, "
              f"sizes {sorted({c[0].shape[0] for c in crops})}")
    # 画布尺寸取众数；参考原点取“首个与该尺寸一致的裁剪”的原点
    sizes = [c[0].shape[0] for c in crops]
    S = int(np.bincount(np.array(sizes)).argmax())
    org = next(o for c, o in crops if c.shape[0] == S)
    det = BgDetector(np.zeros((S, S, 3), np.uint8), bg_origin=org)
    aligned = [det.to_ref(c, det.shift_for(o)) for c, o in crops]
    sel = np.linspace(0, len(aligned) - 1, min(n_sel, len(aligned))).astype(int)
    stack = np.stack([aligned[i] for i in sel]).astype(np.float32)
    bg = np.median(stack, axis=0).astype(np.uint8)
    std = robust_std(stack, bg).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, bg=bg, origin=np.array(org), std=std)
    if verbose:
        print("bg ->", cache, bg.shape, "origin", org,
              "std p50=%.1f p90=%.1f" % (np.percentile(std, 50), np.percentile(std, 90)))
    return bg, org


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=13.0)
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--bg-n", type=int, default=120)
    ap.add_argument("--thr", type=float, default=42.0)
    ap.add_argument("--min-area", type=int, default=110)
    ap.add_argument("--manifest", default="out/lab2/a0/manifest.json")
    ap.add_argument("--labels", default="data/real/lab_a.json")
    ap.add_argument("--cache", default="out/probe/bg2_a.npz")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--out", default="out/probe/bg2_a")
    args = ap.parse_args(argv)

    cache = ROOT / args.cache
    if args.rebuild or not cache.is_file():
        build(args.source, args.start, args.frames, args.every, args.bg_n, cache)
    dd = np.load(cache)
    bg, org, std = dd["bg"], tuple(int(v) for v in dd["origin"]), dd["std"]
    print("bg", bg.shape, "origin", org)
    det = BgDetector(bg, bg_origin=org, thr=args.thr, min_area=args.min_area,
                     bg_std=std)

    labels = json.loads((ROOT / args.labels).read_text(encoding="utf-8"))
    man = json.loads((ROOT / args.manifest).read_text(encoding="utf-8"))
    by_frame = {fr["frame"]: fr for fr in man["frames"]}
    outd = ROOT / args.out
    outd.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(ROOT / args.source))
    tot_h = tot_hit = 0
    tot_b = 0
    for f in sorted(int(k) for k in labels if str(k).isdigit()):
        fr = by_frame.get(f)
        if fr is None:
            print(f"f{f}: 不在 manifest")
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        roi = ROI.from_dict(fr["roi"])
        crop = roi.crop(img)
        dx, dy = det.shift_for((roi.x, roi.y))
        blobs = det.detect(crop, shift=(dx, dy))
        heroes = labels[str(f)]
        # 候选中心是 crop 像素坐标；对齐后 ref 坐标 = crop 坐标 - (dx, dy)
        hp = [(c["x"] - dx, c["y"] - dy)
              for c in fr["cands"] if c["i"] in heroes]
        hit = 0
        for (hx, hy) in hp:
            if any(np.hypot(hx - b.cx, hy - b.cy) < 1.3 * max(6.0, b.r)
                   or (b.x - 3 <= hx <= b.x + b.w + 3 and b.y - 3 <= hy <= b.y + b.h + 3)
                   for b in blobs):
                hit += 1
        tot_h += len(hp)
        tot_hit += hit
        tot_b += len(blobs)
        print(f"f{f}: heroes={len(hp)} covered={hit} blobs={len(blobs)} "
              f"shift=({dx:+.0f},{dy:+.0f}) "
              f"areas={sorted([b.area for b in blobs], reverse=True)[:8]}")
        # 可视化
        ref = det.to_ref(crop, (dx, dy))
        vis = ref.copy()
        for b in blobs:
            cv2.rectangle(vis, (b.x, b.y), (b.x + b.w, b.y + b.h), (0, 255, 0), 1)
        for (hx, hy) in hp:
            cv2.drawMarker(vis, (int(hx), int(hy)), (0, 0, 255), cv2.MARKER_CROSS, 7, 1)
        tri = np.hstack([ref, bg, vis])
        cv2.imwrite(str(outd / f"bgv_f{f:06d}.png"),
                    cv2.resize(tri, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
    print(f"\n召回 = {tot_hit}/{tot_h} = {tot_hit / max(1, tot_h):.3f}   "
          f"平均 blob 数/帧 = {tot_b / 5:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
