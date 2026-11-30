"""背景差分检测器的精度/召回评估。

GT 的构造：人工标注是「哪些候选编号落在英雄头像上」，而一个英雄常被
2~3 个候选同时命中，所以先把标注候选按 1.2r 聚类去重，得到唯一的英雄中心，
再与检测结果做一对一匹配。

用法：
    python tools/eval_bg.py --source data/real/clip_a.mp4 \
        --manifest out/lab2/a0/manifest.json --labels data/real/lab_a.json \
        --cache out/probe/bg2_a.npz --out out/probe/evalbg_a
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

from lolcoach.capture import ROI                      # noqa: E402
from lolcoach.bgdet import BgDetector                  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
from label_sheet import hough                          # noqa: E402


def gated_hough(ref, mask, r_typ, k=0.065, pad=5):
    """霍夫给精确圆心，背景差分做闸门。

    霍夫单独用的毛病是它会把炮塔徽章、菱形装饰、爪印都当圆（它们是静止的）；
    背景差分的毛病是把重叠英雄并成一团、还给不出圆心。
    两者互补：差分只回答“这里此刻有动态覆盖物”，霍夫只回答“圆心在哪”。
    """
    md = cv2.dilate(mask, np.ones((pad, pad), np.uint8))
    cands = [(float(x), float(y), float(r)) for x, y, r in hough(ref, k)]
    kept = []
    for (x, y, r) in cands:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= yi < md.shape[0] and 0 <= xi < md.shape[1] and md[yi, xi] > 0:
            kept.append((x, y, r))
    kept.sort(key=lambda c: -c[2])
    final = []
    for c in kept:
        if any(np.hypot(c[0] - k2[0], c[1] - k2[1]) < 1.0 * r_typ for k2 in final):
            continue
        final.append(c)
    return final


def dedup_gt(pts, r_typ):
    """把同一英雄的多个候选合并成一个中心（贪心聚类）。"""
    out = []
    for (x, y) in pts:
        hit = -1
        for i, (gx, gy, n) in enumerate(out):
            if np.hypot(x - gx / n * n, y - gy / n * n) < 1.2 * r_typ:
                hit = i
                break
        if hit < 0:
            out.append((float(x), float(y), 1))
        else:
            gx, gy, n = out[hit]
            out[hit] = ((gx * n + x) / (n + 1), (gy * n + y) / (n + 1), n + 1)
    return [(o[0], o[1]) for o in out]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--manifest", default="out/lab2/a0/manifest.json")
    ap.add_argument("--labels", default="data/real/lab_a.json")
    ap.add_argument("--cache", default="out/probe/bg2_a.npz")
    ap.add_argument("--thr", type=float, default=42.0)
    ap.add_argument("--min-area", type=int, default=110)
    ap.add_argument("--min-peak", type=float, default=0.55, help="峰值/图标半径 下限")
    ap.add_argument("--out", default="out/probe/evalbg_a")
    ap.add_argument("--dump", action="store_true", help="输出叠加图")
    ap.add_argument("--gate", default="hough", choices=("hough", "blob"))
    ap.add_argument("--k", type=float, default=0.065)
    args = ap.parse_args(argv)

    d = np.load(ROOT / args.cache)
    bg = d["bg"]
    org = tuple(int(v) for v in d["origin"])
    std = d["std"] if "std" in d else None
    det = BgDetector(bg, bg_origin=org, thr=args.thr, min_area=args.min_area,
                     bg_std=std)
    S = float(min(bg.shape[:2]))
    r_typ = det.r_typ * S

    labels = json.loads((ROOT / args.labels).read_text(encoding="utf-8"))
    man = json.loads((ROOT / args.manifest).read_text(encoding="utf-8"))
    by_frame = {fr["frame"]: fr for fr in man["frames"]}
    outd = ROOT / args.out
    if args.dump:
        outd.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(ROOT / args.source))
    TP = FP = FN = 0
    print(f"r_typ={r_typ:.1f}px  thr={args.thr}  min_area={args.min_area}")
    print(f"{'frame':>7s} {'GT':>3s} {'det':>3s} {'TP':>3s} {'FP':>3s} {'FN':>3s}"
          f"  P     R")
    for f in sorted(int(k) for k in labels if str(k).isdigit()):
        fr = by_frame.get(f)
        if fr is None:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        roi = ROI.from_dict(fr["roi"])
        crop = roi.crop(img)
        dx, dy = det.shift_for((roi.x, roi.y))
        blobs = det.detect(crop, shift=(dx, dy))

        if args.gate == "hough":
            ref = det.to_ref(crop, (dx, dy))
            mask = det.mask(crop, (dx, dy))
            dets = gated_hough(ref, mask, r_typ, k=args.k)
        else:
            dets = []
            for b in blobs:
                parts = b.parts or [(b.cx, b.cy, b.r)]
                for (px, py, pr) in parts:
                    if pr < args.min_peak * r_typ:
                        continue
                    dets.append((px, py, pr))

        heroes = labels[str(f)]
        gt_raw = [(c["x"] - dx, c["y"] - dy)
                  for c in fr["cands"] if c["i"] in heroes]
        gt = dedup_gt(gt_raw, r_typ)

        used = set()
        tp = 0
        for (gx, gy) in gt:
            best, bj = 1e9, -1
            for j, (px, py, _pr) in enumerate(dets):
                if j in used:
                    continue
                dd = float(np.hypot(gx - px, gy - py))
                if dd < best:
                    best, bj = dd, j
            if bj >= 0 and best <= 1.0 * r_typ:
                used.add(bj)
                tp += 1
        fp = len(dets) - len(used)
        fn = len(gt) - tp
        TP += tp
        FP += fp
        FN += fn
        pr_ = tp / max(1, tp + fp)
        rc_ = tp / max(1, tp + fn)
        print(f"{f:>7d} {len(gt):>3d} {len(dets):>3d} {tp:>3d} {fp:>3d} {fn:>3d}"
              f"  {pr_:.2f}  {rc_:.2f}")

        if args.dump:
            ref = det.to_ref(crop, (dx, dy))
            vis = ref.copy()
            for (px, py, pr) in dets:
                cv2.circle(vis, (int(px), int(py)), int(max(5, pr)), (0, 255, 0), 1)
            for (gx, gy) in gt:
                cv2.drawMarker(vis, (int(gx), int(gy)), (0, 0, 255),
                               cv2.MARKER_CROSS, 9, 1)
            z = 3
            cv2.imwrite(str(outd / f"ev_f{f:06d}.png"),
                        cv2.resize(np.hstack([ref, vis]), None, fx=z, fy=z,
                                   interpolation=cv2.INTER_NEAREST))

    P = TP / max(1, TP + FP)
    R = TP / max(1, TP + FN)
    F1 = 2 * P * R / max(1e-9, P + R)
    print(f"\n合计 TP={TP} FP={FP} FN={FN}  P={P:.3f} R={R:.3f} F1={F1:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
