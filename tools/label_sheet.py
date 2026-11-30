"""标注图导出：4x 放大小地图 + 大号编号圈，供人工在**有上下文**的条件下判类。

比 3x 小裁剪可靠得多——在整图上能一眼看出“这一团是英雄集群”还是
“孤零零一个盾形塔徽章”，在单格裁剪上很容易把「橙爪印 + 队色环」认成头像。

用法：
    python tools/label_sheet.py --source data/real/clip_a.mp4 --frames 390,450,510 \
        --k 0.065 --out out/lab/a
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

# 复用精修，画圈时用精修后的中心与半径（和后续算法一致）
from lolcoach.ringfeat import refine                     # noqa: E402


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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=13.0)
    ap.add_argument("--frames", required=True, help="逗号分隔的帧号")
    ap.add_argument("--k", type=float, default=0.065)
    ap.add_argument("--zoom", type=float, default=4.0)
    ap.add_argument("--out", default="out/lab")
    ap.add_argument("--no-refine", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(None)
    src = VideoSource(args.source)
    if args.start > 0:
        src.cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    want = [int(v) for v in args.frames.split(",") if v.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    i0 = int(args.start * src.fps)
    idx = i0 - 1
    meta = []
    keep = set(want)
    while keep:
        frame, _ = src.read()
        if frame is None:
            break
        idx += 1
        if idx not in keep:
            continue
        keep.discard(idx)
        roi = loc.update(frame, idx)
        crop = roi.crop(frame)
        S = min(crop.shape[:2])
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        cs = hough(crop, args.k)
        cands = []
        for x, y, r in cs:
            if args.no_refine:
                cands.append((float(x), float(y), float(r)))
            else:
                nx, ny, nr, _ = refine(gray, float(x), float(y), float(r))
                cands.append((nx, ny, nr))
        cands.sort(key=lambda c: (round(c[1] / 12), c[0]))

        z = args.zoom
        vis = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        for i, (x, y, r) in enumerate(cands, 1):
            cc = (int(x * z), int(y * z))
            cv2.circle(vis, cc, int(r * z), (0, 255, 255), 2, cv2.LINE_AA)
            # 编号放在圈左上外侧，描黑边保证在亮/暗背景上都读得出
            lx, ly = cc[0] - int(r * z) - 4, cc[1] - int(r * z) + 2
            txt = str(i)
            cv2.putText(vis, txt, (lx - 1, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                        (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(vis, txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                        (0, 255, 255), 2, cv2.LINE_AA)
        p = out / f"lab_f{idx:06d}.png"
        cv2.imwrite(str(p), vis)
        meta.append({"frame": idx, "file": str(p), "roi": roi.to_dict(), "S": S,
                     "cands": [{"i": i, "x": round(x, 1), "y": round(y, 1),
                                "r": round(r, 1),
                                "nx": round(x / S, 4), "ny": round(y / S, 4)}
                               for i, (x, y, r) in enumerate(cands, 1)]})
        print(f"f{idx}: {len(cands)} candidates -> {p.name}")
    src.release()
    (out / "cands.json").write_text(json.dumps({"source": args.source, "frames": meta},
                                               ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
