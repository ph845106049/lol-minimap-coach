"""高倍局部放大探针：把指定帧的若干局部区域放大成一张核对图。

用途：端到端核对时，整图叠加图看不清“几个候选挤在一起到底是同一个英雄
被重复圈了，还是团战里真的站着好几个英雄”。这里对每个待查点裁一块
2.4*r_typ 见方的窗口、放大到 160px，横向拼成一张图，一格一个候选。

用法：
    python tools/zoom_probe.py --source data/real/clip_a.mp4 --start 17 \
        --frame 660 --points "189,199;173,205;188,217" --out out/probe_f660.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lolcoach.capture import ROILocator                  # noqa: E402
from lolcoach.config import load_config                   # noqa: E402
from lolcoach.detector import build_detector              # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=17.0)
    ap.add_argument("--frame", type=int, required=True)
    ap.add_argument("--points", default="")
    ap.add_argument("--out", default="out/probe.png")
    ap.add_argument("--cell", type=int, default=200)
    ap.add_argument("--half", type=int, default=0)   # 0=自动取 1.6*r_typ
    args = ap.parse_args(argv)

    cfg = load_config(None)
    cfg["detector"]["backend"] = "bg"
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    det = build_detector(cfg)
    cap = cv2.VideoCapture(str(ROOT / args.source))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    i0 = int(args.start * fps)
    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)
    idx = i0 - 1
    crop = None
    while idx < args.frame:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("读不到目标帧")
        idx += 1
        roi = loc.update(frame, idx)
        crop = roi.crop(frame)
        if det.bg is None:
            det.feed(crop)
    cap.release()

    r_typ = float(det.r_typ)   # 已是绝对半径（r_typ_rel * S）
    half = args.half or int(round(1.6 * r_typ))
    pts = []
    for tok in args.points.split(";"):
        tok = tok.strip()
        if not tok:
            continue
        x, y = tok.split(",")
        pts.append((float(x), float(y)))
    if not pts:
        raise SystemExit("需要 --points")

    cells = []
    for (x, y) in pts:
        xi, yi = int(round(x)), int(round(y))
        x0, y0 = xi - half, yi - half
        pad = np.zeros((2 * half, 2 * half, 3), np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(crop.shape[1], x0 + 2 * half), min(crop.shape[0], y0 + 2 * half)
        pad[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = crop[sy0:sy1, sx0:sx1]
        cell = cv2.resize(pad, (args.cell, args.cell), interpolation=cv2.INTER_NEAREST)
        cv2.line(cell, (args.cell // 2 - 12, args.cell // 2),
                 (args.cell // 2 + 12, args.cell // 2), (0, 255, 0), 1)
        cv2.line(cell, (args.cell // 2, args.cell // 2 - 12),
                 (args.cell // 2, args.cell // 2 + 12), (0, 255, 0), 1)
        cells.append(cell)
    strip = np.hstack([np.hstack([c, np.full((args.cell, 6, 3), 255, np.uint8)])
                       for c in cells])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(ROOT / args.out), strip)
    print(f"写入 {args.out}  r_typ={r_typ:.1f}  格数={len(cells)}  顺序={pts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
