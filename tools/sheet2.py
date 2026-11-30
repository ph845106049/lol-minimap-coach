"""生成「穷尽式人工标注」用的核对图：整张小地图放大 + 候选编号。

与 tools/label_sheet.py 的区别：
  - 不在候选处画大圆（4x 时半径 40px 会把头像整个盖住，判不清），
    改成中心 3px 绿点 + 编号，头像本体完整可见；
  - ROI 与流水线完全一致（从 start 起连续推进 ROILocator），
    保证标注用的候选编号 = 评估时的候选编号；
  - 输出 manifest.json 记录每个候选的精修中心，供后续做 GT 匹配。

用法：
    python tools/sheet2.py --source data/real/clip_a.mp4 --start 13 \
        --frame-list 200,260,320 --zoom 5 --out out/lab2/a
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
sys.path.insert(0, str(ROOT / "tools"))

from lolcoach.capture import ROILocator          # noqa: E402
from lolcoach.config import load_config          # noqa: E402
from lolcoach.ringfeat import refine             # noqa: E402
from label_sheet import hough                     # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=13.0)
    ap.add_argument("--frame-list", default="", help="逗号分隔的绝对帧号")
    ap.add_argument("--zoom", type=float, default=5.0)
    ap.add_argument("--k", type=float, default=0.065)
    ap.add_argument("--out", default="out/lab2/a")
    args = ap.parse_args(argv)

    want = [int(v) for v in args.frame_list.split(",") if v.strip()]
    if not want:
        raise SystemExit("需要 --frame-list")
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

    man = {"source": args.source, "frames": []}
    idx = i0 - 1
    last = max(want)
    z = float(args.zoom)
    while idx < last:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx not in want:
            continue
        roi = loc.update(frame, idx)
        crop = roi.crop(frame)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        rows = sorted([(int(x), int(y), int(r)) for x, y, r in hough(crop, args.k)],
                      key=lambda c: (round(c[1] / 12), c[0]))
        vis = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        cands = []
        for i, (x, y, r) in enumerate(rows, 1):
            nx, ny, nr, _ = refine(gray, float(x), float(y), float(r), n_pos=3, n_rad=2)
            cx, cy = int(nx * z), int(ny * z)
            # 中心绿点（不遮挡头像）+ 编号
            cv2.rectangle(vis, (cx - 2, cy - 2), (cx + 2, cy + 2), (0, 255, 0), -1)
            txt = str(i)
            tx, ty = cx + 5, cy - 6
            cv2.putText(vis, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 0), 1, cv2.LINE_AA)
            cands.append({"i": i, "x": round(nx, 1), "y": round(ny, 1),
                          "r": round(nr, 1)})
        p = outd / f"sheet_f{idx:06d}.png"
        cv2.imwrite(str(p), vis)
        man["frames"].append({"frame": idx, "roi": roi.to_dict(),
                              "S": int(min(crop.shape[:2])), "cands": cands,
                              "file": str(p.relative_to(ROOT))})
        print(f"f{idx} cands={len(cands)} -> {p.name}")
    cap.release()
    (outd / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print("manifest ->", outd / "manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
