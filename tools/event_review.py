"""把事件帧拼成复核联系表，供人工判定「这个事件是不是真的」。

用法:
  python tools/event_review.py out/events/clip_b_events.csv --source data/real/clip_b.mp4 \
         --type appear --n 24 --out out/events/review_appear.png

判定口径与验收报告一致：
  绿圈中心落在**真实英雄头像图标**上（圆形头像 + 彩色描边）→ 真
  落在空地/地形装饰/塔徽章/野怪/文字上 → 误报
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.capture import ROILocator, resolve_roi  # noqa: E402
from lolcoach.config import load_config  # noqa: E402

CELL = 300          # 每格输出边长
COLS = 4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--source", required=True)
    ap.add_argument("--type", default="appear", help="appear|move|vanish|all")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="out/events/review.png")
    ap.add_argument("--per-slot", type=int, default=1, help="每个 slot 最多取几个事件")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    if args.type != "all":
        rows = [r for r in rows if r["type"] == args.type]
    # 每个 slot 限量，避免同一目标占满整张表
    per: dict = {}
    picked = []
    for r in rows:
        k = r["slot_id"]
        if per.get(k, 0) >= args.per_slot:
            continue
        per[k] = per.get(k, 0) + 1
        picked.append(r)
    picked = picked[:args.n]
    if not picked:
        print("没有匹配的事件")
        return 1

    cfg = load_config(args.config)
    cfg["detector"]["backend"] = "ring"
    cap = cv2.VideoCapture(args.source)
    tiles = []
    for r in picked:
        frame_no = int(r["frame"])
        # 关键：必须用和 runner 一样的「连续定位」取帧，不能逐帧独立 resolve_roi。
        # 独立定位没有 IoU 平滑保护，画面一变就会把聊天框/计分板当成小地图
        # （实测 f2331 就把左下角的聊天记录框认成了 363px 的小地图，score 还是 1.00）。
        warm = 30
        start = max(0, frame_no - warm)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        loc = ROILocator(cfg, every=5, min_iou=0.50)
        crop, roi = None, None
        cur = start - 1
        while cur < frame_no:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            cur += 1
            roi = loc.update(fr, cur)
            if cur == frame_no:
                crop = roi.crop(fr).copy()
        if crop is None:
            continue
        x, y = float(r["x"]), float(r["y"])
        # 标记必须够醒目：小地图底色很杂，细绿圈会被英雄图标本身淹没
        if args.debug:
            print(f"  #{r['event_id']} S{r['slot_id']} csv=({r['x']},{r['y']}) "
                  f"draw=({int(x)},{int(y)}) crop={crop.shape} roi=({roi.x},{roi.y},{roi.w})")
        ix, iy = int(round(x)), int(round(y))
        cv2.circle(crop, (ix, iy), 17, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(crop, (ix, iy), 17, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(crop, (ix, iy), (0, 255, 255), cv2.MARKER_CROSS, 9, 1)
        cv2.putText(crop, f"#{r['event_id']}", (ix + 20, iy - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(crop, f"#{r['event_id']}", (ix + 20, iy - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        bar_h = 28
        cw, ch = CELL - 8, CELL - bar_h - 8
        crop = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_NEAREST)
        bar = np.full((bar_h, cw, 3), 32, np.uint8)
        tag = f"#{r['event_id']} S{r['slot_id']}{r['team'][:1].upper()} f{frame_no}"
        cv2.putText(bar, tag, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, crop]))
    cap.release()

    if not tiles:
        print("解码失败，没有可用帧")
        return 1
    rows_n = (len(tiles) + COLS - 1) // COLS
    sheet = np.full((rows_n * CELL, COLS * CELL, 3), 245, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, COLS)
        sheet[r * CELL:r * CELL + t.shape[0], c * CELL:c * CELL + t.shape[1]] = t
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, sheet)
    print(f"{len(tiles)} 格 -> {args.out}")
    print("编号：" + " ".join(r["event_id"] for r in picked[:len(tiles)]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
