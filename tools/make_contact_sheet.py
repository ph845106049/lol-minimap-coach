"""把逐条复核图拼成联系表，便于一次核对多条消失事件。

用法::

    python tools/make_contact_sheet.py <review_dir> --cols 4 --rows 4 --out sheet.png
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("review_dir")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--cell", type=int, default=360)
    ap.add_argument("--start", type=int, default=0, help="从第几条开始")
    ap.add_argument("--stride", type=int, default=1,
                    help="抽样步长（>1 时均匀抽稀，长录像人工核对用）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = sorted(Path(args.review_dir).glob("v*.png"),
                   key=lambda p: int(re.search(r"v(\d+)_", p.name).group(1)))
    files = files[args.start::max(1, args.stride)]
    files = files[:args.cols * args.rows]
    if not files:
        print("没有可用的复核图")
        return 1
    cell = args.cell
    sheet = np.full((cell * args.rows, cell * args.cols, 3), 24, np.uint8)
    for i, p in enumerate(files):
        img = cv2.imread(str(p))
        if img is None:
            continue
        img = cv2.resize(img, (cell, cell), interpolation=cv2.INTER_AREA)
        r, c = divmod(i, args.cols)
        sheet[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = img
        cv2.rectangle(sheet, (c * cell, r * cell),
                      (c * cell + cell - 1, r * cell + cell - 1), (70, 70, 70), 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, sheet, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(f"{args.out}  ({len(files)} 张, 起点 {args.start})")
    for i, p in enumerate(files):
        print(f"  [{i}] {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
