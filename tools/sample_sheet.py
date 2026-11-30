"""按事件 ID 列表抽样拼联系表（只核对真正被展示的提示）。

用法::

    python tools/sample_sheet.py <review_dir> --ids 15,16,45 --out sheet.png
    python tools/sample_sheet.py <review_dir> --shown-from events.json --every 3 --out s.png
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.hints import HintPolicy          # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("review_dir")
    ap.add_argument("--ids", default="")
    ap.add_argument("--shown-from", default="", help="事件 JSON：取其中被展示的提示")
    ap.add_argument("--every", type=int, default=1, help="在候选里每 N 条取 1 条")
    ap.add_argument("--start", type=int, default=0, help="从第几条开始")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--cell", type=int, default=560)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    want = None
    if args.ids:
        want = {int(v) for v in args.ids.split(",") if v.strip()}
    elif args.shown_from:
        rep = json.loads(Path(args.shown_from).read_text(encoding="utf-8"))
        p = HintPolicy()
        hs = p.update(rep["events"])
        want = {h["event_id"] for h in hs}

    files = sorted(Path(args.review_dir).glob("v*.png"),
                   key=lambda p: int(re.search(r"v(\d+)_", p.name).group(1)))
    if want is not None:
        files = [p for p in files
                 if int(re.search(r"v(\d+)_", p.name).group(1)) in want]
    files = files[::max(1, args.every)][args.start:args.start + args.cols * args.rows]
    if not files:
        print("没有匹配的复核图")
        return 1
    cell = args.cell
    sheet = np.full((cell * args.rows, cell * args.cols, 3), 24, np.uint8)
    for i, p in enumerate(files):
        img = cv2.imread(str(p))
        img = cv2.resize(img, (cell, cell), interpolation=cv2.INTER_AREA)
        r, c = divmod(i, args.cols)
        sheet[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = img
        cv2.rectangle(sheet, (c * cell, r * cell),
                      (c * cell + cell - 1, r * cell + cell - 1), (70, 70, 70), 1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, sheet, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print(f"{args.out} ({len(files)} 张)")
    for i, p in enumerate(files):
        print(f"  [{i}] {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
