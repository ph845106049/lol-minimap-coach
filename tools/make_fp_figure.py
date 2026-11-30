"""生成误报/漏报类型图（每种类型一个放大样例，编号对应 docs 里的表）。

用法: python tools/make_fp_figure.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.capture import resolve_roi
from lolcoach.config import load_config

# (clip, frame, x, y, r, 类型)
CASES = [
    ("clip_a", 450, 203, 189, 18, "TP enemy ring"),
    ("clip_a", 450, 278, 351, 15, "TP ally ring"),
    ("clip_a", 450, 46, 67, 14, "TP white ring"),
    ("clip_a", 450, 167, 338, 20, "FP tower badge"),
    ("clip_a", 450, 195, 141, 12, "FP monster camp"),
    ("clip_a", 450, 23, 298, 10, "FP ward rings"),
    ("clip_a", 450, 37, 346, 10, "FP base decor"),
    ("clip_a", 450, 211, 221, 16, "FP water/river"),
    ("clip_b", 300, 153, 161, 11, "TP small icon"),
    ("clip_b", 300, 265, 40, 8, "FP decor cluster"),
    ("clip_b", 300, 227, 130, 13, "FN white ring"),
    ("clip_b", 300, 243, 260, 13, "TP overlap A"),
]
TILE = 150
COLS = 4


def main():
    cfg = load_config()
    out_dir = Path("docs")
    out_dir.mkdir(exist_ok=True)
    cache = {}
    tiles = []
    for i, (clip, frame, x, y, r, label) in enumerate(CASES, 1):
        if clip not in cache:
            cap = cv2.VideoCapture(f"data/real/{clip}.mp4")
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, fr = cap.read()
            cap.release()
            if not ok:
                continue
            cache[clip] = resolve_roi(fr, cfg).crop(fr)
        crop = cache[clip]
        h, w = crop.shape[:2]
        pad = max(26, r + 14)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + pad), min(h, y + pad)
        sub = crop[y0:y1, x0:x1]
        sub = cv2.resize(sub, (TILE, TILE), interpolation=cv2.INTER_NEAREST)
        sc = TILE / float(max(x1 - x0, 1))
        col = (80, 220, 80) if label.startswith("TP") else (60, 170, 255)
        cv2.circle(sub, (int((x - x0) * sc), int((y - y0) * sc)), max(3, int(r * sc)), col, 2)
        bar = np.zeros((34, TILE, 3), np.uint8)
        cv2.putText(bar, f"#{i}  {label}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, f"{clip[-1].upper()} f{frame} r{r}", (3, 29),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (170, 170, 170), 1, cv2.LINE_AA)
        tiles.append(np.vstack([sub, bar]))
    rows = []
    for i in range(0, len(tiles), COLS):
        row = tiles[i:i + COLS]
        while len(row) < COLS:
            row.append(np.zeros_like(tiles[0]))
        rows.append(np.hstack(row))
    sheet = np.vstack(rows)
    p = out_dir / "fp_taxonomy.png"
    cv2.imwrite(str(p), sheet)
    print("->", p, sheet.shape)


if __name__ == "__main__":
    main()
