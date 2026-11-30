"""把检测器的候选裁成放大联系表，人工判定真假并记录位置真值。

用法: python tools/label_helper.py <clip> <frame> [out.png]
输出 contact sheet 的同时打印候选表（含 sectors/cov/radial/accept）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.capture import resolve_roi
from lolcoach.config import load_config
from lolcoach.detector import build_detector

TILE = 116
COLS = 8


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "data/real/clip_b.mp4"
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    out = sys.argv[3] if len(sys.argv) > 3 else "out/cand_sheet.png"
    cfg = load_config()
    cfg["detector"]["backend"] = "ring"
    cap = cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("读帧失败")
    roi = resolve_roi(fr, cfg)
    crop = roi.crop(fr)
    h, w = crop.shape[:2]
    det = build_detector(cfg)
    dets = det.detect(crop)
    stats = det.last_stats
    print(f"roi={roi.w}x{roi.h} @({roi.x},{roi.y}) {src}:{idx} "
          f"cands={len(stats)} accepted={len(dets)}")
    for i, s in enumerate(stats):
        print(f"  #{i:2d} ({s['x']:3d},{s['y']:3d}) r={s['r']:2d} {s['team']:5s} "
              f"sec={s['sectors']} cov={s['cov']:.2f} rad={s['radial']:.2f} "
              f"{'ACCEPT' if s['accept'] else ''}")
    tiles = []
    for i, s in enumerate(stats):
        x, y, r = s["x"], s["y"], s["r"]
        pad = max(20, r + 8)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w, x + pad), min(h, y + pad)
        sub = crop[y0:y1, x0:x1]
        sub = cv2.resize(sub, (TILE, TILE), interpolation=cv2.INTER_NEAREST)
        sc = TILE / float(max(x1 - x0, 1))
        col = (0, 220, 0) if s["accept"] else (0, 140, 255)
        cv2.circle(sub, (int((x - x0) * sc), int((y - y0) * sc)), int(r * sc), col, 1)
        bar = np.zeros((16, TILE, 3), np.uint8)
        cv2.putText(bar, f"#{i} {x},{y} r{r}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                    (0, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([sub, bar]))
    rows = []
    for i in range(0, len(tiles), COLS):
        row = tiles[i:i + COLS]
        while len(row) < COLS:
            row.append(np.zeros_like(tiles[0]))
        rows.append(np.hstack(row))
    if not rows:
        print("no candidates")
        return
    sheet = np.vstack(rows)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out, sheet)
    cv2.imwrite(f"out/src_{Path(src).stem}_{idx}.png", crop)
    Path(out).with_suffix(".json").write_text(
        json.dumps({"src": src, "frame": idx, "roi": roi.to_dict(), "cands": stats},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print("sheet ->", out, sheet.shape)


if __name__ == "__main__":
    main()
