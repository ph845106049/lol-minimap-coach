"""把 ``audit_summary.json`` 画成误报构成柱状图（OpenCV，零额外依赖）。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

W, H = 1120, 460
PAD_L, PAD_B, PAD_T = 90, 110, 56
# OpenCV 内置字体不支持中文，图上标签统一用 ASCII，正文说明见报告
CATS = [("tp", "TP (absent>=2s)", (60, 150, 60)),
        ("fp_flicker", "FP: back in 0.7-2s", (60, 170, 220)),
        ("fp_short", "FP: back <=0.7s", (200, 170, 60)),
        ("fp_empty", "FP: empty", (70, 70, 190))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="out/stage4/audit_v2/audit_summary.json")
    ap.add_argument("--out", default="out/stage4/audit_v2/verdict_bars.png")
    args = ap.parse_args()
    d = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    per = d["per_video"]
    names = list(per)
    img = np.full((H, W, 3), 255, np.uint8)
    plot_w, plot_h = W - PAD_L - 40, H - PAD_B - PAD_T
    bw = plot_w // len(names) - 40
    for i, n in enumerate(names):
        tot = per[n]["n"]
        x0 = PAD_L + i * (bw + 40) + 20
        y = PAD_T + plot_h
        for key, _label, color in CATS:
            val = per[n][key]
            h = int(val / tot * plot_h)
            y -= h
            cv2.rectangle(img, (x0, y), (x0 + bw, y + h), color, -1)
            if h > 16:
                cv2.putText(img, str(val), (x0 + bw // 2 - 8, y + h // 2 + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(img, f"{n}  n={tot}", (x0, PAD_T + plot_h + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1)
        cv2.putText(img, f"TP {per[n]['tp'] / tot:.1%}",
                    (x0, PAD_T + plot_h + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 200), 1)
    cv2.line(img, (PAD_L - 10, PAD_T + plot_h), (W - 40, PAD_T + plot_h),
             (60, 60, 60), 1)
    cv2.putText(img, "Enemy vanish verdict mix (sustained-absence)",
                (PAD_L, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    lx = PAD_L
    for _k, label, color in CATS:
        cv2.rectangle(img, (lx, H - 32), (lx + 18, H - 14), color, -1)
        cv2.putText(img, label, (lx + 24, H - 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (40, 40, 40), 1)
        lx += 24 + 9 * len(label) + 26
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, img)
    print("->", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
