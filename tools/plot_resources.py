"""把 ``resources.jsonl`` 画成资源曲线图（OpenCV 绘制，零额外依赖）。

输出三行时序曲线：CPU% / RSS(MB) / GPU%，横轴为运行秒数，附均值与峰值标注。
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import cv2
import numpy as np

W, H = 1000, 260
PAD_L, PAD_R, PAD_T, PAD_B = 70, 150, 30, 34


def _panel(rows, key, title, unit, color):
    img = np.full((H, W, 3), 255, np.uint8)
    xs = [r["t"] for r in rows]
    ys = [r[key] for r in rows if r.get(key) is not None]
    if not ys:
        return img
    x0, x1 = min(xs), max(xs)
    y0, y1 = 0.0, max(ys) * 1.15 + 1e-6
    pw, ph = W - PAD_L - PAD_R, H - PAD_T - PAD_B

    def px(t):
        return int(PAD_L + (t - x0) / max(1e-6, x1 - x0) * pw)

    def py(v):
        return int(PAD_T + ph - (v - y0) / max(1e-6, y1 - y0) * ph)

    # 网格 + 纵轴刻度
    for i in range(5):
        v = y0 + (y1 - y0) * i / 4
        y = py(v)
        cv2.line(img, (PAD_L, y), (W - PAD_R, y), (232, 232, 232), 1)
        cv2.putText(img, f"{v:.0f}", (8, y + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (90, 90, 90), 1)
    # 横轴刻度（每 5 分钟）
    for m in range(0, int(x1 // 300) + 2):
        t = m * 300
        if t > x1:
            break
        x = px(t)
        cv2.line(img, (x, PAD_T), (x, PAD_T + ph), (245, 245, 245), 1)
        cv2.putText(img, f"{t / 60:.0f}m", (x - 8, H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 90, 90), 1)

    pts = np.array([[px(r["t"]), py(r[key])] for r in rows
                    if r.get(key) is not None], np.int32)
    cv2.polylines(img, [pts], False, color, 2)
    mean = statistics.mean(ys)
    cv2.line(img, (PAD_L, py(mean)), (W - PAD_R, py(mean)), (0, 0, 255), 1)
    cv2.putText(img, title, (PAD_L + 8, PAD_T - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, (30, 30, 30), 2)
    cv2.putText(img, f"mean {mean:.1f}{unit}", (W - PAD_R + 8, PAD_T + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
    cv2.putText(img, f"peak {max(ys):.1f}{unit}", (W - PAD_R + 8, PAD_T + 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
    cv2.putText(img, f"min  {min(ys):.1f}{unit}", (W - PAD_R + 8, PAD_T + 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
    return img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", default="out/stage4/stability/resources.jsonl")
    ap.add_argument("--out", default="out/stage4/stability/resource_curves.png")
    args = ap.parse_args()
    rows = [json.loads(l) for l in Path(args.jsonl).open(encoding="utf-8")
            if l.strip()]
    rows = [r for r in rows if r["t"] > 60]          # 去掉启动阶段
    panels = [
        _panel(rows, "cpu_pct", "CPU (%)", "%", (200, 120, 0)),
        _panel(rows, "rss_mb", "Process RSS (MB)", "MB", (0, 140, 0)),
        _panel(rows, "gpu_util_pct", "GPU util (%)", "%", (0, 80, 200)),
    ]
    out = np.vstack([np.vstack([p, np.full((6, W, 3), 210, np.uint8)])
                     for p in panels])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, out)
    print(f"{len(rows)} 采样 -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
