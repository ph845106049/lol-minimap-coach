"""阶段五证据图：审计修正前后对比 + 双口径精确率 + 复现时长分布。

三块图合并成一张 PNG（OpenCV 手绘，项目零额外依赖；putText 不支持中文，
图上标签用 ASCII，正文解释放在报告里）。

数据来源：
  out/stage4/audit_v2/audit_summary.json   旧审计（键冲突版）
  out/stage5/audit/audit_summary.json      修正版（双口径）
  out/stage5/audit/*/audit.json            逐条判定（复现时长直方图）
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "stage5" / "audit" / "stage5_compare.png"

BG = (252, 252, 252)
FG = (40, 40, 40)
GRID = (228, 228, 228)
C_TP = (86, 150, 60)
C_EMPTY = (150, 90, 190)
C_SHORT = (200, 160, 60)
C_FLICK = (170, 120, 60)
C_OLD = (150, 150, 150)


def panel(w: int, h: int, title: str, sub: str = "") -> np.ndarray:
    img = np.full((h, w, 3), BG, np.uint8)
    cv2.putText(img, title, (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.58, FG, 1, cv2.LINE_AA)
    if sub:
        cv2.putText(img, sub, (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (110, 110, 110), 1, cv2.LINE_AA)
    return img


def bar(img, x, y, w, h, val, vmax, color, label="", pct="", show_val=True):
    bar_h = int(h * val / max(1e-9, vmax))
    cv2.rectangle(img, (x, y + h - bar_h), (x + w, y + h), color, -1)
    if label:
        cv2.putText(img, label, (x - 4, y + h + 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (90, 90, 90), 1, cv2.LINE_AA)
    if pct:
        ty = y + h - bar_h - 6
        cv2.putText(img, pct, (x - 6, max(14, ty)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (60, 60, 60), 1, cv2.LINE_AA)
    if show_val:
        cv2.putText(img, str(val), (x + w // 2 - 8, y + h - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)


def main() -> int:
    old = json.loads((ROOT / "out/stage4/audit_v2/audit_summary.json")
                     .read_text(encoding="utf-8"))["total"]
    new_s = json.loads((ROOT / "out/stage5/audit/audit_summary.json")
                       .read_text(encoding="utf-8"))
    new, shown = new_s["total"]["raw"], new_s["total"]["shown"]

    W, H = 1180, 760
    img = np.full((H, W, 3), 255, np.uint8)
    cv2.putText(img, "Stage 5 - vanish audit after fixing the sampling-key collision",
                (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, FG, 1, cv2.LINE_AA)

    # ---- A：旧审计 vs 修正版 判定构成
    a = panel(560, 330, "A. Verdict mix: old (buggy) vs fixed",
              f"old n={sum(old[k] for k in ('tp','fp_short','fp_flicker','fp_empty'))}"
              f"  precision {old['tp']/550:.1%}   |   "
              f"fixed n={new['n']}  precision {new['precision']:.1%}")
    img[54:54 + 330, 10:10 + 560] = a
    cats = [("empty", C_EMPTY, "fp_empty"), ("short", C_SHORT, "fp_short"),
            ("flick", C_FLICK, "fp_flicker"), ("tp", C_TP, "tp")]
    base_y, plot_h, bw = 200, 120, 44
    for gi, (label, data) in enumerate((("OLD", old), ("FIXED", new))):
        x0 = 70 + gi * 270
        cv2.putText(img, label, (x0 + 30, 122), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (70, 70, 70), 1, cv2.LINE_AA)
        vmax = max(old["fp_empty"], new["fp_empty"]) * 1.15
        for i, (short, col, key) in enumerate(cats):
            val = data[key]
            x = x0 + i * (bw + 14)
            bar(img, x, base_y, bw, plot_h, val, vmax, col,
                short, f"{val / max(1, sum(data[k] for _, _, k in cats)):.0%}")
        cv2.line(img, (x0 - 12, base_y + plot_h), (x0 + 4 * (bw + 14), base_y + plot_h),
                 GRID, 1)
    cv2.putText(img, "counts on bars, share above", (70, 370),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1, cv2.LINE_AA)

    # ---- B：原始事件 vs 展示提示（含 95% CI）
    b = panel(560, 330, "B. Precision: raw events vs displayed hints",
              "sustained-absence criterion (>=2s absent = TP)")
    img[54:54 + 330, 610:610 + 560] = b
    bx, by, bh = 700, 210, 110
    for i, (name, data, col) in enumerate((("raw", new, (120, 130, 150)),
                                           ("shown", shown, (150, 110, 60)))):
        x = bx + i * 190
        bar(img, x, by, 110, bh, round(data["precision"] * 100), 20, col,
            f"{name} (n={data['n']})", f"{data['precision']:.1%}", show_val=False)
        lo, hi = data["ci95"]
        xm = x + 55
        y1 = by + bh - int(bh * min(1.0, lo / 0.20))
        y2 = by + bh - int(bh * min(1.0, hi / 0.20))
        cv2.line(img, (xm, y1), (xm, y2), (70, 70, 70), 2)
        cv2.line(img, (xm - 6, y1), (xm + 6, y1), (70, 70, 70), 1)
        cv2.line(img, (xm - 6, y2), (xm + 6, y2), (70, 70, 70), 1)
    cv2.line(img, (bx - 20, by + bh), (bx + 320, by + bh), GRID, 1)
    for frac in (0, 5, 10, 15, 20):
        yy = by + bh - int(bh * frac / 20)
        cv2.line(img, (bx - 40, yy), (bx + 330, yy), (238, 238, 238), 1)
        cv2.putText(img, f"{frac}%", (bx - 72, yy + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (140, 140, 140), 1, cv2.LINE_AA)
    cv2.putText(img, "whiskers = Wilson 95% CI (axis 0-20%)", (bx - 60, 372),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 120, 120), 1, cv2.LINE_AA)

    # ---- C：复现时长直方图
    c = panel(1160, 340, "C. Time until the icon reappears at the same spot",
              "spike at 100ms = detector dropout, not the champion leaving")
    img[398:398 + 340, 10:10 + 1160] = c
    hist = {}
    for name in ("clip_a", "clip_b", "raw_b", "raw_seg"):
        d = json.loads((ROOT / "out/stage5/audit" / name / "audit.json")
                       .read_text(encoding="utf-8"))
        for r in d["rows"]:
            if r["reappear_ms"] is not None:
                k = int(r["reappear_ms"]) // 100 * 100
                hist[k] = hist.get(k, 0) + 1
    xs = sorted(hist)
    vmax = max(hist.values()) if hist else 1
    base, hgt = 690, 170
    step = (1100 - 40) / max(1, len(xs))
    for i, k in enumerate(xs):
        x = 50 + int(i * step)
        bh_ = int(hgt * hist[k] / vmax)
        col = (150, 110, 60) if k <= 700 else (60, 150, 90)
        cv2.rectangle(img, (x, base - bh_), (x + int(step * 0.72), base), col, -1)
        cv2.putText(img, str(hist[k]), (x, base - bh_ - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (70, 70, 70), 1, cv2.LINE_AA)
        if k % 500 == 0 or i == 0:
            cv2.putText(img, f"{k/1000:.1f}s", (x - 6, base + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (110, 110, 110), 1, cv2.LINE_AA)
    cv2.line(img, (40, base), (1140, base), GRID, 1)
    cv2.putText(img, "orange = reappeared within 700ms (pure dropout)   "
                     "green = 700ms-3s", (50, base + 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (110, 110, 110), 1, cv2.LINE_AA)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(OUT), img)
    print(("saved " if ok else "failed ") + str(OUT))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
