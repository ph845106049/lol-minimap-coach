"""第四阶段：消失事件抽样判读表（高倍放大双面板）。

自动审计依赖 ring 后端，ARAM 抱团时会歧义；人工判读仍是最终依据，但必须
解决「图太小看不清」的问题。这里对每条事件只裁发布位置周围 ±50px、放大 3 倍，
并排两帧：

- 左：``last_seen`` 时刻（英雄应在此）
- 右：``last_seen + gap + 150ms``（英雄应已不在）

黄十字 = 系统报告的位置；面板左上角印「录像#事件编号 + 时相」。
每 4 条拼一页（2 行 × 2 列），并导出 ``labels.json`` 模板供逐条填写
``verdict``: ``tp`` / ``fp_empty``（空地上报） / ``fp_flicker``（图标仍在） /
``noisy``（糊成一团无法判断）。

用法::

    python tools/verdict_sheet.py --runs "clip_a=<events.json>=data/real/clip_a.mp4" \
        --per-video 12 --out out/stage4/labels
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.capture import resolve_roi            # noqa: E402
from lolcoach.config import load_config             # noqa: E402

PANEL = 300
CROP = 50                      # 半边长（ROI 像素）


def _panel(frame, roi, cx: int, cy: int, text: str):
    x0 = max(0, min(roi.w - CROP * 2, cx - CROP))
    y0 = max(0, min(roi.h - CROP * 2, cy - CROP))
    patch = roi.crop(frame)[y0:y0 + CROP * 2, x0:x0 + CROP * 2]
    patch = cv2.resize(patch, (PANEL, PANEL), interpolation=cv2.INTER_NEAREST)
    k = PANEL / (CROP * 2)
    cv2.drawMarker(patch, (int((cx - x0) * k), int((cy - y0) * k)),
                   (0, 255, 255), cv2.MARKER_CROSS, 32, 2)
    cv2.putText(patch, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 0), 3)
    cv2.putText(patch, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1)
    return patch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="每段: 名称=事件JSON=源视频")
    ap.add_argument("--per-video", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--out", default="out/stage4/labels")
    ap.add_argument("--per-sheet", type=int, default=4)
    args = ap.parse_args()

    cfg = load_config(None)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    items = []
    for spec in args.runs:
        name, ej, src = spec.split("=")
        rep = json.loads(Path(ej).read_text(encoding="utf-8"))
        evs = [e for e in rep["events"]
               if e["type"] == "vanish" and e["team"] == "enemy"]
        pick = evs if len(evs) <= args.per_video else rng.sample(evs, args.per_video)
        pick.sort(key=lambda e: e["t_ms"])
        for e in pick:
            items.append({"video": name, "src": src, "e": e})

    labels = []
    page, page_no = [], 1
    sheets = []
    caps: dict = {}
    for it in items:
        src = it["src"]
        cap = caps.get(src)
        if cap is None:
            cap = caps[src] = cv2.VideoCapture(src)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        e = it["e"]
        last_ms = float(e.get("last_seen_t_ms") or e["t_ms"])
        gap = float(e.get("age_since_last_seen_ms") or 700.0)
        cx, cy = int(round(e["x"])), int(round(e["y"]))
        panels = []
        for off, tag in ((0.0, "last"), (gap + 150.0, "after")):
            cap.set(cv2.CAP_PROP_POS_FRAMES,
                    max(0, int(round((last_ms + off) / 1000.0 * fps))))
            ok, fr = cap.read()
            if not ok:
                panels.append(np.zeros((PANEL, PANEL, 3), np.uint8))
                continue
            roi = resolve_roi(fr, cfg, None, None)
            panels.append(_panel(fr, roi, cx, cy,
                                 f"{it['video']}#{e['event_id']} {tag}"))
        row = np.hstack([panels[0], np.full((PANEL, 6, 3), 40, np.uint8),
                         panels[1]])
        page.append(row)
        labels.append({"video": it["video"], "event_id": e["event_id"],
                       "slot_id": e["slot_id"], "t_ms": e["t_ms"],
                       "last_seen_t_ms": last_ms, "x": cx, "y": cy,
                       "confidence": round(float(e["confidence"]), 3),
                       "visible_frames": e["visible_frames"],
                       "verdict": "", "note": ""})
        if len(page) == args.per_sheet:
            sheets.append((page_no, page))
            page, page_no = [], page_no + 1
    if page:
        sheets.append((page_no, page))
    for cap in caps.values():
        cap.release()

    for no, rows in sheets:
        gap_row = np.full((8, rows[0].shape[1], 3), 40, np.uint8)
        stacked = []
        for i, r in enumerate(rows):
            if i:
                stacked.append(gap_row)
            stacked.append(r)
        cv2.imwrite(str(out / f"sheet_{no:02d}.png"), np.vstack(stacked))
    (out / "labels.json").write_text(
        json.dumps({"seed": args.seed, "items": labels},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"事件 {len(labels)} 条，拼图 {len(sheets)} 页 -> {out}")
    print("填写 labels.json 的 verdict: tp / fp_empty / fp_flicker / noisy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
