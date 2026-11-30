"""静态地图实验：验证「位置长期不变」能不能把塔/装饰/倒计时数字整片剔掉。

背景：塔徽章的内圈是**闭合亮环**（和英雄图标一模一样），环特征无法区分；
      但塔、野怪营地、基地装饰、插件倒计时数字全都**位置恒定**。
      英雄即使在原地站桩，也不会在同一个 4px 格子待满整段录像。

做法：
    1. 逐帧跑霍夫候选，把候选中心换成**归一化坐标**（小地图会缩放，像素坐标不可比）；
    2. 量化到网格，累计「多少帧在格子里出现过」→ rate；
    3. rate 高 = 静态装饰；rate 低 = 会移动的目标。
    4. 在人工标注帧上对比「剔除前 / 剔除后」的候选级 P/R。

用法：
    python tools/static_experiment.py --source data/real/clip_a.mp4 --start 13 --frames 300 --every 2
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
from lolcoach.capture import ROILocator, VideoSource    # noqa: E402
from lolcoach.config import load_config                 # noqa: E402

HERO = {
    390: [5, 13, 14, 15, 17, 18, 19, 23],
    450: [1, 4, 5, 11, 13, 14, 15, 16, 19, 20],
    510: [1, 2, 5, 6, 7, 11, 15, 16, 17, 19, 20, 22, 23, 32, 33],
    570: [1, 2, 3, 4, 15, 16, 17, 18, 19, 22, 31, 32, 35, 36],
    630: [1, 2, 3, 13, 16, 17, 20, 21, 30, 31, 32, 34],
}


def hough(crop, k=0.065, rmin=0.024, rmax=0.062):
    h, w = crop.shape[:2]
    S = min(h, w)
    min_r = max(6, int(round(rmin * S)))
    max_r = max(min_r + 3, int(round(rmax * S)))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    c = cv2.HoughCircles(cv2.medianBlur(gray, 3), cv2.HOUGH_GRADIENT, dp=1.2,
                         minDist=max(8, int(0.8 * min_r)), param1=90,
                         param2=max(8.0, k * S), minRadius=min_r, maxRadius=max_r)
    if c is None:
        return np.zeros((0, 3))
    return np.round(c[0]).astype(np.int32)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=13.0)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--k", type=float, default=0.065)
    ap.add_argument("--grid", type=float, default=0.010, help="网格边长（相对小地图短边）")
    ap.add_argument("--out", default="out/probe/static.json")
    args = ap.parse_args(argv)

    cfg = load_config(None)
    src = VideoSource(args.source)
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    if args.start > 0:
        src.cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)
    i0 = int(args.start * src.fps)
    idx = i0 - 1
    n = 0
    G = int(round(1.0 / args.grid))
    hit = np.zeros((G + 1, G + 1), np.int32)
    frames = []          # [(idx, S, list[(x,y,r,nx,ny)])]
    while n < args.frames:
        frame, _ = src.read()
        if frame is None:
            break
        idx += 1
        n += 1
        if (idx - i0) % args.every:
            continue
        roi = loc.update(frame, idx)
        crop = roi.crop(frame)
        S = min(crop.shape[:2])
        cs = hough(crop, args.k)
        rows = []
        cells = set()
        for x, y, r in cs:
            nx, ny = x / S, y / S
            gi, gj = int(nx * G), int(ny * G)
            cells.add((gi, gj))
            rows.append((int(x), int(y), int(r), nx, ny))
        if cells:
            frames_count = len(frames) + 1
            for (gi, gj) in cells:
                hit[gi, gj] += 1
        frames.append({"idx": idx, "S": S, "cands": rows})
    src.release()

    nf = len(frames)
    rate = hit / max(1, nf)
    print(f"frames={nf}  grid={G}x{G}  static cells(rate>0.85): "
          f"{int((rate > 0.85).sum())}")

    # ---- 在标注帧上评估：候选级 P/R，剔除前后对比
    def rate_of(nx, ny):
        gi, gj = min(G, int(nx * G)), min(G, int(ny * G))
        # 取 3x3 邻域最大值，容忍量化边界抖动
        i0_, i1_ = max(0, gi - 1), min(G, gi + 2)
        j0_, j1_ = max(0, gj - 1), min(G, gj + 2)
        return float(rate[i0_:i1_, j0_:j1_].max())

    rows = []
    for fr in frames:
        if fr["idx"] not in HERO:
            continue
        heroes = set(HERO[fr["idx"]])
        cands = sorted(fr["cands"], key=lambda c: (round(c[1] / 12), c[0]))
        rows.append((fr["idx"], heroes, cands))

    for th in (1.1, 0.95, 0.85, 0.75, 0.65, 0.55, 0.45):
        tp = fp = fn = 0
        for idx, heroes, cands in rows:
            for i, c in enumerate(cands, 1):
                rt = rate_of(c[3], c[4])
                keep = rt < th
                if not keep:
                    if i in heroes:
                        fn += 1
                else:
                    if i in heroes:
                        tp += 1
                    else:
                        fp += 1
        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        f1 = 2 * pr * rc / max(1e-9, pr + rc)
        print(f"  th={th:.2f}  TP={tp:3d} FP={fp:3d} FN={fn:3d}  "
              f"P={pr:.3f} R={rc:.3f} F1={f1:.3f}")
    print(f"  th=1.10 等于不剔除（基线）")

    # ---- 保存每帧候选的 rate，便于后续分析
    outp = ROOT / args.out
    outp.parent.mkdir(parents=True, exist_ok=True)
    dump = []
    for fr in frames:
        if fr["idx"] not in HERO:
            continue
        heroes = set(HERO[fr["idx"]])
        cands = sorted(fr["cands"], key=lambda c: (round(c[1] / 12), c[0]))
        dump.append({"frame": fr["idx"], "S": fr["S"],
                     "cands": [{"i": i, "x": c[0], "y": c[1], "r": c[2],
                                "nx": round(c[3], 4), "ny": round(c[4], 4),
                                "rate": round(rate_of(c[3], c[4]), 3),
                                "hero": i in heroes}
                               for i, c in enumerate(cands, 1)]})
    outp.write_text(json.dumps({"frames": dump}, ensure_ascii=False), encoding="utf-8")
    print("dump ->", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
