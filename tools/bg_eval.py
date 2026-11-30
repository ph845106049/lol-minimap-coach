"""时域中位数背景检测器（实验版）：候选 = 与静态背景不同的连通区域。

小地图不滚动，整张地图是静态渲染。因此
    mask = |frame - median_bg| > thr
只剩「当前覆盖在地图上的动态元素」——英雄图标为主，
另有少量噪声（视野渐变、野怪计时、眼位、信号）。

本文件先做两件事：
  1) 构建/缓存背景（按 368x368 归一化，吸收 ROI 尺寸抖动）；
  2) 在人工标注帧上验证召回：标注出的英雄中心是否都落在某个连通区域内。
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

from lolcoach.capture import ROILocator          # noqa: E402
from lolcoach.config import load_config          # noqa: E402

SZ = 368


def make_locator(cfg):
    return ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                      min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))


def build_bg(source: str, start: float, frames: int, every: int, n_sel: int,
             cache: Path) -> np.ndarray:
    if cache.is_file():
        return np.load(cache)["bg"]
    cfg = load_config(None)
    loc = make_locator(cfg)
    cap = cv2.VideoCapture(str(ROOT / source))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    i0 = int(start * fps)
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    keep = []
    idx = i0 - 1
    n = 0
    while n < frames:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        n += 1
        if (idx - i0) % every:
            continue
        roi = loc.update(frame, idx)
        keep.append(cv2.resize(roi.crop(frame), (SZ, SZ),
                               interpolation=cv2.INTER_AREA))
    cap.release()
    sel = np.linspace(0, len(keep) - 1, min(n_sel, len(keep))).astype(int)
    bg = np.median(np.stack([keep[i] for i in sel]), axis=0).astype(np.uint8)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, bg=bg)
    return bg


def diff_mask(crop_n: np.ndarray, bg: np.ndarray, thr: float) -> np.ndarray:
    d = np.abs(crop_n.astype(np.int16) - bg.astype(np.int16)).sum(axis=2)
    m = (d > thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return m


def blobs(mask: np.ndarray, min_area: int = 120, max_area: int = 4000):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < min_area or a > max_area:
            continue
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        out.append({"area": a, "cx": float(cent[i][0]), "cy": float(cent[i][1]),
                    "x": int(stats[i, cv2.CC_STAT_LEFT]),
                    "y": int(stats[i, cv2.CC_STAT_TOP]), "w": w, "h": h,
                    "r_equiv": float(np.sqrt(a / np.pi))})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=13.0)
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--bg-n", type=int, default=80)
    ap.add_argument("--thr", type=float, default=42.0)
    ap.add_argument("--min-area", type=int, default=120)
    ap.add_argument("--manifest", default="out/lab2/a/manifest.json")
    ap.add_argument("--labels", default="data/real/lab_a.json")
    ap.add_argument("--cache", default="out/probe/bg_a.npz")
    ap.add_argument("--out", default="out/probe/bgdet_a")
    args = ap.parse_args(argv)

    bg = build_bg(args.source, args.start, args.frames, args.every, args.bg_n,
                  ROOT / args.cache)
    print("bg ready", bg.shape)

    labels = json.loads((ROOT / args.labels).read_text(encoding="utf-8"))
    man = json.loads((ROOT / args.manifest).read_text(encoding="utf-8"))
    by_frame = {fr["frame"]: fr for fr in man["frames"]}

    cap = cv2.VideoCapture(str(ROOT / args.source))
    outd = ROOT / args.out
    outd.mkdir(parents=True, exist_ok=True)

    frames = sorted(int(k) for k in labels if str(k).isdigit())
    tot_h = tot_hit = 0
    for f in frames:
        fr = by_frame.get(f)
        if fr is None:
            print(f"f{f}: 不在 manifest 里，跳过")
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        from lolcoach.capture import ROI
        crop = ROI.from_dict(fr["roi"]).crop(img)
        S = float(min(crop.shape[:2]))
        crop_n = cv2.resize(crop, (SZ, SZ), interpolation=cv2.INTER_AREA)
        mask = diff_mask(crop_n, bg, args.thr)
        bs = blobs(mask, args.min_area)
        # 标注英雄位置（候选精修中心）映射到 368 空间
        heroes = labels[str(f)]
        hpts = [((c["x"] / S) * SZ, (c["y"] / S) * SZ)
                for c in fr["cands"] if c["i"] in heroes]
        # 每个英雄是否落在某个 blob 里（允许 1.2r 容差）
        hit = 0
        for (hx, hy) in hpts:
            ok_hit = False
            for b in bs:
                if (b["x"] - 3 <= hx <= b["x"] + b["w"] + 3 and
                        b["y"] - 3 <= hy <= b["y"] + b["h"] + 3):
                    ok_hit = True
                    break
                if np.hypot(hx - b["cx"], hy - b["cy"]) < 1.2 * max(6, b["r_equiv"]):
                    ok_hit = True
                    break
            hit += 1 if ok_hit else 0
        tot_h += len(hpts)
        tot_hit += hit
        print(f"f{f}: heroes={len(hpts)} covered={hit}  blobs={len(bs)}  "
              f"areas={[b['area'] for b in bs]}")
        vis = crop_n.copy()
        for b in bs:
            cv2.rectangle(vis, (b["x"], b["y"]), (b["x"] + b["w"], b["y"] + b["h"]),
                          (0, 255, 0), 1)
        for (hx, hy) in hpts:
            cv2.drawMarker(vis, (int(hx), int(hy)), (0, 0, 255),
                           cv2.MARKER_CROSS, 9, 1)
        z = cv2.resize(np.hstack([crop_n, vis]),
                       None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(outd / f"bgdet_f{f:06d}.png"), z)

    print(f"\n召回（标注英雄被 blob 覆盖的比例）= {tot_hit}/{tot_h} "
          f"= {tot_hit / max(1, tot_h):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
