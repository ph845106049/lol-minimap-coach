"""导出候选分类数据集：自动打标签 + 人工标注帧完全留出。

自动标签口径（只用**时序**，不看外观，所以不会跟外观特征循环论证）：
    正样本  path >= 0.10 且 life >= 20        —— 真的移动过，塔/装饰不可能
    负样本  life >= 150 且 path <= 0.02        —— 长期钉在一个点
    其余    -1（忽略，不进 loss）

“人工标注帧所在轨迹”的样本整体排除，保证 tools/feat_eval 的人工验证集干净。

用法：
    python tools/export_ds.py --source data/real/clip_a.mp4 --start 13 --frames 600 --every 2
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
from lolcoach.capture import ROILocator, VideoSource     # noqa: E402
from lolcoach.config import load_config                  # noqa: E402
from lolcoach.ringfeat import refine                     # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
from traj_experiment import SimpleTracker, traj_stats, hough   # noqa: E402

SZ = 36
CROP_K = 2.4      # 裁剪边长 = CROP_K * r


def crop_norm(crop: np.ndarray, x: float, y: float, r: float) -> np.ndarray:
    """以 (x,y) 为心裁 CROP_K*r 见方，缩放到 SZ。贴边补黑，保持几何一致。"""
    half = CROP_K * r / 2.0
    x0, y0 = int(round(x - half)), int(round(y - half))
    s = int(round(2 * half)) + 1
    buf = np.zeros((s, s, 3), np.uint8)
    H, W = crop.shape[:2]
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(W, x0 + s), min(H, y0 + s)
    if sx1 > sx0 and sy1 > sy0:
        buf[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = crop[sy0:sy1, sx0:sx1]
    return cv2.resize(buf, (SZ, SZ), interpolation=cv2.INTER_AREA)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=13.0)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--k", type=float, default=0.065)
    ap.add_argument("--out", default="out/ds_a.npz")
    ap.add_argument("--per-track", type=int, default=30, help="每条轨迹最多采几个样本")
    args = ap.parse_args(argv)

    cfg = load_config(None)
    src = VideoSource(args.source)
    if args.start > 0:
        src.cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    i0 = int(args.start * src.fps)
    idx = i0 - 1
    n = 0
    trk = SimpleTracker()
    hit_of = {}
    frames = []      # [{frame, S, roi, rows}]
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
        rows = sorted([(int(x), int(y), int(r)) for x, y, r in cs],
                      key=lambda c: (round(c[1] / 12), c[0]))
        ids = trk.update(idx, [(x / S, y / S, r) for x, y, r in rows])
        for i, tid in enumerate(ids, 1):
            hit_of[(idx, i)] = tid
        frames.append({"frame": idx, "S": S, "roi": roi.to_dict(), "rows": rows})
    src.release()

    stats = [traj_stats(t) for t in trk.tracks]
    lab_a = json.loads((ROOT / "data/real/lab_a.json").read_text(encoding="utf-8"))
    hold_frames = {int(k) for k in lab_a if k.isdigit()}
    hold_tracks = {hit_of[(ff, i)] for (ff, i) in hit_of if ff in hold_frames}

    # ---- 自动标签：只看时序，不看外观，避免与外观特征循环论证
    # 小地图缩放切换会让位置整体跳一下，所以用**相邻帧位移的中位数**：
    # 塔/装饰/野怪/眼位 = 精确 0（除了切换那一两帧），英雄则持续大于 0。
    def auto_label(st: dict) -> int:
        if st["life"] >= 120 and st["step_med"] <= 0.0005:
            return 0                       # 长期一动不动的点 = 塔/装饰
        if st["path"] >= 0.15 and st["life"] >= 20:
            return 1                       # 真的走了一大段 = 英雄
        return -1

    # 第二遍：回读帧取裁剪（ROI 已定，不再定位）
    cap = cv2.VideoCapture(str(ROOT / args.source))
    X, meta = [], []
    per_track = int(args.per_track)
    used: dict = {}
    for fr in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr["frame"])
        ok, frame = cap.read()
        if not ok:
            continue
        crop = ROI_crop(frame, fr["roi"])
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        for i, (x, y, r) in enumerate(fr["rows"], 1):
            tid = hit_of[(fr["frame"], i)]
            st = stats[tid]
            if tid in hold_tracks:
                continue
            y_ = auto_label(st)
            if y_ < 0:
                continue
            # 按轨迹均衡：同一条轨迹（往往是同一个英雄或同一个塔）最多取
            # per_track 个样本，否则一条长轨迹会淹没整个训练集，模型退化成
            # “认这一个头像”。
            if used.get(tid, 0) >= per_track:
                continue
            used[tid] = used.get(tid, 0) + 1
            nx, ny, nr, _ = refine(gray, float(x), float(y), float(r),
                                   n_pos=3, n_rad=2)
            X.append(crop_norm(crop, nx, ny, nr))
            meta.append({"frame": fr["frame"], "i": i, "y": y_,
                         "x": round(nx, 1), "y_px": round(ny, 1), "r": round(nr, 1),
                         "path": round(st["path"], 4), "life": st["life"],
                         "step_med": round(st["step_med"], 5)})
    cap.release()

    Xa = np.stack(X).astype(np.uint8)
    ya = np.array([m["y"] for m in meta], np.int8)
    print(f"samples={len(ya)}  pos={int((ya==1).sum())}  neg={int((ya==0).sum())}")
    print(f"held-out tracks={len(hold_tracks)} (标注帧 {sorted(hold_frames)})")
    outp = ROOT / args.out
    np.savez_compressed(outp, X=Xa, y=ya, meta=json.dumps(meta))
    print("->", outp)
    return 0


def ROI_crop(frame, roi_dict):
    from lolcoach.capture import ROI
    return ROI.from_dict(roi_dict).crop(frame)


if __name__ == "__main__":
    raise SystemExit(main())
