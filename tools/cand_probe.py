"""候选探针：把小地图上**所有**霍夫圆候选连特征一起导出来。

用途不是检测，而是**看清问题**：
    - 现有 ring 后端要求「8 扇区里 6 个有队色」才接受，召回被这一条卡死；
    - 想换成「内圆头像纹理」判别，得先知道真实候选长什么样。

输出：
    1. out/probe/cands.json        每帧候选的坐标/半径/全部特征
    2. out/probe/sheet_XX.png      候选裁剪拼图（每格带 f帧_序号 编号），供人工判类
    3. out/probe/ctx_fXXXXXX.png   该帧小地图 4x 放大图（编号叠加，看上下文）

用法：
    python tools/cand_probe.py --source data/real/clip_b.mp4 --start 60 \
        --frames 600 --every 20 --out out/probe
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.capture import ROI, ROILocator, VideoSource   # noqa: E402
from lolcoach.config import load_config                    # noqa: E402


# --------------------------------------------------------------------- 特征
def _polar_masks(size: int, r: float):
    """生成内圆 / 环带 / 外圈三张 mask（以 size/2 为圆心）。"""
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0
    d = np.hypot(xx - c, yy - c)
    inner = d <= r * 0.72
    rim = (d > r * 0.82) & (d <= r * 1.12)
    outer = (d > r * 1.25) & (d <= r * 1.75)
    return inner, rim, outer


def features(patch_bgr: np.ndarray, r: float) -> dict:
    """单个候选的图像特征。patch 边长必须 = 2*ceil(1.8*r)+1 左右，中心即候选中心。"""
    h, w = patch_bgr.shape[:2]
    size = min(h, w)
    patch = patch_bgr[:size, :size]
    c = (size - 1) / 2.0
    inner, rim, outer = _polar_masks(size, r)
    n_in = max(1, int(inner.sum()))
    n_rim = max(1, int(rim.sum()))
    n_out = max(1, int(outer.sum()))

    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)

    def mean(m, arr):
        return float(arr[m].mean()) if m.any() else 0.0

    def std(m, arr):
        return float(arr[m].std()) if m.any() else 0.0

    # 色相离散度：内圆里"高饱和"像素落进多少个 18 分箱
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    hh = hue[inner & (sat >= 70)]
    hue_bins = int(np.unique((hh.astype(np.int32) // 10).clip(0, 17)).size) if hh.size else 0

    # 内圆的"背景占比"：低饱和低梯度像素 → 说明内圆是空的（眼位环 / 盾形塔）
    flat = (sat[inner] < 55) | (val[inner] < 45)
    flat_ratio = float(flat.mean()) if flat.size else 1.0

    # 环带色相（队色）——沿用 detector 的判据但只记录不判定
    ei = int(np.median(mag[inner])) if n_in else 0

    return {
        "grad_in": round(mean(inner, mag), 1),
        "grad_rim": round(mean(rim, mag), 1),
        "grad_out": round(mean(outer, mag), 1),
        "std_in": round(std(inner, gray), 1),
        "std_rim": round(std(rim, gray), 1),
        "sat_in": round(mean(inner, sat.astype(np.float32)), 1),
        "sat_rim": round(mean(rim, sat.astype(np.float32)), 1),
        "val_in": round(mean(inner, val.astype(np.float32)), 1),
        "val_rim": round(mean(rim, val.astype(np.float32)), 1),
        "hue_bins": hue_bins,
        "flat_ratio": round(flat_ratio, 3),
        "mag_med_in": ei,
        # 内圆与环带的“亮度反差”：英雄头像里外差异明显，装饰/地形几乎一致
        "d_val": round(abs(mean(inner, val.astype(np.float32))
                           - mean(rim, val.astype(np.float32))), 1),
        "d_sat": round(abs(mean(inner, sat.astype(np.float32))
                           - mean(rim, sat.astype(np.float32))), 1),
    }


# --------------------------------------------------------------------- 拼图
def _sheet(cells: List[np.ndarray], labels: List[str], cols: int = 8,
           cell: int = 104) -> np.ndarray:
    rows = (len(cells) + cols - 1) // cols
    sheet = np.zeros((rows * cell, cols * cell, 3), np.uint8)
    for i, (im, lab) in enumerate(zip(cells, labels)):
        rr, cc = divmod(i, cols)
        y0, x0 = rr * cell, cc * cell
        h, w = im.shape[:2]
        s = min(1.0, (cell - 18) / float(max(h, w)))
        im2 = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))),
                         interpolation=cv2.INTER_NEAREST)
        y1 = y0 + 14 + (cell - 18 - im2.shape[0]) // 2
        x1 = x0 + (cell - im2.shape[1]) // 2
        sheet[y1:y1 + im2.shape[0], x1:x1 + im2.shape[1]] = im2
        cv2.putText(sheet, lab, (x0 + 2, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.33, (120, 255, 120), 1, cv2.LINE_AA)
        cv2.rectangle(sheet, (x0, y0), (x0 + cell - 1, y0 + cell - 1), (60, 60, 60), 1)
    return sheet


def _draw_ctx(crop: np.ndarray, cands: List[dict], scale: float = 4.0) -> np.ndarray:
    out = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    for i, c in enumerate(cands, 1):
        cc = (int(c["x"] * scale), int(c["y"] * scale))
        rr = int(c["r"] * scale)
        cv2.circle(out, cc, rr, (0, 255, 255), 1)
        cv2.putText(out, str(i), (cc[0] - 6, cc[1] - rr - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, str(i), (cc[0] - 6, cc[1] - rr - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------- 主流程
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--every", type=int, default=20, help="每 N 帧采样一帧")
    ap.add_argument("--out", default="out/probe")
    ap.add_argument("--hough-k", type=float, default=0.045, help="越低候选越多")
    ap.add_argument("--rmin", type=float, default=0.024)
    ap.add_argument("--rmax", type=float, default=0.062)
    ap.add_argument("--per-sheet", type=int, default=32)
    ap.add_argument("--max-sheets", type=int, default=0, help="0=不限")
    args = ap.parse_args(argv)

    cfg = load_config(None)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = VideoSource(args.source)
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"]["relocate_min_iou"]))
    if args.start > 0:
        src.cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)
        loc_start = int(args.start * src.fps)
    else:
        loc_start = 0

    base = Path(args.source).stem
    frames_out = []
    cells, labels = [], []
    sheet_i = 0
    idx = loc_start - 1
    processed = 0
    while processed < args.frames:
        frame, _ = src.read()
        if frame is None:
            break
        idx += 1
        processed += 1
        if (idx - loc_start) % args.every:
            continue
        roi = loc.update(frame, idx)
        crop = roi.crop(frame)
        h, w = crop.shape[:2]
        S = min(h, w)
        min_r = max(6, int(round(args.rmin * S)))
        max_r = max(min_r + 3, int(round(args.rmax * S)))
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        circles = cv2.HoughCircles(cv2.medianBlur(gray, 3), cv2.HOUGH_GRADIENT,
                                   dp=1.2, minDist=max(8, int(0.8 * min_r)),
                                   param1=90, param2=max(8.0, args.hough_k * S),
                                   minRadius=min_r, maxRadius=max_r)
        cands: List[dict] = []
        if circles is not None:
            for x, y, r in np.round(circles[0]).astype(int):
                pad = int(np.ceil(1.8 * r))
                if x - pad < 0 or y - pad < 0 or x + pad >= w or y + pad >= h:
                    continue
                patch = crop[y - pad:y + pad + 1, x - pad:x + pad + 1]
                f = features(patch, float(r))
                cands.append({"x": int(x), "y": int(y), "r": int(r), **f,
                              "_patch": patch})
        cands.sort(key=lambda c: (round(c["y"] / 12), c["x"]))
        rec = {"frame": idx, "roi": roi.to_dict(),
               "cands": [{k: v for k, v in c.items() if k != "_patch"} for c in cands]}
        frames_out.append(rec)

        cv2.imwrite(str(out / f"ctx_f{idx:06d}.png"), _draw_ctx(crop, cands))
        for i, c in enumerate(cands, 1):
            p = c["_patch"]
            z = cv2.resize(p, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_NEAREST)
            cells.append(z)
            labels.append(f"{idx}:{i} r{c['r']}")

    sheets = []
    ps = max(1, args.per_sheet)
    for s in range(0, len(cells), ps):
        if args.max_sheets and sheet_i >= args.max_sheets:
            break
        sh = _sheet(cells[s:s + ps], labels[s:s + ps], cols=8)
        p = out / f"sheet_{sheet_i:02d}.png"
        cv2.imwrite(str(p), sh)
        sheets.append(str(p))
        sheet_i += 1

    (out / "cands.json").write_text(json.dumps(
        {"source": args.source, "hough_k": args.hough_k,
         "roi_size": frames_out[0]["roi"]["w"] if frames_out else 0,
         "frames": frames_out}, ensure_ascii=False), encoding="utf-8")
    print(f"sampled {len(frames_out)} frames, {len(cells)} candidates, "
          f"{len(sheets)} sheets -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
