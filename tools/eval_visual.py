"""验证可视化：把分类器的判断画回小地图，并导出 FP/FN 裁剪供人工确认。

为什么需要它
------------
候选级的 P/R 会被两件事污染：
    1. 同一堆重叠英雄占了好几个候选编号，只有一个算 TP，其余全算 FP；
    2. 人工标注是“部分标注”，漏标的真英雄会被当成 FP。
所以这里除了数字，还要把图摊开来看：绿圈=预测英雄，红叉=预测为英雄但
人工没标，黄圈=人工标了但模型没判。看图 3 秒就能判断到底是模型错了还是
标注漏了。

用法：
    python tools/eval_visual.py --weights out/cls_a.pt --start 13 \
        --frames 390,450,510,570,630 --out out/eval_a
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from lolcoach.capture import ROI, ROILocator, VideoSource     # noqa: E402
from lolcoach.config import load_config                        # noqa: E402
from lolcoach.ringfeat import refine                           # noqa: E402
from label_sheet import hough                                  # noqa: E402
from export_ds import crop_norm                                # noqa: E402
from train_cls import Net, predict                             # noqa: E402


def tile(cells, labels, cols=8, cell=104):
    rows = (len(cells) + cols - 1) // cols
    out = np.zeros((max(1, rows) * cell, cols * cell, 3), np.uint8)
    for i, (im, lab) in enumerate(zip(cells, labels)):
        r, c = divmod(i, cols)
        y0, x0 = r * cell, c * cell
        h, w = im.shape[:2]
        s = min(1.0, (cell - 16) / float(max(h, w)))
        im2 = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))),
                         interpolation=cv2.INTER_NEAREST)
        out[y0 + 14:y0 + 14 + im2.shape[0], x0 + 2:x0 + 2 + im2.shape[1]] = im2
        cv2.putText(out, lab, (x0 + 2, y0 + 11), cv2.FONT_HERSHEY_SIMPLEX,
                    0.32, (120, 255, 120), 1, cv2.LINE_AA)
        cv2.rectangle(out, (x0, y0), (x0 + cell - 1, y0 + cell - 1), (60, 60, 60), 1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="out/cls_a.pt")
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=13.0)
    ap.add_argument("--frames", default="390,450,510,570,630")
    ap.add_argument("--labels", default="data/real/lab_a.json")
    ap.add_argument("--k", type=float, default=0.065)
    ap.add_argument("--thr", type=float, default=0.6)
    ap.add_argument("--zoom", type=float, default=4.0)
    ap.add_argument("--out", default="out/eval_a")
    args = ap.parse_args(argv)

    net = Net()
    net.load_state_dict(torch.load(ROOT / args.weights, map_location="cpu"))
    labels = json.loads((ROOT / args.labels).read_text(encoding="utf-8"))
    want = [int(v) for v in args.frames.split(",") if v.strip()]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config(None)
    src = VideoSource(str(ROOT / args.source))
    if args.start > 0:
        src.cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    i0 = int(args.start * src.fps)
    idx = i0 - 1
    want_set = set(want)
    fp_cells, fp_labs, fn_cells, fn_labs = [], [], [], []
    tot_tp = tot_fp = tot_fn = 0
    while want_set:
        frame, _ = src.read()
        if frame is None:
            break
        idx += 1
        if idx not in want_set:
            continue
        want_set.discard(idx)
        roi = loc.update(frame, idx)
        crop = roi.crop(frame)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        rows = sorted([(int(x), int(y), int(r)) for x, y, r in hough(crop, args.k)],
                      key=lambda c: (round(c[1] / 12), c[0]))
        patches, centers = [], []
        for (x, y, r) in rows:
            nx, ny, nr, _ = refine(gray, float(x), float(y), float(r), n_pos=3, n_rad=2)
            patches.append(crop_norm(crop, nx, ny, nr))
            centers.append((nx, ny, nr))
        p = predict(net, np.stack(patches)) if patches else np.zeros(0)
        heroes = set(labels.get(str(idx), []))

        z = args.zoom
        vis = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        for i, ((nx, ny, nr), pi) in enumerate(zip(centers, p), 1):
            cc = (int(nx * z), int(ny * z))
            pred = pi >= args.thr
            is_hero = i in heroes
            if pred and is_hero:
                tot_tp += 1
                col, tag = (0, 255, 0), f"{i}"
            elif pred and not is_hero:
                tot_fp += 1
                col, tag = (0, 0, 255), f"X{i}"
                _push(fp_cells, fp_labs, crop, nx, ny, nr, f"f{idx}#{i} p{pi:.2f}")
            elif is_hero:
                tot_fn += 1
                col, tag = (0, 220, 255), f"?{i}"
                _push(fn_cells, fn_labs, crop, nx, ny, nr, f"f{idx}#{i} p{pi:.2f}")
            else:
                continue
            cv2.circle(vis, cc, int(nr * z), col, 2, cv2.LINE_AA)
            cv2.putText(vis, tag, (cc[0] - int(nr * z) - 4, cc[1] - int(nr * z)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(vis, tag, (cc[0] - int(nr * z) - 4, cc[1] - int(nr * z)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
        cv2.imwrite(str(out / f"pred_f{idx:06d}.png"), vis)
        print(f"f{idx}: n={len(rows)} pred={int((p >= args.thr).sum())} gt={len(heroes)}")
    src.release()

    if fp_cells:
        cv2.imwrite(str(out / "fp.png"), tile(fp_cells, fp_labs))
    if fn_cells:
        cv2.imwrite(str(out / "fn.png"), tile(fn_cells, fn_labs))
    pr = tot_tp / max(1, tot_tp + tot_fp)
    rc = tot_tp / max(1, tot_tp + tot_fn)
    f1 = 2 * pr * rc / max(1e-9, pr + rc)
    print(f"\nth={args.thr}  候选级 TP={tot_tp} FP={tot_fp} FN={tot_fn} "
          f"P={pr:.3f} R={rc:.3f} F1={f1:.3f}")
    print("图 ->", out)
    return 0


def _push(cells, labs, crop, nx, ny, nr, lab):
    pad = int(nr * 1.7) + 3
    y0, y1 = max(0, int(ny) - pad), int(ny) + pad
    x0, x1 = max(0, int(nx) - pad), int(nx) + pad
    patch = crop[y0:y1, x0:x1]
    if patch.size == 0:
        return
    z = cv2.resize(patch, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    cv2.circle(z, ((int(nx) - x0) * 4, (int(ny) - y0) * 4), int(nr * 4),
               (0, 255, 255), 1)
    cells.append(z)
    labs.append(lab)


if __name__ == "__main__":
    raise SystemExit(main())
