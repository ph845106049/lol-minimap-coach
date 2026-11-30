"""跑「背景差分闸门 + 霍夫」流水线，导出候选特征/图块/核对表。

产出：
    cands.npz   特征矩阵 + 图块 + 元信息
    sheet_XX.png 人工核对表（8x5 格，每格一个候选）
    sheet_index.json 格号 -> (frame, x, y)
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
sys.path.insert(0, str(ROOT / "tools"))

from lolcoach.capture import ROI, ROILocator          # noqa: E402
from lolcoach.config import load_config                # noqa: E402
from lolcoach.bgdet import BgDetector, propose         # noqa: E402
from label_sheet import hough                          # noqa: E402
from feats import candidate_features, patch, to_vector, FEATURES   # noqa: E402


def cands_for(det, crop, shift, r_typ, k, snap=True):
    ref = det.to_ref(crop, shift)
    mask = det.mask(crop, shift)
    return ref, mask, propose(ref, mask, r_typ, k, snap=snap)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=13.0)
    ap.add_argument("--cache", default="out/probe/bg2_a.npz")
    ap.add_argument("--frame-list", default="")
    ap.add_argument("--stride", type=int, default=60)
    ap.add_argument("--from-frame", type=int, default=0)
    ap.add_argument("--to-frame", type=int, default=0)
    ap.add_argument("--k", type=float, default=0.065)
    ap.add_argument("--out", default="out/cands_a")
    ap.add_argument("--per-sheet", type=int, default=40)
    ap.add_argument("--cell", type=int, default=104)
    args = ap.parse_args(argv)

    d = np.load(ROOT / args.cache)
    det = BgDetector(d["bg"], bg_origin=tuple(int(v) for v in d["origin"]),
                     bg_std=d["std"] if "std" in d else None)
    S = float(min(d["bg"].shape[:2]))
    r_typ = det.r_typ * S

    if args.frame_list.strip():
        want = [int(v) for v in args.frame_list.split(",") if v.strip()]
    else:
        lo = args.from_frame
        hi = args.to_frame or int(cv2.VideoCapture(str(ROOT / args.source))
                                  .get(cv2.CAP_PROP_FRAME_COUNT))
        want = list(range(lo, hi, args.stride))
    want = sorted(set(want))
    if not want:
        raise SystemExit("没有可用帧")

    cfg = load_config(None)
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    cap = cv2.VideoCapture(str(ROOT / args.source))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    i0 = int(args.start * fps)
    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)

    X, P, meta = [], [], []
    idx = i0 - 1
    n = 0
    last = want[-1]
    want_set = set(want)
    while idx < last:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        roi = loc.update(frame, idx)
        if idx not in want_set:
            continue
        n += 1
        crop = roi.crop(frame)
        shift = det.shift_for((roi.x, roi.y))
        ref, mask, cands = cands_for(det, crop, shift, r_typ, args.k)
        for (x, y, r) in cands:
            f = candidate_features(ref, mask, x, y, r_typ)
            X.append(to_vector(f))
            P.append(patch(ref, x, y, r_typ, sz=32))
            meta.append({"frame": idx, "x": round(x, 1), "y": round(y, 1),
                         "r": round(r, 1), "feat": {k: round(v, 3) for k, v in f.items()}})
    cap.release()

    outd = ROOT / args.out
    outd.mkdir(parents=True, exist_ok=True)
    Xa = np.stack(X) if X else np.zeros((0, len(FEATURES)), np.float32)
    Pa = np.stack(P) if P else np.zeros((0, 32, 32, 3), np.uint8)
    np.savez_compressed(outd / "cands.npz", X=Xa, P=Pa,
                        meta=json.dumps(meta, ensure_ascii=False),
                        features=json.dumps(FEATURES),
                        r_typ=r_typ, source=args.source)
    print(f"frames={n} candidates={len(meta)} r_typ={r_typ:.1f} -> {outd/'cands.npz'}")

    per, cell = args.per_sheet, args.cell
    cols = 8
    index = []
    for s0 in range(0, len(P), per):
        grp = list(range(s0, min(s0 + per, len(P))))
        rows = (len(grp) + cols - 1) // cols
        canvas = np.full((rows * cell, cols * cell, 3), 20, np.uint8)
        for j, gi in enumerate(grp):
            rr, cc = divmod(j, cols)
            im = cv2.resize(Pa[gi], (cell - 10, cell - 10),
                            interpolation=cv2.INTER_NEAREST)
            y0, x0 = rr * cell + 5, cc * cell + 5
            canvas[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
            cv2.putText(canvas, str(j), (cc * cell + 8, rr * cell + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(canvas, str(j), (cc * cell + 8, rr * cell + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 1, cv2.LINE_AA)
        p = outd / f"sheet_{s0 // per:02d}.png"
        cv2.imwrite(str(p), canvas)
        index.append({"sheet": s0 // per, "file": str(p.relative_to(ROOT)),
                      "items": [{"k": j, "gi": gi, "frame": meta[gi]["frame"],
                                 "x": meta[gi]["x"], "y": meta[gi]["y"]}
                                for j, gi in enumerate(grp)]})
        print(f"{p.name} cells={len(grp)}")
    (outd / "sheet_index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
