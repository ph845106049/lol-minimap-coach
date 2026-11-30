"""把 manifest.json 里的候选导成「一格一候选」的核对表，便于逐格判定。

为什么要一格一候选：整图上叠加编号时，5x 缩放后编号只有 10px 高，
且相邻候选（尤其英雄重叠处）编号会互相压住，人工判定极易出错。
一格一候选后每个候选独立放大到 128px，判定无歧义。

用法：
    python tools/cand_sheet.py --manifest out/lab2/a/manifest.json \
        --per-sheet 48 --cell 128 --zoom-out out/lab2/sheets_a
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

from lolcoach.capture import ROI            # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--per-sheet", type=int, default=48)
    ap.add_argument("--cell", type=int, default=128)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--pad-r", type=float, default=2.1, help="裁窗半宽 = pad_r*r")
    ap.add_argument("--out", default="")
    ap.add_argument("--frames", default="", help="只取这些帧，逗号分隔")
    args = ap.parse_args(argv)

    man = json.loads((ROOT / args.manifest).read_text(encoding="utf-8"))
    outd = ROOT / (args.out or str(Path(args.manifest).parent / "sheets"))
    outd.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(ROOT / man["source"]))
    items = []                      # (frame, i, patch_bgr)
    by_frame = {fr["frame"]: fr for fr in man["frames"]}
    if args.frames.strip():
        keep = {int(v) for v in args.frames.split(",") if v.strip()}
        by_frame = {f: v for f, v in by_frame.items() if f in keep}
    for f in sorted(by_frame):
        fr = by_frame[f]
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        crop = ROI.from_dict(fr["roi"]).crop(img)
        h, w = crop.shape[:2]
        for c in fr["cands"]:
            r = max(4.0, float(c["r"]))
            half = int(round(args.pad_r * r))
            cx, cy = int(round(c["x"])), int(round(c["y"]))
            x0, x1 = max(0, cx - half), min(w, cx + half + 1)
            y0, y1 = max(0, cy - half), min(h, cy + half + 1)
            patch = crop[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            items.append((f, int(c["i"]), patch.copy(), float(c["r"])))
    cap.release()

    cell = int(args.cell)
    cols = int(args.cols)
    per = int(args.per_sheet)
    idx_all = []
    for s0 in range(0, len(items), per):
        grp = items[s0:s0 + per]
        rows = (len(grp) + cols - 1) // cols
        canvas = np.full((rows * cell, cols * cell, 3), 24, np.uint8)
        for k, (f, i, patch, r) in enumerate(grp):
            rr, cc = divmod(k, cols)
            interp = cv2.INTER_NEAREST if patch.shape[0] < cell - 8 else cv2.INTER_AREA
            im = cv2.resize(patch, (cell - 8, cell - 8), interpolation=interp)
            y0 = rr * cell + 4
            x0 = cc * cell + 4
            canvas[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
            # 画候选半径圈，帮助判断“这个圆是不是正好套住头像”
            cx = x0 + im.shape[1] // 2
            cy = y0 + im.shape[0] // 2
            rad = int(round(r * (cell - 8) / (2 * args.pad_r * r + 1)))
            cv2.circle(canvas, (cx, cy), max(4, rad), (0, 255, 0), 1, cv2.LINE_AA)
            tag = f"{k}"
            cv2.putText(canvas, tag, (cc * cell + 6, rr * cell + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(canvas, tag, (cc * cell + 6, rr * cell + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
        sn = s0 // per
        p = outd / f"cand_sheet_{sn:02d}.png"
        cv2.imwrite(str(p), canvas)
        idx_all.append({"sheet": sn, "file": str(p.relative_to(ROOT)),
                        "items": [{"k": k, "frame": f, "i": i}
                                  for k, (f, i, _pa, _r) in enumerate(grp)]})
        print(f"{p.name}  {len(grp)} cells  frames={sorted({x[0] for x in grp})}")
    (outd / "sheet_index.json").write_text(
        json.dumps(idx_all, ensure_ascii=False, indent=1), encoding="utf-8")
    print("total candidates:", len(items), "->", outd / "sheet_index.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
