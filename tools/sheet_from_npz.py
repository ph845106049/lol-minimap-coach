"""把 cands.npz 里指定下标的候选渲染成核对表（用于补标新增候选）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--labels", default="", help="已有标注，用来自动排除已标过的")
    ap.add_argument("--labels2", default="", help="第二份已有标注")
    ap.add_argument("--per-sheet", type=int, default=40)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--cell", type=int, default=104)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    d = np.load(ROOT / args.cands, allow_pickle=True)
    P = d["P"]
    meta = json.loads(str(d["meta"]))
    done = set()
    for p in (args.labels, args.labels2):
        if p:
            lab = json.loads((ROOT / p).read_text(encoding="utf-8"))
            done |= set(lab.get("pos", [])) | set(lab.get("neg", []))
    todo = [i for i in range(len(P)) if i not in done]
    print(f"total={len(P)} 已标注={len(done)} 待标={len(todo)}")

    outd = ROOT / (args.out or str(Path(args.cands).parent / "sheets_new"))
    outd.mkdir(parents=True, exist_ok=True)
    cell, cols, per = args.cell, args.cols, args.per_sheet
    index = []
    for s0 in range(0, len(todo), per):
        grp = todo[s0:s0 + per]
        rows = (len(grp) + cols - 1) // cols
        canvas = np.full((rows * cell, cols * cell, 3), 20, np.uint8)
        for j, gi in enumerate(grp):
            rr, cc = divmod(j, cols)
            im = cv2.resize(P[gi], (cell - 10, cell - 10),
                            interpolation=cv2.INTER_NEAREST)
            y0, x0 = rr * cell + 5, cc * cell + 5
            canvas[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
            cv2.putText(canvas, str(j), (cc * cell + 8, rr * cell + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(canvas, str(j), (cc * cell + 8, rr * cell + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 1, cv2.LINE_AA)
        p = outd / f"new_{s0 // per:02d}.png"
        cv2.imwrite(str(p), canvas)
        index.append({"sheet": s0 // per, "file": str(p.relative_to(ROOT)),
                      "items": [{"k": j, "gi": gi, "frame": meta[gi]["frame"]}
                                for j, gi in enumerate(grp)]})
        print(p.name, len(grp))
    (outd / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
