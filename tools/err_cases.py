"""错误分析：把「高分误报」和「低分漏检」的裁剪图导出成拼图，看还剩什么硬骨头。

用法：
    python tools/err_cases.py --probe out/probe/t0.065/cands.json --sheet out/probe/t0.065/err.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lolcoach.capture import ROI                     # noqa: E402
from lolcoach.ringfeat import extract                # noqa: E402

from tools.feat_analysis2 import HERO                 # noqa: E402

SCORE = lambda f: (0.32 * f["ring_contrast"] / 60.0 + 0.30 * f["ring_std"] / 55.0
                   + 0.22 * f["core_std"] / 50.0 + 0.16 * f["ring_sharp"] / -30.0)


def sheet(cells, labels, cols=8, cell=112):
    rows = (len(cells) + cols - 1) // cols
    out = np.zeros((rows * cell, cols * cell, 3), np.uint8)
    for i, (im, lab) in enumerate(zip(cells, labels)):
        r, c = divmod(i, cols)
        y0, x0 = r * cell, c * cell
        h, w = im.shape[:2]
        s = min(1.0, (cell - 16) / float(max(h, w)))
        im2 = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_NEAREST)
        out[y0 + 14:y0 + 14 + im2.shape[0], x0 + 2:x0 + 2 + im2.shape[1]] = im2
        cv2.putText(out, lab, (x0 + 2, y0 + 11), cv2.FONT_HERSHEY_SIMPLEX,
                    0.3, (120, 255, 120), 1, cv2.LINE_AA)
        cv2.rectangle(out, (x0, y0), (x0 + cell - 1, y0 + cell - 1), (60, 60, 60), 1)
    return out


def main() -> int:
    probe = json.loads((ROOT / "out/probe/t0.065/cands.json").read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(str(ROOT / "data/real" / Path(probe["source"]).name))
    recs = []
    for fr in probe["frames"]:
        idx = fr["frame"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        crop = ROI.from_dict(fr["roi"]).crop(frame)
        heroes = set(HERO.get(idx, []))
        cands = sorted(fr["cands"], key=lambda c: (round(c["y"] / 12), c["x"]))
        for i, c in enumerate(cands, 1):
            f, (nx, ny, nr) = extract(crop, c["x"], c["y"], c["r"])
            pad = int(nr * 1.6) + 3
            y0, y1 = max(0, int(ny) - pad), int(ny) + pad
            x0, x1 = max(0, int(nx) - pad), int(nx) + pad
            patch = crop[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            patch = cv2.resize(patch, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
            ctr = ((int(nx) - x0) * 3, (int(ny) - y0) * 3)
            cv2.circle(patch, ctr, int(nr * 3), (0, 255, 255), 1)
            recs.append({"f": f, "s": SCORE(f), "lab": 1 if i in heroes else 0,
                         "img": patch, "tag": f"{idx}:{i}"})
    cap.release()

    fp = sorted([r for r in recs if r["lab"] == 0], key=lambda r: -r["s"])[:32]
    fn = sorted([r for r in recs if r["lab"] == 1], key=lambda r: r["s"])[:24]
    out = Path(probe["source"]).parent
    p1 = ROOT / "out/probe/t0.065/err_fp.png"
    p2 = ROOT / "out/probe/t0.065/err_fn.png"
    cv2.imwrite(str(p1), sheet([r["img"] for r in fp],
                               [f'{r["tag"]} s{r["s"]:.2f}' for r in fp]))
    cv2.imwrite(str(p2), sheet([r["img"] for r in fn],
                               [f'{r["tag"]} s{r["s"]:.2f}' for r in fn]))
    print("fp ->", p1)
    print("fn ->", p2)
    print("\n高分误报 top12:", [(r["tag"], round(r["s"], 2)) for r in fp[:12]])
    print("\n低分漏检 top12:", [(r["tag"], round(r["s"], 2)) for r in fn[:12]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
