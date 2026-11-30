"""特征评估：读 label_sheet 的候选清单 + 人工标注，在**目标级**与**候选级**同时打分。

标注口径（重要）：
    labels.json = {"帧号": [圆的编号, ...]}，编号来自 label_sheet 导出的图。
    判据是“这个圈的中心落在英雄头像上”，所以同一堆重叠英雄可能占多个编号——
    这在目标级评估时会被自动合并。

用法：
    python tools/feat_eval.py --cand out/lab/a/cands.json --labels data/real/lab_a.json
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
from lolcoach.capture import ROI                     # noqa: E402
from lolcoach.ringfeat import extract                # noqa: E402

FEATS = ["ring_lum", "ring_lo", "ring_std", "ring_contrast", "ring_sharp",
         "ring_cov", "core_mean", "core_std", "core_grad", "core_hue_bins",
         "core_flat", "io_ratio", "gdir_ent", "hue_ent", "top_hue"]


def load_samples(cand_path: Path, labels: dict):
    d = json.loads(cand_path.read_text(encoding="utf-8"))
    src = Path(d["source"])
    if not src.is_absolute():
        src = ROOT / src
    cap = cv2.VideoCapture(str(src))
    pos, neg = [], []
    for fr in d["frames"]:
        idx = fr["frame"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        crop = ROI.from_dict(fr["roi"]).crop(frame)
        heroes = set(labels.get(str(idx)) or labels.get(idx) or [])
        for c in fr["cands"]:
            f, (nx, ny, nr) = extract(crop, c["x"], c["y"], c["r"])
            f.update({"frame": idx, "i": c["i"], "x": nx, "y": ny, "r": nr})
            (pos if c["i"] in heroes else neg).append(f)
    cap.release()
    return pos, neg


def report(pos, neg) -> None:
    print(f"pos={len(pos)} neg={len(neg)}\n")
    print(f"{'feature':14s} {'pos med':>8s} {'p10':>7s} {'p90':>7s} "
          f"{'neg med':>8s} {'p10':>7s} {'p90':>7s} {'sep':>5s} {'F1':>5s}")
    rows = []
    for f in FEATS:
        p = np.array([c[f] for c in pos], float)
        n = np.array([c[f] for c in neg], float)
        iqr = 0.5 * (np.subtract(*np.percentile(p, [75, 25]))
                     + np.subtract(*np.percentile(n, [75, 25])))
        sep = abs(np.median(p) - np.median(n)) / max(1e-6, iqr)
        allv = np.concatenate([p, n])
        lab = np.concatenate([np.ones(p.size), np.zeros(n.size)])
        best = (0, 0, 0)
        for th in np.unique(np.percentile(allv, np.linspace(2, 98, 80))):
            for sign in (1, -1):
                pred = (allv * sign >= th * sign)
                tp = float(((pred == 1) & (lab == 1)).sum())
                fp = float(((pred == 1) & (lab == 0)).sum())
                fn = float(((pred == 0) & (lab == 1)).sum())
                if tp == 0:
                    continue
                pr, rc = tp / (tp + fp), tp / (tp + fn)
                f1 = 2 * pr * rc / (pr + rc)
                if f1 > best[0]:
                    best = (f1, pr, rc)
        rows.append((sep, f, best))
        print(f"{f:14s} {np.median(p):8.1f} {np.percentile(p,10):7.1f} "
              f"{np.percentile(p,90):7.1f} {np.median(n):8.1f} "
              f"{np.percentile(n,10):7.1f} {np.percentile(n,90):7.1f} "
              f"{sep:5.2f} {best[0]:5.3f}")
    print("\n单特征最优 F1（降序）：")
    for sep, f, best in sorted(rows, key=lambda t: -t[2][0]):
        print(f"  {f:14s} F1={best[0]:.3f}  P={best[1]:.3f} R={best[2]:.3f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default="out/lab/a/cands.json")
    ap.add_argument("--labels", default="data/real/lab_a.json")
    ap.add_argument("--dump", default="", help="把样本特征存成 npz，方便后续调分类器")
    args = ap.parse_args(argv)
    labels = json.loads((ROOT / args.labels).read_text(encoding="utf-8"))
    pos, neg = load_samples(ROOT / args.cand, labels)
    report(pos, neg)
    if args.dump:
        X = np.array([[c[f] for f in FEATS] for c in pos + neg], float)
        y = np.array([1] * len(pos) + [0] * len(neg), int)
        np.savez(ROOT / args.dump, X=X, y=y, feats=np.array(FEATS))
        print("dump ->", args.dump)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
