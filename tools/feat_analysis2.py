"""第二轮特征分析：在**精修后的中心**上重新取特征，看区分度是否起来。

读取 out/probe/t0.065/cands.json 的候选坐标 + ROI，回到原始视频重取裁剪，
用 lolcoach.ringfeat.extract 精修并提特征，再按人工标注的正负样本做统计。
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

HERO = {
    390: [5, 13, 14, 15, 17, 18, 19, 23],
    450: [1, 4, 5, 11, 13, 14, 15, 16, 19, 20],
    510: [1, 2, 5, 6, 7, 11, 15, 16, 17, 19, 20, 22, 23, 32, 33],
    570: [1, 2, 3, 4, 15, 16, 17, 18, 19, 22, 31, 32, 35, 36],
    630: [1, 2, 3, 13, 16, 17, 20, 21, 30, 31, 32, 34],
}

FEATS = ["ring_lum", "ring_lo", "ring_std", "ring_contrast", "ring_sharp",
         "ring_cov", "core_mean", "core_std", "core_grad", "core_hue_bins",
         "core_flat", "io_ratio"]


def main() -> int:
    probe = json.loads((ROOT / "out/probe/t0.065/cands.json").read_text(encoding="utf-8"))
    src_name = Path(probe["source"]).name
    cap = cv2.VideoCapture(str(ROOT / "data/real" / src_name))
    if not cap.isOpened():
        cap = cv2.VideoCapture(probe["source"])

    pos, neg = [], []
    for fr in probe["frames"]:
        idx = fr["frame"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            print("read fail", idx)
            continue
        crop = ROI.from_dict(fr["roi"]).crop(frame)
        heroes = set(HERO.get(idx, []))
        cands = sorted(fr["cands"], key=lambda c: (round(c["y"] / 12), c["x"]))
        for i, c in enumerate(cands, 1):
            f, (_, _, _) = extract(crop, c["x"], c["y"], c["r"])
            f["frame"] = idx
            f["i"] = i
            (pos if i in heroes else neg).append(f)
    cap.release()
    print(f"pos={len(pos)} neg={len(neg)}\n")
    print(f"{'feature':14s} {'pos med':>8s} {'p10':>7s} {'p90':>7s} "
          f"{'neg med':>8s} {'p10':>7s} {'p90':>7s} {'sep':>5s}")
    rows = []
    for f in FEATS:
        p = np.array([c[f] for c in pos], float)
        n = np.array([c[f] for c in neg], float)
        iqr = 0.5 * (np.subtract(*np.percentile(p, [75, 25]))
                     + np.subtract(*np.percentile(n, [75, 25])))
        sep = abs(np.median(p) - np.median(n)) / max(1e-6, iqr)
        rows.append((sep, f))
        print(f"{f:14s} {np.median(p):8.1f} {np.percentile(p,10):7.1f} "
              f"{np.percentile(p,90):7.1f} {np.median(n):8.1f} "
              f"{np.percentile(n,10):7.1f} {np.percentile(n,90):7.1f} {sep:5.2f}")
    print("\n按分离度：")
    for sep, f in sorted(rows, reverse=True):
        print(f"  {f:14s} {sep:.2f}")

    # 单特征最优阈值下的最佳 F1（看有没有能一步到位的特征）
    print("\n单特征最优 F1：")
    for f in FEATS:
        p = np.array([c[f] for c in pos], float)
        n = np.array([c[f] for c in neg], float)
        allv = np.concatenate([p, n])
        lab = np.concatenate([np.ones(p.size), np.zeros(n.size)])
        best = (0, 0, 0)
        for th in np.unique(np.percentile(allv, np.linspace(2, 98, 60))):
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
        print(f"  {f:14s} F1={best[0]:.3f} P={best[1]:.3f} R={best[2]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
