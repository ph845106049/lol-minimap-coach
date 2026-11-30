"""候选特征分析：人工标了极少量样本，先看哪几个特征真有区分力。

标注来源：out/probe/t0.065/sheet_*.png 逐格目视分类（见 HERO 表）。
只做统计分析，不改产线代码。
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HERO = {
    390: [5, 13, 14, 15, 17, 18, 19, 23],
    450: [1, 4, 5, 11, 13, 14, 15, 16, 19, 20],
    510: [1, 2, 5, 6, 7, 11, 15, 16, 17, 19, 20, 22, 23, 32, 33],
    570: [1, 2, 3, 4, 15, 16, 17, 18, 19, 22, 31, 32, 35, 36],
    630: [1, 2, 3, 13, 16, 17, 20, 21, 30, 31, 32, 34],
}

FEATS = ["grad_in", "grad_rim", "grad_out", "std_in", "std_rim", "sat_in",
         "sat_rim", "val_in", "val_rim", "hue_bins", "flat_ratio",
         "mag_med_in", "d_val", "d_sat"]


def main() -> int:
    d = json.loads((ROOT / "out/probe/t0.065/cands.json").read_text(encoding="utf-8"))
    pos, neg = [], []
    for fr in d["frames"]:
        idx = fr["frame"]
        heroes = set(HERO.get(idx, []))
        # 序号在 probe 里按 (y/12, x) 排序后从 1 开始，且要剔除越界被跳过的
        cands = sorted(fr["cands"], key=lambda c: (round(c["y"] / 12), c["x"]))
        for i, c in enumerate(cands, 1):
            (pos if i in heroes else neg).append(c)
    print(f"pos={len(pos)} neg={len(neg)}\n")
    print(f"{'feature':12s} {'pos med':>9s} {'pos p10':>8s} {'pos p90':>8s} "
          f"{'neg med':>9s} {'neg p10':>8s} {'neg p90':>8s}  {'sep':>5s}")
    rows = []
    for f in FEATS:
        p = np.array([c[f] for c in pos], float)
        n = np.array([c[f] for c in neg], float)
        # 分离度：|中位差| / 合并四分位距
        iqr = 0.5 * (np.subtract(*np.percentile(p, [75, 25]))
                     + np.subtract(*np.percentile(n, [75, 25])))
        sep = abs(np.median(p) - np.median(n)) / max(1e-6, iqr)
        rows.append((sep, f))
        print(f"{f:12s} {np.median(p):9.1f} {np.percentile(p,10):8.1f} "
              f"{np.percentile(p,90):8.1f} {np.median(n):9.1f} "
              f"{np.percentile(n,10):8.1f} {np.percentile(n,90):8.1f}  {sep:5.2f}")
    print("\n按分离度排序：")
    for sep, f in sorted(rows, reverse=True):
        print(f"  {f:12s} {sep:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
