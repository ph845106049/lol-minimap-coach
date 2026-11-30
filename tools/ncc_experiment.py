"""模板互相关实验：英雄头像是“唯一的图案”，塔徽章/爪印/装饰不是。

核心假设：
    同一局里只有 10 个英雄，它们的头像在整段录像里反复出现几百次，
    图案本身（人脸、发色、服饰）几乎不变。用 NCC 匹配头像内圆，
    匹配度应该能到 0.8+；而塔徽章/爪印/装饰与任何头像模板都不像。

评估方式：**留一帧交叉验证**（用另外 4 帧的样本建模板，测这一帧），
避免“自己和自己的模板匹配得 1.0”这种自欺欺人。

用法：
    python tools/ncc_experiment.py --cand out/lab/a/cands.json --labels data/real/lab_a.json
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
from lolcoach.ringfeat import refine                 # noqa: E402

T = 24          # 模板边长
INNER = 0.72    # 内圆半径 / 描边半径


def disc(gray: np.ndarray, cx: float, cy: float, r: float, n: int = T) -> np.ndarray:
    """取以 (cx,cy) 为心、半径 r 的圆盘，resize 成 n×n（保留圆外的像素也一起缩）。"""
    pad = int(np.ceil(r)) + 1
    x0, y0 = int(round(cx)) - pad, int(round(cy)) - pad
    s = 2 * pad + 1
    buf = np.zeros((s, s), np.float32)
    H, W = gray.shape[:2]
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(W, x0 + s), min(H, y0 + s)
    if sx1 > sx0 and sy1 > sy0:
        buf[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = gray[sy0:sy1, sx0:sx1]
    return cv2.resize(buf, (n, n), interpolation=cv2.INTER_AREA)


def znorm(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32).ravel()
    a = a - a.mean()
    s = a.std()
    return a / s if s > 1e-6 else a


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(znorm(a), znorm(b)) / a.size)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default="out/lab/a/cands.json")
    ap.add_argument("--labels", default="data/real/lab_a.json")
    ap.add_argument("--thr", type=float, default=0.62)
    ap.add_argument("--topk", type=int, default=1, help="取前 k 个模板的均值")
    args = ap.parse_args(argv)

    d = json.loads((ROOT / args.cand).read_text(encoding="utf-8"))
    labels = json.loads((ROOT / args.labels).read_text(encoding="utf-8"))
    src = Path(d["source"])
    if not src.is_absolute():
        src = ROOT / src
    cap = cv2.VideoCapture(str(src))

    samples = []      # {frame, i, hero, vec}
    for fr in d["frames"]:
        idx = fr["frame"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        crop = ROI.from_dict(fr["roi"]).crop(frame)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        heroes = set(labels.get(str(idx), []))
        for c in fr["cands"]:
            nx, ny, nr, _ = refine(gray, float(c["x"]), float(c["y"]), float(c["r"]))
            v = disc(gray, nx, ny, nr * INNER)
            samples.append({"frame": idx, "i": c["i"], "hero": c["i"] in heroes,
                            "vec": v, "x": nx, "y": ny, "r": nr})
    cap.release()

    frames = sorted({s["frame"] for s in samples})
    print(f"samples={len(samples)} frames={frames}")

    # ---- 留一帧
    for thr in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        tp = fp = fn = 0
        for test_f in frames:
            tmpl = [s["vec"] for s in samples if s["hero"] and s["frame"] != test_f]
            if not tmpl:
                continue
            Ta = np.stack([znorm(t) for t in tmpl])          # (K, D)
            for s in samples:
                if s["frame"] != test_f:
                    continue
                v = znorm(s["vec"])
                sc = (Ta @ v) / v.size
                top = np.sort(sc)[-args.topk:].mean() if args.topk > 1 else float(sc.max())
                pred = 1 if top >= thr else 0
                if s["hero"] and pred:
                    tp += 1
                elif s["hero"] and not pred:
                    fn += 1
                elif pred:
                    fp += 1
        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        f1 = 2 * pr * rc / max(1e-9, pr + rc)
        print(f"  thr={thr:.2f} top{args.topk}  TP={tp:3d} FP={fp:3d} FN={fn:3d}  "
              f"P={pr:.3f} R={rc:.3f} F1={f1:.3f}")

    # ---- 分数分布
    print("\n留一帧的 hero_score 分布：")
    hs, ns = [], []
    for test_f in frames:
        tmpl = [s["vec"] for s in samples if s["hero"] and s["frame"] != test_f]
        Ta = np.stack([znorm(t) for t in tmpl])
        for s in samples:
            if s["frame"] != test_f:
                continue
            v = znorm(s["vec"])
            sc = float(((Ta @ v) / v.size).max())
            (hs if s["hero"] else ns).append(sc)
    for name, arr in (("hero", hs), ("non ", ns)):
        a = np.array(arr)
        print(f"  {name} n={a.size:3d}  p5={np.percentile(a,5):.3f} "
              f"med={np.median(a):.3f} p95={np.percentile(a,95):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
