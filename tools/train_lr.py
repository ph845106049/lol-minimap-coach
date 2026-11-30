"""在人工核对的候选集上训练线性判别器（判断“这个候选是不是英雄图标”）。

样本只有 200 出头，且正负 191:27 高度不均衡，用 CNN 一定会过拟合。
这类“白色计时数字 / 菱形装饰 / 炮塔徽章 vs 英雄头像”的区分，本质上是
几组外观统计量的线性组合（白像素比例、饱和度、色相数、连通块尺寸），
所以用带 L2 的 logistic 回归，按帧分组交叉验证。

用法：
    python tools/train_lr.py --cands out/cands_a/cands.npz \
        --labels data/real/lab_cands_a.json --out out/lr_a.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def fit_lr(X, y, l2: float = 1e-2, iters: int = 3000, lr: float = 0.25,
           pos_weight: float = 1.0):
    n, d = X.shape
    w = np.zeros(d, np.float64)
    b = 0.0
    sw = np.where(y > 0.5, pos_weight, 1.0)
    for _ in range(iters):
        z = X @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        g = (p - y) * sw
        gw = X.T @ g / n + l2 * w
        gb = g.mean()
        w -= lr * gw
        b -= lr * gb
    return w, b


def predict(X, w, b):
    return 1.0 / (1.0 + np.exp(-np.clip(X @ w + b, -30, 30)))


def prf(y, p, thr):
    pred = p >= thr
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    P = tp / max(1, tp + fp)
    R = tp / max(1, tp + fn)
    return tp, fp, fn, P, R, 2 * P * R / max(1e-9, P + R)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", default="out/cands_a/cands.npz",
                    help="可逗号分隔多个 npz")
    ap.add_argument("--labels", default="data/real/lab_cands_a.json",
                    help="与 --cands 一一对应，逗号分隔")
    ap.add_argument("--out", default="out/lr.json")
    ap.add_argument("--l2", type=float, default=1e-2)
    args = ap.parse_args(argv)

    Xs_all, y_all, fr_all, feats = [], [], [], None
    tag = 0
    for cp, lp in zip(args.cands.split(","), args.labels.split(",")):
        d = np.load(ROOT / cp, allow_pickle=True)
        Xc = d["X"].astype(np.float64)
        feats = json.loads(str(d["features"]))
        meta = json.loads(str(d["meta"]))
        lab = json.loads((ROOT / lp).read_text(encoding="utf-8"))
        yc = np.zeros(len(Xc))
        yc[lab["pos"]] = 1.0
        # 两个 clip 的帧号会重号，加偏移保证“按帧分组”不会把它们并到一起
        frc = np.array([m["frame"] + tag * 100000 for m in meta])
        tag += 1
        Xs_all.append(Xc)
        y_all.append(yc)
        fr_all.append(frc)
    X = np.concatenate(Xs_all)
    y = np.concatenate(y_all)
    frames = np.concatenate(fr_all)
    print(f"samples={len(y)} pos={int(y.sum())} neg={int((1-y).sum())} "
          f"frames={len(set(frames))}")

    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    pw = float((1 - y).sum() / max(1.0, y.sum()))

    uf = sorted(set(frames.tolist()))
    rng = np.random.RandomState(0)
    rng.shuffle(uf)
    folds = np.array_split(np.array(uf), 5)
    print("\n按帧分组 5 折交叉验证（同一帧的候选只会出现在同一折，避免泄漏）：")
    oof = np.zeros(len(y))
    for i, te_f in enumerate(folds):
        te = np.isin(frames, te_f)
        tr = ~te
        w, b = fit_lr(Xs[tr], y[tr], l2=args.l2, pos_weight=pw)
        oof[te] = predict(Xs[te], w, b)
        best = max(((prf(y[te], oof[te], t), t) for t in np.arange(0.05, 0.96, 0.01)),
                   key=lambda z: z[0][5])
        tp, fp, fn, P, R, F1 = best[0]
        print(f"  fold{i}: n={te.sum():3d} TP={tp:3d} FP={fp:2d} FN={fn:3d} "
              f"P={P:.3f} R={R:.3f} F1={F1:.3f} (thr={best[1]:.2f})")

    print("\n合并 OOF：")
    for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        tp, fp, fn, P, R, F1 = prf(y, oof, t)
        print(f"  thr={t:.1f}  TP={tp:3d} FP={fp:2d} FN={fn:3d}  "
              f"P={P:.3f} R={R:.3f} F1={F1:.3f}")

    # 全量重训（部署用）
    w, b = fit_lr(Xs, y, l2=args.l2, pos_weight=pw)
    print("\n特征权重（标准化后，正=判为英雄）：")
    for name, wi in sorted(zip(feats, w), key=lambda z: -abs(z[1])):
        print(f"  {name:>12s} {wi:+.3f}")

    out = {"features": feats, "mean": mu.tolist(), "std": sd.tolist(),
           "w": w.tolist(), "b": float(b), "thr": 0.5,
           "n_pos": int(y.sum()), "n_neg": int((1 - y).sum())}
    (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    print("\nsaved ->", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
