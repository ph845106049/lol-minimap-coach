"""训练小 CNN 做「候选是不是英雄图标」的二分类，并在人工标注帧上验证。

训练数据：out/ds_a.npz（轨迹自动标注，见 tools/export_ds.py）
验证数据：data/real/lab_a.json 的 5 个人工标注帧（对应轨迹已在导出时排除）
         —— 这是唯一可信的指标，训练集上的数字只用来判断有没有学崩。

用法：
    python tools/train_cls.py --ds out/ds_a.npz --epochs 80
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lolcoach.capture import ROI                    # noqa: E402
from lolcoach.ringfeat import refine                # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
from label_sheet import hough                       # noqa: E402
from export_ds import crop_norm, SZ                  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)


class Net(nn.Module):
    def __init__(self, sz: int = SZ):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.MaxPool2d(2),                                            # 18
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                                            # 9
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                                            # 4
            nn.Dropout(0.15),
        )
        self.c = nn.Sequential(nn.Flatten(), nn.Linear(64 * 4 * 4, 64), nn.ReLU(),
                               nn.Dropout(0.25), nn.Linear(64, 1))

    def forward(self, x):
        return self.c(self.f(x)).squeeze(1)


def aug(batch: torch.Tensor) -> torch.Tensor:
    """随机平移 1-2px + 亮度/对比度/色偏，模拟小地图缩放与压缩噪声。"""
    b = batch.clone()
    n = b.shape[0]
    for k in range(n):
        dx = int(np.random.randint(-2, 3))
        dy = int(np.random.randint(-2, 3))
        if dx or dy:
            b[k] = torch.roll(torch.roll(b[k], dy, dims=1), dx, dims=2)
        g = 0.85 + 0.30 * float(np.random.rand())
        o = -0.08 + 0.16 * float(np.random.rand())
        b[k] = (b[k] * g + o).clamp(0, 1)
    return b


def to_tensor(X: np.ndarray) -> torch.Tensor:
    # BGR uint8 -> RGB float 0..1
    t = torch.from_numpy(X[..., ::-1].copy()).float().permute(0, 3, 1, 2) / 255.0
    return t


def train(X, y, epochs: int, lr: float = 1.5e-3):
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    # 正负不平衡（约 3:1）用 pos_weight 平衡
    pw = torch.tensor([max(1.0, (y == 0).sum() / max(1, (y == 1).sum()))])
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    xt = to_tensor(X)
    yt = torch.from_numpy(y.astype(np.float32))
    n = len(yt)
    idx = np.arange(n)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        np.random.shuffle(idx)
        net.train()
        tot = 0.0
        for s in range(0, n, 64):
            sel = idx[s:s + 64]
            xb = aug(xt[sel])
            yb = yt[sel]
            opt.zero_grad()
            out = net(xb)
            loss = lossf(out, yb)
            loss.backward()
            opt.step()
            tot += float(loss) * len(sel)
        sched.step()
        if (ep + 1) % 20 == 0 or ep == 0:
            with torch.no_grad():
                net.eval()
                p = torch.sigmoid(net(xt)).numpy()
            acc = float(((p > 0.5) == (y > 0.5)).mean())
            print(f"  ep{ep+1:3d} loss={tot/n:.4f} acc={acc:.3f} lr={sched.get_last_lr()[0]:.4f}")
    return net


def predict(net, X) -> np.ndarray:
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(X), 256):
            out.append(torch.sigmoid(net(to_tensor(X[s:s + 256]))).numpy())
    return np.concatenate(out) if out else np.zeros(0)


def eval_labels(net, labels_path: Path, source: str, k: float = 0.065,
                start: float = 13.0):
    """在人工标注帧上跑完整候选 → 分类，给候选级 P/R。

    ROI 必须与导出数据集时**完全一致**：从 start 秒开始连续推进 locator，
    不能从目标帧前面几帧才开始预热，否则第一帧的框是错的（会把整帧判成背景）。
    """
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    frames = sorted(int(k_) for k_ in labels if k_.isdigit())
    cap = cv2.VideoCapture(str(ROOT / source))
    from lolcoach.capture import ROILocator
    from lolcoach.config import load_config
    cfg = load_config(None)
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    i0 = int(start * float(cap.get(cv2.CAP_PROP_FPS) or 30.0))
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
    out = {}
    idx = i0 - 1
    want = set(frames)
    last = max(frames)
    while idx < last:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx not in want:
            continue
        roi = loc.update(frame, idx)
        crop = roi.crop(frame)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        rows = sorted([(int(x), int(y), int(r)) for x, y, r in hough(crop, k)],
                      key=lambda c: (round(c[1] / 12), c[0]))
        patches, centers = [], []
        for (x, y, r) in rows:
            nx, ny, nr, _ = refine(gray, float(x), float(y), float(r), n_pos=3, n_rad=2)
            patches.append(crop_norm(crop, nx, ny, nr))
            centers.append((nx, ny, nr))
        p = predict(net, np.stack(patches)) if patches else np.zeros(0)
        out[idx] = {"rows": rows, "centers": centers, "p": p,
                    "heroes": set(labels.get(str(idx), []))}
    cap.release()
    return out


def report(out: dict, ths=(0.3, 0.5, 0.7, 0.8, 0.9, 0.95)):
    print("\n人工标注帧 · 候选级：")
    for th in ths:
        tp = fp = fn = 0
        for fr, d in out.items():
            for i, pi in enumerate(d["p"], 1):
                pred = pi >= th
                hero = i in d["heroes"]
                if pred and hero:
                    tp += 1
                elif pred and not hero:
                    fp += 1
                elif hero:
                    fn += 1
        pr = tp / max(1, tp + fp)
        rc = tp / max(1, tp + fn)
        f1 = 2 * pr * rc / max(1e-9, pr + rc)
        print(f"  th={th:.2f}  TP={tp:3d} FP={fp:3d} FN={fn:3d}  "
              f"P={pr:.3f} R={rc:.3f} F1={f1:.3f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="out/ds_a.npz")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--save", default="out/cls_a.pt")
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--labels", default="data/real/lab_a.json")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--start", type=float, default=13.0)
    args = ap.parse_args(argv)

    d = np.load(ROOT / args.ds, allow_pickle=True)
    X, y = d["X"], d["y"].astype(np.int64)
    print(f"train samples={len(y)} pos={int((y==1).sum())} neg={int((y==0).sum())}")
    net = train(X, y, args.epochs)
    torch.save(net.state_dict(), ROOT / args.save)
    print("saved ->", args.save)

    out = eval_labels(net, ROOT / args.labels, args.source, start=args.start)
    report(out)

    # 把每帧的分数打出来，便于看清还有多少硬骨头
    print("\n各帧分数（p>=0.5 的候选）：")
    for fr in sorted(out):
        d_ = out[fr]
        hi = [(i, round(float(p), 2)) for i, p in enumerate(d_["p"], 1) if p >= 0.5]
        print(f"  f{fr}: hero_label={sorted(d_['heroes'])}")
        print(f"          pred={hi}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
