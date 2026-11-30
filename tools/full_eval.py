"""完整检测流水线评估：候选 → 精修 → CNN → 静态剔除 → NMS → 叠加图 + 指标。

为什么加“静态剔除”
------------------
CNN 在 20px 的头像上仍然会把**圆形塔徽章**判成英雄——塔的内圈是闭合亮环，
外观上和头像确实只有“里面是人还是数字”的差别，分辨率不够时不可靠。
但塔有一个物理属性：**整段录像里位置不动**。英雄哪怕站桩，也不会在
同一个 6px 格子里待满整段。

判据不用绝对阈值（霍夫命中率本身只有 50-80%），改用**相对排名**：
统计每个格子被多少帧命中，覆盖率排在全体前 X% 的格子视为“静态位”。

用法：
    python tools/full_eval.py --weights out/cls_a.pt --start 13 --frames 2200 \
        --show 390,450,510,570,630 --out out/full_a
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from lolcoach.capture import ROILocator, VideoSource     # noqa: E402
from lolcoach.config import load_config                   # noqa: E402
from lolcoach.ringfeat import refine                      # noqa: E402
from label_sheet import hough                             # noqa: E402
from export_ds import crop_norm                           # noqa: E402
from train_cls import Net, predict                        # noqa: E402

CELL = 0.006          # 静态图的网格边长（归一化坐标）


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="out/cls_a.pt")
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=13.0)
    ap.add_argument("--frames", type=int, default=2200)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--k", type=float, default=0.065)
    ap.add_argument("--thr", type=float, default=0.6)
    ap.add_argument("--static-pct", type=float, default=0.0,
                    help="覆盖率高于此分位的格子判为静态位；0=不剔除")
    ap.add_argument("--static-max", type=float, default=0.34,
                    help="静态位覆盖率上限（超过就一定是静态，别剔英雄）")
    ap.add_argument("--nms", type=float, default=1.0)
    ap.add_argument("--show", default="", help="要导出叠加图的帧号")
    ap.add_argument("--labels", default="data/real/lab_a.json")
    ap.add_argument("--out", default="out/full_a")
    ap.add_argument("--cache", default="", help="候选缓存 npz，重跑时直接复用")
    ap.add_argument("--persist", type=float, default=1.4, help="时序一致性半径系数")
    ap.add_argument("--persist-need", type=int, default=1, help="前后各 1 帧里需几帧命中")
    args = ap.parse_args(argv)

    cache = ROOT / args.cache if args.cache else None
    if cache is not None and cache.is_file():
        d = np.load(cache, allow_pickle=True)
        frames = json.loads(str(d["frames"]))
        cover = d["cover"]
        print(f"[cache] frames={len(frames)}")
        return _finish(args, frames, cover, cache_ok=True)
    net = Net()
    net.load_state_dict(torch.load(ROOT / args.weights, map_location="cpu"))
    cfg = load_config(None)
    src = VideoSource(str(ROOT / args.source))
    if args.start > 0:
        src.cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    i0 = int(args.start * src.fps)
    idx = i0 - 1
    n = 0
    G = int(round(1.0 / CELL))
    cover = np.zeros((G + 1, G + 1), np.int32)
    frames = []
    show = {int(v) for v in args.show.split(",") if v.strip()}
    shown = {}
    while n < args.frames:
        frame, _ = src.read()
        if frame is None:
            break
        idx += 1
        n += 1
        if (idx - i0) % args.every:
            continue
        roi = loc.update(frame, idx)
        crop = roi.crop(frame)
        S = min(crop.shape[:2])
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        rows = sorted([(int(x), int(y), int(r)) for x, y, r in hough(crop, args.k)],
                      key=lambda c: (round(c[1] / 12), c[0]))
        if not rows:
            continue
        pats, ctrs = [], []
        for (x, y, r) in rows:
            nx, ny, nr, _ = refine(gray, float(x), float(y), float(r), n_pos=3, n_rad=2)
            pats.append(crop_norm(crop, nx, ny, nr))
            ctrs.append((nx, ny, nr))
        p = predict(net, np.stack(pats))
        cells = {(min(G, max(0, int(nx / S * G))), min(G, max(0, int(ny / S * G))))
                 for (nx, ny, _r) in ctrs}
        for (gi, gj) in cells:
            cover[gi, gj] += 1
        frames.append({"frame": idx, "S": S, "roi": roi.to_dict(),
                       "ctrs": [(float(nx), float(ny), float(nr)) for (nx, ny, nr) in ctrs],
                       "p": [float(v) for v in p]})
        if idx in show:
            shown[idx] = (crop.copy(), [tuple(c) for c in ctrs], p.copy())
    src.release()
    if cache is not None:
        np.savez_compressed(cache, frames=json.dumps(frames), cover=cover)
        print("[cache] saved ->", cache)
    return _finish(args, frames, cover, cache_ok=False)


def _finish(args, frames, cover, cache_ok=False):
    G = int(round(1.0 / CELL))
    nfr = max(1, len(frames))
    # 用**最大值滤波**而不是高斯：高斯会把峰值摊薄到 1/5，静态位就查不出来了
    k = np.ones((5, 5), np.uint8)
    coverf = cv2.dilate(cover.astype(np.float32), k) / nfr
    print(f"frames={len(frames)}  cover p50={np.percentile(coverf,50):.3f} "
          f"p90={np.percentile(coverf,90):.3f} max={coverf.max():.3f}")

    def staticness(nx, ny, S):
        gi = min(G, max(0, int(nx / S * G)))
        gj = min(G, max(0, int(ny / S * G)))
        i0_, i1_ = max(0, gi - 2), min(G + 1, gi + 3)
        j0_, j1_ = max(0, gj - 2), min(G + 1, gj + 3)
        return float(coverf[i0_:i1_, j0_:j1_].max())

    # ---- 静态位阈值：按全体候选的静态度分位取
    allst = np.array([staticness(nx, ny, fr["S"]) for fr in frames
                      for (nx, ny, _r) in fr["ctrs"]])
    # 覆盖率分布非常偏（大量候选在空地，静态度都是 0），按分位设阈值会退化成 0，
    # 所以这里用**绝对阈值**：覆盖率超过它才认为是静态位。
    th_static = args.static_max if args.static_pct > 0 else 9.9
    print("staticness p50=%.3f p90=%.3f p99=%.3f max=%.3f"
          % (np.percentile(allst, 50), np.percentile(allst, 90),
             np.percentile(allst, 99), allst.max()))
    print(f"static threshold={th_static:.3f}")

    # ---- 逐帧出检测
    labels = {}
    lp = ROOT / args.labels
    if lp.is_file():
        labels = json.loads(lp.read_text(encoding="utf-8"))
    # 阶段 A：逐帧 NMS
    for fr in frames:
        S = fr["S"]
        dets = []
        for (nx, ny, nr), pi in zip(fr["ctrs"], fr["p"]):
            if pi < args.thr:
                continue
            dets.append([float(pi), nx, ny, nr, staticness(nx, ny, S)])
        dets.sort(key=lambda d: -d[0])
        kept = []
        for d in dets:
            if any(np.hypot(d[1] - k[1], d[2] - k[2]) < args.nms * max(d[3], k[3])
                   for k in kept):
                continue
            kept.append(d)
        fr["kept"] = kept

    # 阶段 B：时序一致性——真英雄会连续多帧出现在同一处，偶发误报不会。
    # 用前后各 1 个采样帧做双向确认（漏 1 帧不影响）。
    for j, fr in enumerate(frames):
        prevs = frames[max(0, j - 1):j]
        nexts = frames[j + 1:j + 2]
        final = []
        for d in fr["kept"]:
            hit = 0
            for grp in (prevs, nexts):
                for g in grp:
                    if any(np.hypot(d[1] - k[1], d[2] - k[2])
                           < args.persist * max(d[3], k[3]) for k in g["kept"]):
                        hit += 1
                        break
            if hit >= args.persist_need and d[4] < th_static:
                final.append(d)
        fr["final"] = final

    tp = fp = fn = 0
    for fr in frames:

        if str(fr["frame"]) in labels:
            heroes = set(labels[str(fr["frame"])])
            # 用候选编号近似真值中心
            raw = [fr["ctrs"][i - 1] for i in heroes if 0 < i <= len(fr["ctrs"])]
            # 同一英雄常被 2-3 个候选同时命中，GT 必须先合并再匹配，
            # 否则 NMS 合并后的一个检测会被记成“漏了 2 个”。
            gt = []
            for (gx, gy, gr) in raw:
                if any(np.hypot(gx - ax, gy - ay) < 1.0 * max(gr, ar)
                       for (ax, ay, ar) in gt):
                    continue
                gt.append((gx, gy, gr))
            used = set()
            for d in final:
                hit = -1
                for j, (gx, gy, gr) in enumerate(gt):
                    if j in used:
                        continue
                    if np.hypot(d[1] - gx, d[2] - gy) < 1.6 * gr:
                        hit = j
                        break
                if hit >= 0:
                    used.add(hit)
                    tp += 1
                else:
                    fp += 1
            fn += len(gt) - len(used)

    pr = tp / max(1, tp + fp)
    rc = tp / max(1, tp + fn)
    f1 = 2 * pr * rc / max(1e-9, pr + rc)
    print(f"\n目标级（NMS 后）TP={tp} FP={fp} FN={fn}  "
          f"P={pr:.3f} R={rc:.3f} F1={f1:.3f}")

    # ---- 叠加图
    outp = ROOT / args.out
    outp.mkdir(parents=True, exist_ok=True)
    show = [int(v) for v in args.show.split(",") if v.strip()]
    if show:
        byf = {f["frame"]: f for f in frames}
        cap = cv2.VideoCapture(str(ROOT / args.source))
        z = 4.0
        for fidx in show:
            fr = byf.get(fidx)
            if fr is None:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok:
                continue
            from lolcoach.capture import ROI
            crop = ROI.from_dict(fr["roi"]).crop(frame)
            vis = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
            for d in fr["final"]:
                cc = (int(d[1] * z), int(d[2] * z))
                cv2.circle(vis, cc, int(d[3] * z), (0, 255, 0), 2, cv2.LINE_AA)
                cv2.putText(vis, f"{d[0]:.2f}", (cc[0] - 12, cc[1] - int(d[3] * z) - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(vis, f"{d[0]:.2f}", (cc[0] - 12, cc[1] - int(d[3] * z) - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
            for d in fr["kept"]:
                if d[4] < th_static:
                    continue
                cc = (int(d[1] * z), int(d[2] * z))
                r = int(d[3] * z)
                cv2.line(vis, (cc[0] - r, cc[1] - r), (cc[0] + r, cc[1] + r), (0, 0, 255), 2)
                cv2.line(vis, (cc[0] - r, cc[1] + r), (cc[0] + r, cc[1] - r), (0, 0, 255), 2)
            cv2.imwrite(str(outp / f"final_f{fidx:06d}.png"), vis)
        cap.release()
    print("图 ->", outp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
