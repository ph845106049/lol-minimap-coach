"""端到端评估：跑真实流水线（ROILocator + bg 检测器），导出叠加图供人工核对。

为什么不用候选级指标：候选级只回答“提出来的候选对不对”，不回答
“画面里的英雄有没有被提出”。召回率必须靠整帧核对。

用法：
    python tools/eval_e2e.py --source data/real/clip_a.mp4 --start 13 \
        --frames 2600 --show 700,900,1100 --out out/e2e_a
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lolcoach.capture import ROILocator                  # noqa: E402
from lolcoach.config import load_config                   # noqa: E402
from lolcoach.detector import build_detector              # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=13.0)
    ap.add_argument("--frames", type=int, default=2600)
    ap.add_argument("--show", default="")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", default="out/e2e_a")
    ap.add_argument("--zoom", type=float, default=4.0)
    ap.add_argument("--force-after", type=int, default=0)
    ap.add_argument("--slow-alpha", type=float, default=-1.0)
    ap.add_argument("--score-min", type=float, default=-1.0)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--sample-every", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = load_config(None)
    cfg["detector"]["backend"] = "bg"
    bgc = cfg["detector"]["bg"]
    if args.force_after:
        bgc["force_after"] = args.force_after
    if args.slow_alpha >= 0:
        bgc["slow_alpha"] = args.slow_alpha
    if args.score_min >= 0:
        bgc["score_min"] = args.score_min
    if args.warmup:
        bgc["warmup_frames"] = args.warmup
    if args.sample_every:
        bgc["sample_every"] = args.sample_every
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    det = build_detector(cfg)

    show = {int(v) for v in args.show.split(",") if v.strip()}
    outd = ROOT / args.out
    outd.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(ROOT / args.source))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    i0 = int(args.start * fps)
    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)

    idx = i0 - 1
    n = 0
    t_det, cnt = 0.0, 0
    per_frame = []
    warm_done = None
    while n < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        n += 1
        roi = loc.update(frame, idx)
        crop = roi.crop(frame)
        if det.bg is None:
            det.feed(crop)
            if det.bg is not None:
                warm_done = idx
                print(f"[bg] 自校准完成于 f{idx}（{det.stats['bg_frames']} 帧样本）")
            continue
        if args.stride > 1 and (idx - i0) % args.stride:
            continue
        t0 = time.perf_counter()
        dets = det.detect(crop, keep_masks=True)
        t_det += (time.perf_counter() - t0) * 1000.0
        cnt += 1
        per_frame.append((idx, len(dets)))
        if idx in show:
            vis = cv2.resize(crop, None, fx=args.zoom, fy=args.zoom,
                             interpolation=cv2.INTER_NEAREST)
            for d in dets:
                c = (int(d.x * args.zoom), int(d.y * args.zoom))
                rr = int(round(d.r * args.zoom))
                col = (255, 120, 0) if d.team == "ally" else (0, 0, 255)
                if d.team == "unknown":
                    col = (0, 255, 255)
                cv2.circle(vis, c, rr, col, 1, cv2.LINE_AA)
                cv2.putText(vis, f"{d.conf:.2f}", (c[0] - rr, c[1] - rr - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(vis, f"{d.conf:.2f}", (c[0] - rr, c[1] - rr - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(vis, f"f{idx} n={len(dets)}", (6, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, f"f{idx} n={len(dets)}", (6, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.imwrite(str(outd / f"e2e_f{idx:06d}.png"), vis)
    cap.release()

    print(f"\n检测帧数={cnt}  平均检测耗时={t_det / max(1, cnt):.2f} ms/帧")
    if per_frame:
        c = np.array([v for _f, v in per_frame])
        print(f"每帧检测数：mean={c.mean():.2f} p50={np.percentile(c,50):.0f} "
              f"p90={np.percentile(c,90):.0f} max={c.max()} "
              f"零检测帧={int((c==0).sum())}/{len(c)}  "
              f"≤3检测帧={int((c<=3).sum())}/{len(c)}  "
              f"≥10检测帧={int((c>=10).sum())}/{len(c)}")
    print("stats:", det.stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
