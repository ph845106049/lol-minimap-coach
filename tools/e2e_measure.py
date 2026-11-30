"""端到端可核验评估：跑真实流水线，导出「编号检测 + 未覆盖动态区域」核对图。

为什么需要这个工具
------------------
候选级 CV 只回答“提出来的候选对不对”，不回答“画面里的英雄有没有被提出”。
要给出可核验的端到端 P/R/F1，必须逐帧人工核对。为了让核对不用“从头数英雄”，
除了给检测画编号绿圈，还会把**被判别器/时序闸门拒掉的候选**画成橙色方框
（x1..xk）——漏检九成发生在这里，所以要能直接看见它。核对者只需回答：
    1) 哪些绿圈不是英雄（FP）
    2) 哪些橙框其实是个英雄（FN）

用法
----
导出核对图：
    python tools/e2e_measure.py --source data/real/clip_a.mp4 --start 13 \
        --frames 2600 --every 120 --out out/measure_a

评分（把人工判定写进 verdicts.json：{"613": {"fp": [2], "fn": 1}, ...}）：
    python tools/e2e_measure.py --score out/measure_a --verdicts out/measure_a/verdicts.json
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

from lolcoach.capture import ROILocator                  # noqa: E402
from lolcoach.config import load_config                   # noqa: E402
from lolcoach.detector import build_detector              # noqa: E402


def run_export(args) -> int:
    cfg = load_config(None)
    cfg["detector"]["backend"] = "bg"
    loc = ROILocator(cfg, every=int(cfg["roi"]["relocate_every"]),
                     min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    det = build_detector(cfg)

    outd = ROOT / args.out
    outd.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(ROOT / args.source))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    i0 = int(args.start * fps)
    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)

    idx = i0 - 1
    n = 0
    recs = []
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
            continue
        dets = det.detect(crop, keep_masks=True)
        if (idx - i0) % args.every:
            continue
        r_typ = float(det.r_typ)   # 已是绝对半径（r_typ_rel * S）
        mask = (det.last_masks or {}).get("diff")
        marks = [{"j": j, "x": round(rj["x"], 1), "y": round(rj["y"], 1),
                  "sc": round(rj["sc"], 3), "why": rj["why"]}
                 for j, rj in enumerate(getattr(det, "last_rejected", []), 1)]

        z = args.zoom
        vis = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        for k, d in enumerate(dets, 1):
            c = (int(d.x * z), int(d.y * z))
            rr = int(round(max(d.r, r_typ) * z))
            cv2.circle(vis, c, rr, (0, 220, 0), 2, cv2.LINE_AA)
            cv2.putText(vis, str(k), (c[0] - rr - 2, c[1] - rr - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(vis, str(k), (c[0] - rr - 2, c[1] - rr - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
        for j, mk in enumerate(marks, 1):
            c = (int(mk["x"] * z), int(mk["y"] * z))
            rr = int(round(r_typ * z))
            cv2.rectangle(vis, (c[0] - 20, c[1] - 20), (c[0] + 20, c[1] + 20),
                          (0, 140, 255), 1, cv2.LINE_AA)
            cv2.putText(vis, f"x{j}", (c[0] - 20, c[1] - 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(vis, f"x{j}", (c[0] - 20, c[1] - 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 140, 255), 2, cv2.LINE_AA)
        cv2.putText(vis, f"f{idx} n={len(dets)}", (8, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, f"f{idx} n={len(dets)}", (8, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(outd / f"m_{idx:06d}.png"), vis)

        recs.append({"frame": idx,
                     "dets": [{"i": k, "x": round(d.x, 1), "y": round(d.y, 1),
                               "r": round(d.r, 1), "conf": round(d.conf, 3),
                               "team": d.team} for k, d in enumerate(dets, 1)],
                     "marks": marks})
    cap.release()

    (outd / "dets.json").write_text(json.dumps(recs, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    tpl = {str(r["frame"]): {"fp": [], "fn": 0} for r in recs}
    vp = outd / "verdicts.json"
    if not vp.exists():
        vp.write_text(json.dumps(tpl, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"导出 {len(recs)} 帧核对图 -> {outd}")
    print(f"判定模板 -> {vp}")
    print(f"统计: {det.stats}")
    return 0


def score(outd: Path, verdicts_path: Path) -> int:
    recs = json.loads((outd / "dets.json").read_text(encoding="utf-8"))
    ver = json.loads(Path(verdicts_path).read_text(encoding="utf-8"))
    tp = fp = fn = 0
    rows = []
    for r in recs:
        k = str(r["frame"])
        if k not in ver:
            continue
        v = ver[k]
        n = len(r["dets"])
        nfp = len(v.get("fp", []))
        nfn = int(v.get("fn", 0))
        tp += n - nfp
        fp += nfp
        fn += nfn
        rows.append((r["frame"], n, n - nfp, nfp, nfn))
    if not rows:
        raise SystemExit("verdicts 与 dets 没有交集")
    P = tp / max(1, tp + fp)
    R = tp / max(1, tp + fn)
    F1 = 2 * P * R / max(1e-9, P + R)
    print(f"{'frame':>7} {'det':>4} {'TP':>4} {'FP':>4} {'FN':>4}  {'P':>6} {'R':>6}")
    for f, n, t, p_, f_ in rows:
        print(f"{f:>7} {n:>4} {t:>4} {p_:>4} {f_:>4}  "
              f"{t/max(1,t+p_):>6.3f} {t/max(1,t+f_):>6.3f}")
    print("-" * 46)
    print(f"帧数={len(rows)}  TP={tp} FP={fp} FN={fn}")
    print(f"Precision={P:.4f}  Recall={R:.4f}  F1={F1:.4f}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/real/clip_a.mp4")
    ap.add_argument("--start", type=float, default=13.0)
    ap.add_argument("--frames", type=int, default=2600)
    ap.add_argument("--every", type=int, default=120)
    ap.add_argument("--zoom", type=float, default=3.5)
    ap.add_argument("--out", default="out/measure_a")
    ap.add_argument("--score", default="")
    ap.add_argument("--verdicts", default="")
    args = ap.parse_args(argv)
    if args.score:
        return score(ROOT / args.score if not Path(args.score).is_absolute()
                     else Path(args.score), Path(args.verdicts))
    return run_export(args)


if __name__ == "__main__":
    raise SystemExit(main())
