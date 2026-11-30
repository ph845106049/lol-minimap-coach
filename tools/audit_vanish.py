"""第四阶段：消失事件自动审计（可复现的客观口径）。

人工逐张看图有两个盲区：单帧无法区分「刚消失」与「本来就误检在空地」，
而单帧检测抖动又会被误当成判定依据。这里改用**独立于 bg 后端**的 ``ring``
检测器，在三个**时间带**内多次采样：

- ``last``  最后可见时刻附近 ``[-200ms, +100ms]``：英雄应在，圈处若整带
  都没有敌方图标 → 该事件落在空地上（误检）
- ``after`` 判定之后 ``[t, t+270ms]``：英雄应已不在，若整带仍有图标 →
  检测闪断（英雄其实还在视野里，属误报）
- ``prev``  最后可见之前 ``[-670ms, -470ms]``：辅助证据，说明图标此前是
  否稳定存在

判定（仅对 ``enemy`` 的 ``vanish``）：

===================  ==========================================
verdict              含义
===================  ==========================================
``tp``               last 带有图标、after 带无 → 真消失
``fp_flicker``       last 与 after 都有 → 闪断误报
``fp_empty``         两带都无图标 → 空地/结构误检
``unclear``          last 无、after 有 → 时间对齐问题，单列不计分
===================  ==========================================

ring 与 bg 是两套独立算法（颜色环 vs 背景建模），用前者复核后者不构成
自我印证。逐条结果写入 ``audit.json``，附三带命中帧数以便复核。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.capture import resolve_roi            # noqa: E402
from lolcoach.config import load_config             # noqa: E402
from lolcoach.detector import build_detector        # noqa: E402

# 三个时间带的相对偏移（毫秒）与采样帧数
BANDS = {
    "prev":  (-670.0, 200.0, 6),
    "last":  (-200.0, 100.0, 9),
    "after": (0.0, 270.0, 8),
}


def _nearest(dets: List, px: float, py: float, ix: float, iy: float,
             tol: float):
    best = None
    for d in dets:
        if d.team != "enemy":
            continue
        dist = float(np.hypot(d.x + ix - px, d.y + iy - py))
        if dist <= tol and (best is None or dist < best[0]):
            best = (dist, d)
    return best


def _band_hits(cap, det, cfg, f_last: int, gap_ms: float, key: str,
               px: float, py: float, ref_roi, fps: float) -> Tuple[int, int]:
    """在指定时间带内采样，返回 (采样帧数, 命中帧数)。"""
    t0, dur, n = BANDS[key]
    # after 带的起点要跟判定时刻挂钩：判定帧 = last + gap
    if key == "after":
        t0 = gap_ms
    hits = 0
    tried = 0
    for i in range(n):
        off_ms = t0 + dur * (i / max(1, n - 1))
        fi = max(0, f_last + int(round(off_ms / 1000.0 * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            continue
        tried += 1
        r = resolve_roi(fr, cfg, None, None)
        crop = r.crop(fr)
        tol = 1.6 * max(6.0, ref_roi.w * 0.030)
        if _nearest(det.detect(crop), px, py,
                    r.x - ref_roi.x, r.y - ref_roi.y, tol) is not None:
            hits += 1
    return tried, hits


def audit(events_json: Path, source: str, out_dir: Path, limit: int = 0) -> dict:
    rep = json.loads(events_json.read_text(encoding="utf-8"))
    evs = [e for e in rep["events"]
           if e["type"] == "vanish" and e["team"] == "enemy"]
    if limit:
        evs = evs[:limit]
    cfg = load_config(None)
    cfg["detector"]["backend"] = "ring"
    det = build_detector(cfg)
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = {"tp": 0, "fp_empty": 0, "fp_flicker": 0, "unclear": 0}
    rows: List[dict] = []
    skipped = 0
    for e in evs:
        last_ms = float(e.get("last_seen_t_ms") or e["t_ms"])
        gap = float(e.get("age_since_last_seen_ms") or 700.0)
        f_last = int(round(last_ms / 1000.0 * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_last)
        ok, fr = cap.read()
        if not ok:
            skipped += 1
            continue
        roi = resolve_roi(fr, cfg, None, None)
        px, py = float(e["x"]), float(e["y"])
        band = {}
        for key in ("prev", "last", "after"):
            band[key] = _band_hits(cap, det, cfg, f_last, gap, key,
                                   px, py, roi, fps)
        nb = {k: v[1] for k, v in band.items()}
        if nb["last"] > 0 and nb["after"] == 0:
            verdict = "tp"
        elif nb["last"] > 0 and nb["after"] > 0:
            verdict = "fp_flicker"
        elif nb["last"] == 0 and nb["after"] == 0:
            verdict = "fp_empty"
        else:
            verdict = "unclear"
        counts[verdict] += 1
        rows.append({"event_id": e["event_id"], "slot_id": e["slot_id"],
                     "t_ms": e["t_ms"], "last_seen_t_ms": last_ms,
                     "zone": e["zone"],
                     "confidence": round(float(e["confidence"]), 3),
                     "visible_frames": e["visible_frames"],
                     "verdict": verdict,
                     "hit_prev": nb["prev"], "hit_last": nb["last"],
                     "hit_after": nb["after"],
                     "samp_last": band["last"][0], "samp_after": band["after"][0]})
    cap.release()
    return {"counts": counts, "rows": rows, "skipped": skipped,
            "events_json": str(events_json), "source": source}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="每段: 名称=事件JSON=源视频")
    ap.add_argument("--out", default="out/stage4/audit")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    total = {"tp": 0, "fp_empty": 0, "fp_flicker": 0, "unclear": 0}
    per: dict = {}
    print(f"{'video':10s} {'vanish':>7s} {'tp':>5s} {'empty':>6s} "
          f"{'flicker':>8s} {'unclear':>8s} {'precision':>10s}")
    for spec in args.runs:
        name, ej, src = spec.split("=")
        r = audit(Path(ej), src, root / name, limit=args.limit)
        (root / name / "audit.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        c = r["counts"]
        for k in total:
            total[k] += c[k]
        n = sum(c.values())
        prec = c["tp"] / max(1, c["tp"] + c["fp_empty"] + c["fp_flicker"])
        per[name] = {**c, "n": n, "precision": round(prec, 4),
                     "skipped": r["skipped"]}
        print(f"{name:10s} {n:7d} {c['tp']:5d} {c['fp_empty']:6d} "
              f"{c['fp_flicker']:8d} {c['unclear']:8d} {prec:10.1%}")
    n = sum(total.values())
    prec = total["tp"] / max(1, n - total["unclear"])
    print(f"{'合计':10s} {n:7d} {total['tp']:5d} {total['fp_empty']:6d} "
          f"{total['fp_flicker']:8d} {total['unclear']:8d} {prec:10.1%}")
    (root / "audit_summary.json").write_text(
        json.dumps({"per_video": per, "total": total, "n": n,
                    "precision_excl_unclear": round(prec, 4)},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
