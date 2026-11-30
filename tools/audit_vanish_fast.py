"""第四阶段：消失事件自动审计（单次顺序扫描版）。

为什么不用随机 seek：``cap.set(POS_FRAMES)`` 在 H.264 上要回退到关键帧再解码，
每条事件 23 次 seek 时单条就要数秒。改为**按时间排序后一遍顺序解码**，只在
需要的时间带上做检测，整段录像几秒钟即可扫完。

判定口径与 ``audit_vanish.py`` 一致（三个时间带、ring 后端、时间带内多次采样）：

- ``last``  ``[-200ms, +100ms]``：英雄应在；整带无敌方图标 → 落在空地上
- ``after`` ``[gap, gap+270ms]``：英雄应已不在；整带仍有图标 → 闪断
- ``prev``  ``[-670ms, -470ms]``：辅助证据

=====  ==========================================
tp       last 有图标、after 无 → 真消失
fp_flicker  last 与 after 都有 → 闪断（英雄其实还在）
fp_empty    两带都无图标 → 空地/结构误检
unclear     last 无、after 有 → 时间对齐问题，不计分
=====  ==========================================
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.capture import resolve_roi            # noqa: E402
from lolcoach.config import load_config             # noqa: E402
from lolcoach.detector import build_detector        # noqa: E402

BANDS = {"prev": (-670.0, 200.0, 6), "last": (-200.0, 100.0, 9),
         "after": (0.0, 270.0, 8)}


def _frames_for(e: dict, fps: float) -> Dict[str, int]:
    last_ms = float(e.get("last_seen_t_ms") or e["t_ms"])
    gap = float(e.get("age_since_last_seen_ms") or 700.0)
    f_last = int(round(last_ms / 1000.0 * fps))
    out = {}
    for key, (t0, dur, n) in BANDS.items():
        base = gap if key == "after" else 0.0
        for i in range(n):
            off = base + t0 + dur * (i / max(1, n - 1))
            out[f"{key}:{i}"] = max(0, f_last + int(round(off / 1000.0 * fps)))
    return out


def audit(events_json: Path, source: str, out_dir: Path) -> dict:
    rep = json.loads(events_json.read_text(encoding="utf-8"))
    evs = [e for e in rep["events"]
           if e["type"] == "vanish" and e["team"] == "enemy"]
    cfg = load_config(None)
    cfg["detector"]["backend"] = "ring"
    det = build_detector(cfg)
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # frame_index -> [(event_idx, band_key, px, py)]
    want: Dict[int, List[Tuple[int, str, float, float]]] = defaultdict(list)
    maps = []
    for i, e in enumerate(evs):
        fm = _frames_for(e, fps)
        maps.append(fm)
        for tag, fi in fm.items():
            want[fi].append((i, tag.split(":")[0], float(e["x"]), float(e["y"])))
    max_f = max(want) if want else 0

    # 单次顺序扫描：只在需要的帧上检测
    hits: Dict[Tuple[int, str], int] = defaultdict(int)
    samp: Dict[Tuple[int, str], int] = defaultdict(int)
    tol_ratio = 1.6
    fi = 0
    while fi <= max_f:
        ok, fr = cap.read()
        if not ok:
            break
        todo = want.get(fi)
        fi += 1
        if not todo:
            continue
        roi = resolve_roi(fr, cfg, None, None)
        crop = roi.crop(fr)
        dets = [d for d in det.detect(crop) if d.team == "enemy"]
        tol = tol_ratio * max(6.0, roi.w * 0.030)
        for idx, band, px, py in todo:
            samp[(idx, band)] += 1
            for d in dets:
                if float(np.hypot(d.x - px, d.y - py)) <= tol:
                    hits[(idx, band)] += 1
                    break
    cap.release()

    counts = {"tp": 0, "fp_empty": 0, "fp_flicker": 0, "unclear": 0}
    rows = []
    for i, e in enumerate(evs):
        nb = {k: hits[(i, k)] for k in ("prev", "last", "after")}
        if samp[(i, "last")] == 0:
            continue
        if nb["last"] > 0 and nb["after"] == 0:
            v = "tp"
        elif nb["last"] > 0 and nb["after"] > 0:
            v = "fp_flicker"
        elif nb["last"] == 0 and nb["after"] == 0:
            v = "fp_empty"
        else:
            v = "unclear"
        counts[v] += 1
        rows.append({"event_id": e["event_id"], "slot_id": e["slot_id"],
                     "t_ms": e["t_ms"], "zone": e["zone"],
                     "confidence": round(float(e["confidence"]), 3),
                     "visible_frames": e["visible_frames"], "verdict": v,
                     "hit_prev": nb["prev"], "hit_last": nb["last"],
                     "hit_after": nb["after"],
                     "samp_last": samp[(i, "last")],
                     "samp_after": samp[(i, "after")]})
    return {"counts": counts, "rows": rows, "events_json": str(events_json),
            "source": source}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="每段: 名称=事件JSON=源视频")
    ap.add_argument("--out", default="out/stage4/audit")
    args = ap.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    total = {"tp": 0, "fp_empty": 0, "fp_flicker": 0, "unclear": 0}
    per: dict = {}
    print(f"{'video':10s} {'vanish':>7s} {'tp':>5s} {'empty':>6s} "
          f"{'flicker':>8s} {'unclear':>8s} {'precision':>10s}")
    for spec in args.runs:
        name, ej, src = spec.split("=")
        r = audit(Path(ej), src, root / name)
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "audit.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        c = r["counts"]
        for k in total:
            total[k] += c[k]
        n = sum(c.values())
        prec = c["tp"] / max(1, c["tp"] + c["fp_empty"] + c["fp_flicker"])
        per[name] = {**c, "n": n, "precision": round(prec, 4)}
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
