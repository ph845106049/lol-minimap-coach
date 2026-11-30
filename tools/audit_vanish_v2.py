"""第四阶段：消失事件的「持续时长」审计（产品语义口径）。

前两版审计的矛盾点：三带审计只看 ``last+700ms`` 这一时刻，若此时同屏还有
另一个敌方图标（ARAM 抱团极常见）就判成闪断；而跨后端轨迹匹配又会因 ring
轨迹碎片化而虚高。两者都在回答错的问题。

产品真正要回答的是：**这条提示所说的那个位置，敌方图标到底离开了多久？**
英雄真的走了（或进入不可见状态）会持续数秒；检测抖动则是几百毫秒就回来。

判据：

1. ``present``：``last_seen`` 前 200ms~后 100ms 的时间带内，圈处有无敌方图标。
   整带都没有 → ``fp_empty``（空地/结构误检，位置本身就错了）。
2. ``reappear_ms``：从 ``last_seen`` 起逐 100ms 往后扫到 +3000ms，记录圈处
   敌方图标**首次重新出现**的偏移；3 秒内不出现记 ``None``。

分档：

============  ============================================
tp            3 秒内未再出现 → 持续消失，符合「消失」语义
fp_short      ≤700ms 就回来 → 事件发出前已复现，纯抖动
fp_flicker    700~2000ms 回来 → 短闪断，提示无意义
fp_empty      起点整带无图标 → 位置错，落在空地
============  ============================================

阈值 2000ms 是保守门槛：低于此的复现不足以让玩家据此改变决策。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.capture import resolve_roi            # noqa: E402
from lolcoach.config import load_config             # noqa: E402
from lolcoach.detector import build_detector        # noqa: E402

PRESENT_BAND = (-200.0, 100.0, 9)     # (起点偏移, 时长, 采样数)
SCAN_MS = 3000.0
SCAN_STEP_MS = 100.0
SUSTAIN_MS = 2000.0
EMIT_MS = 700.0


def _need_frames(e: dict, fps: float) -> Dict[str, int]:
    last_ms = float(e.get("last_seen_t_ms") or e["t_ms"])
    f_last = int(round(last_ms / 1000.0 * fps))
    out = {}
    t0, dur, n = PRESENT_BAND
    for i in range(n):
        off = t0 + dur * (i / max(1, n - 1))
        out[f"p:{i}"] = max(0, f_last + int(round(off / 1000.0 * fps)))
    k = 0
    off = 0.0
    while off <= SCAN_MS:
        out[f"s:{k}"] = max(0, f_last + int(round(off / 1000.0 * fps)))
        k += 1
        off += SCAN_STEP_MS
    return out


def audit(events_json: Path, source: str) -> dict:
    rep = json.loads(events_json.read_text(encoding="utf-8"))
    evs = [e for e in rep["events"]
           if e["type"] == "vanish" and e["team"] == "enemy"]
    cfg = load_config(None)
    cfg["detector"]["backend"] = "ring"
    det = build_detector(cfg)
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    want: Dict[int, List[Tuple[int, str, float, float]]] = defaultdict(list)
    for i, e in enumerate(evs):
        # 用归一化坐标：不同帧的 ROI 尺寸会在 312~374 之间浮动，像素坐标会错配
        nx = float(e.get("x_norm") or (e["x"] / 374.0))
        ny = float(e.get("y_norm") or (e["y"] / 374.0))
        for tag, fi in _need_frames(e, fps).items():
            want[fi].append((i, tag, nx, ny))
    max_f = max(want) if want else 0

    hit: Dict[Tuple[int, int], bool] = {}
    tol_n = 1.6 * 0.030          # 归一化容差 ≈ 1.6 个图标半径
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
        dets = [d for d in det.detect(roi.crop(fr)) if d.team == "enemy"]
        w = max(1.0, float(roi.w))
        h = max(1.0, float(roi.h))
        for idx, tag, nx, ny in todo:
            k = int(tag.split(":")[1])
            hit[(idx, k)] = any(
                float(np.hypot(d.x / w - nx, d.y / h - ny)) <= tol_n
                for d in dets)
    cap.release()

    counts = {"tp": 0, "fp_short": 0, "fp_flicker": 0, "fp_empty": 0}
    rows = []
    for i, e in enumerate(evs):
        present_frames = [hit.get((i, k)) for k in range(PRESENT_BAND[2])]
        present = sum(1 for v in present_frames if v)
        n_scan = int(SCAN_MS / SCAN_STEP_MS) + 1
        reappear: Optional[float] = None
        for k in range(1, n_scan):            # k=0 即 last_seen 本身
            if hit.get((i, k)):
                reappear = k * SCAN_STEP_MS
                break
        if present == 0:
            v = "fp_empty"
        elif reappear is not None and reappear <= EMIT_MS:
            v = "fp_short"
        elif reappear is not None and reappear <= SUSTAIN_MS:
            v = "fp_flicker"
        else:
            v = "tp"
        counts[v] += 1
        rows.append({"event_id": e["event_id"], "slot_id": e["slot_id"],
                     "t_ms": e["t_ms"], "zone": e["zone"],
                     "confidence": round(float(e["confidence"]), 3),
                     "visible_frames": e["visible_frames"], "verdict": v,
                     "present_frames": present, "reappear_ms": reappear})
    return {"counts": counts, "rows": rows, "events_json": str(events_json),
            "source": source,
            "criteria": {"sustain_ms": SUSTAIN_MS, "emit_ms": EMIT_MS,
                         "scan_ms": SCAN_MS, "step_ms": SCAN_STEP_MS}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="out/stage4/audit_v2")
    args = ap.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    total = {"tp": 0, "fp_short": 0, "fp_flicker": 0, "fp_empty": 0}
    per = {}
    print(f"{'video':10s} {'vanish':>7s} {'tp':>5s} {'short':>6s} "
          f"{'flicker':>8s} {'empty':>6s} {'precision':>10s}")
    for spec in args.runs:
        name, ej, src = spec.split("=")
        r = audit(Path(ej), src)
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "audit.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        c = r["counts"]
        for k in total:
            total[k] += c[k]
        n = sum(c.values())
        per[name] = {**c, "n": n, "precision": round(c["tp"] / max(1, n), 4)}
        print(f"{name:10s} {n:7d} {c['tp']:5d} {c['fp_short']:6d} "
              f"{c['fp_flicker']:8d} {c['fp_empty']:6d} "
              f"{c['tp'] / max(1, n):10.1%}")
    n = sum(total.values())
    prec = total["tp"] / max(1, n)
    print(f"{'合计':10s} {n:7d} {total['tp']:5d} {total['fp_short']:6d} "
          f"{total['fp_flicker']:8d} {total['fp_empty']:6d} {prec:10.1%}")
    (root / "audit_summary.json").write_text(
        json.dumps({"per_video": per, "total": total, "n": n,
                    "precision": round(prec, 4)}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
