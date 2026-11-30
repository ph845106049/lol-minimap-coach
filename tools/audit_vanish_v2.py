"""消失事件的「持续时长」审计（产品语义口径，v2 修订版）。

为什么有这一版
--------------
v1 用三条时刻（last-0.4s / last / last+700ms）判断，ARAM 抱团时同屏另一个图标
会让真消失被判成闪断；跨后端轨迹匹配又因 ring 轨迹碎片化而虚高。

v2 改问一个能直接回答的问题：**这条事件所说的那个位置，敌方图标离开了多久？**
英雄真的走了会持续数秒；检测抖动几百毫秒就回来。

v2 修订（阶段五）
----------------
1. **采样键冲突**：present 带用 ``p:i``、扫描带用 ``s:k``，旧实现两者都用
   ``int(tag.split(":")[1])`` 压成同一个整数存进 ``hit[(idx, k)]``——present 的
   9 个采样正好被扫描的 k=0..8 覆盖，导致「起点有没有图标」和「何时回来」
   两个判据同时读错数据。现在按 ``(event_idx, kind, k)`` 分命名空间。
2. **坐标归一化基准**：旧实现用 ``x_norm``（引擎创建时冻结的 ROI 尺寸）或固定
   374 做分母，而 ROI 实际在 312~374 之间浮动，位置误差可达 10%——远超容差，
   会把「同一位置」判成「换个地方」。现在逐帧检测点用它**自己那一帧**的 ROI
   宽高归一化，事件坐标用 ``last_seen`` 帧的 ROI 宽高归一化，两边都落在
   地图归一化空间里再比。

判据
----
1. ``present``：``last_seen`` 前 200ms ~ 后 100ms 的 9 点采样带内，圈处有无敌方图标。
   整带都没有 → ``fp_empty``（空地/结构误检，位置本身就错了）。
2. ``reappear_ms``：从 ``last_seen`` 起每 100ms 往后扫到 +3000ms，记录圈处敌方
   图标**首次重新出现**的偏移；3 秒内不出现记 ``None``。

============  ============================================
tp            3 秒内未再出现 → 持续消失，符合「消失」语义
fp_short      ≤700ms 就回来 → 事件发出前已复现，纯抖动
fp_flicker    700~2000ms 回来 → 短闪断，提示无意义
fp_empty      起点整带无图标 → 位置错，落在空地
============  ============================================

用法::

    python tools/audit_vanish_v2.py --runs "clip_a=out/.../clip_a_events.json=data/real/clip_a.mp4"

``--runs`` 里若给出第三段（``=hints_report.json``），会额外按「真正展示的提示」
统计一列精确率。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.capture import resolve_roi            # noqa: E402
from lolcoach.config import load_config             # noqa: E402
from lolcoach.detector import build_detector        # noqa: E402
from lolcoach.hints import HintPolicy                # noqa: E402

PRESENT_BAND = (-200.0, 100.0, 9)     # (起点偏移, 终点偏移, 采样数)：-200ms ~ +100ms
SCAN_MS = 3000.0
SCAN_STEP_MS = 100.0
SUSTAIN_MS = 2000.0
EMIT_MS = 700.0
TOL_RATIO = 1.6 * 0.030               # 容差：1.6 个图标半径（图标直径≈短边 3%）

KIND_PRESENT = "p"
KIND_SCAN = "s"


# ------------------------------------------------------------------ 纯函数
# 采样与判定都抽成不碰视频的纯函数，回归测试可以直接喂数组。

def sample_offsets() -> List[Tuple[str, int, float]]:
    """返回 [(kind, k, 相对 last_seen 的毫秒偏移)]，present 在前、scan 在后。

    注意第二个数是**终点**不是时长：旧实现按「起点 + 时长 × 比例」算，
    9 个采样全挤在 -200~-100ms（带宽只有 100ms 且到不了 last_seen），
    判「起点有没有图标」时等于只看消失前 0.2 秒——图标恰好在这一小段抖动
    就会漏。现在按起止线性铺满 -200~+100ms。
    """
    out: List[Tuple[str, int, float]] = []
    t0, t1, n = PRESENT_BAND
    for i in range(n):
        out.append((KIND_PRESENT, i, t0 + (t1 - t0) * (i / max(1, n - 1))))
    k = 0
    off = 0.0
    while off <= SCAN_MS + 1e-9:
        out.append((KIND_SCAN, k, off))
        k += 1
        off += SCAN_STEP_MS
    return out


def frame_of(last_ms: float, offset_ms: float, fps: float) -> int:
    return max(0, int(round(last_ms / 1000.0 * fps))
               + int(round(offset_ms / 1000.0 * fps)))


def needed_frames(last_ms: float, fps: float) -> Dict[Tuple[str, int], int]:
    """每个采样的目标帧号。键是 (kind, k)，**不再退化成裸整数**。"""
    return {(kind, k): frame_of(last_ms, off, fps)
            for kind, k, off in sample_offsets()}


def verdict_of(present_hits: Sequence[Optional[bool]],
               scan_hits: Sequence[Optional[bool]]) -> Tuple[str, int, Optional[float]]:
    """由采样命中数组给出判定。

    ``present_hits`` 长度应等于 PRESENT_BAND[2]，``scan_hits`` 覆盖 0..3000ms。
    返回 (verdict, present_count, reappear_ms)。
    """
    present = sum(1 for v in present_hits if v)
    reappear: Optional[float] = None
    for k in range(1, len(scan_hits)):      # k=0 就是 last_seen 本身，不算「回来」
        if scan_hits[k]:
            reappear = k * SCAN_STEP_MS
            break
    if present == 0:
        return "fp_empty", present, reappear
    if reappear is not None and reappear <= EMIT_MS:
        return "fp_short", present, reappear
    if reappear is not None and reappear <= SUSTAIN_MS:
        return "fp_flicker", present, reappear
    return "tp", present, reappear


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ------------------------------------------------------------------ 主审计

def _scan(source: str, evs: List[dict], fps: float,
          cfg: dict) -> Tuple[Dict[Tuple[int, str, int], bool], dict]:
    """单次顺序扫描整段录像，只对必要的帧跑检测。

    返回 (hit, meta)：
      hit[(event_idx, kind, k)] = 该采样点圈处是否有敌方图标
      meta["ref_wh"][event_idx] = last_seen 帧的 ROI 尺寸（归一化基准）
    """
    want: Dict[int, List[Tuple[int, str, int]]] = defaultdict(list)
    ref_frames: Dict[int, int] = {}
    for i, e in enumerate(evs):
        nf = needed_frames(float(e.get("last_seen_t_ms") or e["t_ms"]), fps)
        ref_frames[i] = nf[(KIND_SCAN, 0)]        # scan k=0 == last_seen
        for (kind, k), fi in nf.items():
            want[fi].append((i, kind, k))

    cap = cv2.VideoCapture(source)
    det = build_detector(cfg)
    max_f = max(want) if want else 0

    # 帧号 -> 该帧归一化后的敌方检测点；帧号 -> (w,h)
    frame_pts: Dict[int, List[Tuple[float, float]]] = {}
    frame_wh: Dict[int, Tuple[int, int]] = {}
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
        w = max(1.0, float(roi.w))
        h = max(1.0, float(roi.h))
        pts = [(float(d.x) / w, float(d.y) / h)
               for d in det.detect(roi.crop(fr)) if d.team == "enemy"]
        frame_pts[fi - 1] = pts
        frame_wh[fi - 1] = (int(w), int(h))
    cap.release()

    hit: Dict[Tuple[int, str, int], bool] = {}
    for i, e in enumerate(evs):
        wh = frame_wh.get(ref_frames[i])
        nf = needed_frames(float(e.get("last_seen_t_ms") or e["t_ms"]), fps)
        if wh is None:                      # 该帧没读到（截断/seek 失败）
            for (kind, k), _fi in nf.items():
                hit[(i, kind, k)] = False
            continue
        # 事件坐标用 last_seen 帧的 ROI 尺寸归一化；检测点用各自帧的尺寸归一化
        ex = float(e["x"]) / max(1.0, float(wh[0]))
        ey = float(e["y"]) / max(1.0, float(wh[1]))
        for (kind, k), fi in nf.items():
            pts = frame_pts.get(fi) or []
            hit[(i, kind, k)] = any(
                math.hypot(px - ex, py - ey) <= TOL_RATIO for px, py in pts)
    return hit, {"ref_wh": {i: frame_wh.get(f) for i, f in ref_frames.items()}}


def audit(events_json: Path, source: str) -> dict:
    rep = json.loads(events_json.read_text(encoding="utf-8"))
    evs = [e for e in rep["events"]
           if e["type"] == "vanish" and e["team"] == "enemy"]
    cfg = load_config(None)
    cfg["detector"]["backend"] = "ring"
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    hit, meta = _scan(source, evs, fps, cfg)

    n_p = PRESENT_BAND[2]
    rows = []
    counts = {"tp": 0, "fp_short": 0, "fp_flicker": 0, "fp_empty": 0}
    for i, e in enumerate(evs):
        present_hits = [hit.get((i, KIND_PRESENT, k)) for k in range(n_p)]
        scan_hits = [hit.get((i, KIND_SCAN, k))
                     for k in range(int(SCAN_MS / SCAN_STEP_MS) + 1)]
        v, present, reappear = verdict_of(present_hits, scan_hits)
        counts[v] += 1
        wh = meta["ref_wh"].get(i)
        rows.append({"event_id": e["event_id"], "slot_id": e["slot_id"],
                     "t_ms": e["t_ms"], "zone": e["zone"],
                     "confidence": round(float(e["confidence"]), 3),
                     "visible_frames": e["visible_frames"], "verdict": v,
                     "present_frames": present, "reappear_ms": reappear,
                     "note": e.get("note", ""),
                     "ref_roi": wh})
    return {"counts": counts, "rows": rows, "events_json": str(events_json),
            "source": source, "fps": fps, "events": len(evs),
            "criteria": {"sustain_ms": SUSTAIN_MS, "emit_ms": EMIT_MS,
                         "scan_ms": SCAN_MS, "step_ms": SCAN_STEP_MS,
                         "tol_norm": round(TOL_RATIO, 4)}}


def displayed_ids(events_json: Path) -> set:
    """用同一套 HintPolicy 复算「最终会展示」的 event_id 集合。

    提示层是纯函数式准入（只读事件流），所以离线复算与实际跑 ``hints``
    子命令的结果一致；这比重新跑一遍检测便宜两个数量级。
    """
    rep = json.loads(events_json.read_text(encoding="utf-8"))
    policy = HintPolicy(load_config(None))
    shown = policy.update(rep["events"])
    return {int(h["event_id"]) for h in shown}


def summarise(rows: List[dict], ids: Optional[set] = None) -> dict:
    sub = [r for r in rows if ids is None or r["event_id"] in ids]
    c = {"tp": 0, "fp_short": 0, "fp_flicker": 0, "fp_empty": 0}
    for r in sub:
        c[r["verdict"]] += 1
    n = len(sub)
    lo, hi = wilson(c["tp"], n)
    return {"n": n, **c, "precision": round(c["tp"] / n, 4) if n else 0.0,
            "ci95": [round(lo, 4), round(hi, 4)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="name=events.json=video.mp4[=hints_report.json]")
    ap.add_argument("--out", default="out/stage5/audit")
    args = ap.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)

    summary = {"runs": {}, "total": {"raw": {}, "shown": {}}}
    print(f"{'video':10s} {'raw n':>6s} {'TP':>4s} {'empty':>6s} {'short':>6s} "
          f"{'flick':>6s} {'prec':>7s} | {'shown':>6s} {'TP':>4s} {'prec':>7s}")
    for spec in args.runs:
        parts = spec.split("=")
        name, ej, src = parts[0], parts[1], parts[2]
        hints_json = parts[3] if len(parts) > 3 else None
        r = audit(Path(ej), src)
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "audit.json").write_text(
            json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")

        shown = displayed_ids(Path(ej))
        if hints_json:
            hj = json.loads(Path(hints_json).read_text(encoding="utf-8"))
            reported = {int(h["event_id"]) for h in hj.get("hints", [])}
            r["hints_report_check"] = {"reported": len(reported),
                                       "recomputed": len(shown),
                                       "identical": reported == shown}
        raw = summarise(r["rows"])
        dis = summarise(r["rows"], shown)
        summary["runs"][name] = {"raw": raw, "shown": dis,
                                 "hints_report_check": r.get("hints_report_check")}
        print(f"{name:10s} {raw['n']:6d} {raw['tp']:4d} {raw['fp_empty']:6d} "
              f"{raw['fp_short']:6d} {raw['fp_flicker']:6d} "
              f"{raw['precision']:7.1%} | {dis['n']:6d} {dis['tp']:4d} "
              f"{dis['precision']:7.1%}")
        (root / name / "audit.json").write_text(
            json.dumps({**r, "summary": {"raw": raw, "shown": dis}},
                       ensure_ascii=False, indent=1), encoding="utf-8")

    # 合计（行级合并后重算 Wilson，不能把分段的 CI 拼起来）
    all_rows, all_ids = [], set()
    for name in summary["runs"]:
        d = json.loads((root / name / "audit.json").read_text(encoding="utf-8"))
        offset = len(all_rows)
        for row in d["rows"]:
            all_rows.append(row)
        ej = d["events_json"]
        all_ids |= displayed_ids(Path(ej))
    summary["total"]["raw"] = summarise(all_rows)
    summary["total"]["shown"] = summarise(all_rows, all_ids)
    summary["criteria"] = r["criteria"]
    (root / "audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    tr, ts = summary["total"]["raw"], summary["total"]["shown"]
    print(f"{'合计':10s} {tr['n']:6d} {tr['tp']:4d} {tr['fp_empty']:6d} "
          f"{tr['fp_short']:6d} {tr['fp_flicker']:6d} {tr['precision']:7.1%} | "
          f"{ts['n']:6d} {ts['tp']:4d} {ts['precision']:7.1%}")
    print(f"raw  CI95 {tr['ci95']}    shown CI95 {ts['ci95']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
