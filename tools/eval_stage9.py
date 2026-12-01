"""第九阶段评测：用独立 GT 重新计算检测事件与提示层的 P/R/F1。

数据流（严格隔离）：
  算法侧：run_events 产出事件流 + HintPolicy 产出提示（这是**被测对象**）。
  GT 侧：读取独立标注 vanish_gt.json（人工确认）或 ai_pretag.json（AI 预标注），
         绝不读取检测器自身输出作为 GT。

指标（分别统计）：
1. 原始检测事件 Precision / Recall / F1（enemy vanish）
2. 最终浮层提示 Precision / Recall / F1
3. 每分钟误报次数
4. 提示延迟
5. 重复提示次数
6. 各类误报原因分布
TP/FP/FN 可追溯到视频帧与标注；unknown 样本单独统计。

用法：
    python tools/eval_stage9.py --source data/regression/eval/video/clip_b.mp4 \
        --role eval --gt data/regression/eval/gt/vanish_gt.json \
        --out out/stage9/eval_eval --start 10 --end 90
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lolcoach.config import load_config                     # noqa: E402
from lolcoach.events_runner import run_events               # noqa: E402
from lolcoach.hints import HintPolicy                       # noqa: E402

# 固定匹配规则（与 docs/stage9_gt_spec.md 一致）
MATCH_T_MS = 1500.0     # last_seen 时间差阈值
MATCH_DIST = 0.08       # 归一化位置距离阈值


class _Args:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def _greedy_match(gt_events, pred_events):
    """贪心最近邻：每个 GT 至多匹配一个算法事件。返回 (匹配对, 未匹配GT, 未匹配算法)。"""
    pairs = []
    for gi, g in enumerate(gt_events):
        for pi, p in enumerate(pred_events):
            dt = abs(float(p.get("last_seen_t_ms", p.get("t_ms", 0))) -
                     float(g.get("last_seen_t_ms", 0)))
            if dt > MATCH_T_MS:
                continue
            d = math.hypot(float(p.get("x_norm", 0)) - float(g.get("x_norm", 0)),
                           float(p.get("y_norm", 0)) - float(g.get("y_norm", 0)))
            if d <= MATCH_DIST:
                pairs.append((dt, d, gi, pi))
    pairs.sort(key=lambda t: (t[0], t[1]))
    used_g, used_p = set(), set()
    matched = []
    for dt, d, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        matched.append((gi, pi, dt, d))
    unmatched_g = [i for i in range(len(gt_events)) if i not in used_g]
    unmatched_p = [i for i in range(len(pred_events)) if i not in used_p]
    return matched, unmatched_g, unmatched_p


def _classify_fp(ev):
    """误报原因粗分类（依据事件字段，可追溯）。"""
    note = str(ev.get("note", ""))
    if "video_end" in note or "phase_exit" in note:
        return "video_end/phase_exit"
    # 位置在空地/河道 vs 野区（用 zone 粗略判断）
    zone = ev.get("zone", "")
    if zone in ("上半野区", "下半野区"):
        return "jungle_zone"
    if zone in ("中路", "上路", "下路"):
        return "lane_zone"
    if zone in ("左下基地", "右上基地"):
        return "base_zone"
    return "unknown_zone"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="第九阶段独立 GT 评测")
    ap.add_argument("--source", required=True)
    ap.add_argument("--role", default="eval", choices=["tune", "eval", "compat"])
    ap.add_argument("--gt", default=None, help="人工 GT vanish_gt.json 路径")
    ap.add_argument("--gt-kind", default="human", choices=["human", "ai_pretag"],
                    help="GT 来源标注（区分统计）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0)
    ap.add_argument("--backend", default="ring")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    cfg["detector"]["backend"] = args.backend

    # 1) 跑算法，产出事件流
    a = _Args(source=args.source, config=args.config, backend=args.backend,
              out=args.out, roi=None, roi_json=None, start=args.start,
              end=args.end, max_frames=0, stride=1, snap_events=0,
              no_static=False, emit_suppressed=False, no_phase_gate=False)
    rep = run_events(a)
    events = rep["events"]

    # 2) 提示层
    policy = HintPolicy(cfg)
    hints = policy.update(events)

    enemy_vanishes = [e for e in events
                      if e["type"] == "vanish" and e["team"] == "enemy"]

    # 3) 读 GT
    gt_events = []
    gt_meta = None
    if args.gt and Path(args.gt).is_file():
        gt_data = json.loads(Path(args.gt).read_text(encoding="utf-8"))
        gt_meta = gt_data.get("meta")
        all_gt = gt_data.get("vanish_events", [])
        gt_events = [g for g in all_gt if g.get("classification") != "unknown"]
        gt_unknown = [g for g in all_gt if g.get("classification") == "unknown"]
    else:
        gt_unknown = []

    # 4) 匹配与指标
    if gt_events:
        matched, un_g, un_p = _greedy_match(gt_events, enemy_vanishes)
        tp = len(matched)
        fp = len(un_p)
        fn = len(un_g)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        # 提示层：只对「被展示」的 vanish 算（提示层 enemy vanish → shown）
        shown_ids = {h["event_id"] for h in hints}
        shown_vanishes = [e for e in enemy_vanishes if e["event_id"] in shown_ids]
        m2, un_g2, un_p2 = _greedy_match(gt_events, shown_vanishes)
        tp2, fp2, fn2 = len(m2), len(un_p2), len(un_g2)
        p2 = tp2 / (tp2 + fp2) if tp2 + fp2 else 0.0
        r2 = tp2 / (tp2 + fn2) if tp2 + fn2 else 0.0
        f12 = 2 * p2 * r2 / (p2 + r2) if p2 + r2 else 0.0
    else:
        tp = fp = fn = precision = recall = f1 = 0
        tp2 = fp2 = fn2 = p2 = r2 = f12 = 0
        matched = []
        un_g, un_p = [], []

    # 5) 误报原因分布（原始检测层 FP）
    fp_reasons = Counter()
    for pi in un_p:
        fp_reasons[_classify_fp(enemy_vanishes[pi])] += 1

    # 6) 每分钟误报 / 重复提示 / 延迟
    dur_s = rep.get("frames_processed", 0) / max(1e-6, 30.0)
    fp_per_min = fp / (dur_s / 60.0) if dur_s > 0 else 0.0
    # 重复提示：位置冷却过滤的 vanish 数 + slot 冷却过滤数
    dup_hints = policy.stats.get("filtered_pos_cooldown", 0) + \
        policy.stats.get("filtered_cooldown", 0)
    latency = rep.get("latency_ms", {})

    # 7) 可追溯明细
    tp_detail = []
    for gi, pi, dt, d in matched:
        g = gt_events[gi]
        p = enemy_vanishes[pi]
        tp_detail.append({"gt_event_id": g["event_id"],
                          "pred_event_id": p["event_id"],
                          "gt_frame": g.get("last_seen_frame"),
                          "pred_frame": p.get("frame"),
                          "dt_ms": round(dt, 1), "dist_norm": round(d, 4)})
    fp_detail = []
    for pi in un_p:
        p = enemy_vanishes[pi]
        fp_detail.append({"pred_event_id": p["event_id"], "frame": p.get("frame"),
                          "x_norm": p.get("x_norm"), "y_norm": p.get("y_norm"),
                          "zone": p.get("zone"), "reason": _classify_fp(p)})
    fn_detail = []
    for gi in un_g:
        g = gt_events[gi]
        fn_detail.append({"gt_event_id": g["event_id"],
                          "last_seen_frame": g.get("last_seen_frame"),
                          "x_norm": g.get("x_norm"), "y_norm": g.get("y_norm")})

    result = {
        "role": args.role,
        "source": args.source,
        "backend": args.backend,
        "gt_kind": args.gt_kind,
        "gt_source": args.gt,
        "gt_meta": gt_meta,
        "gt_total": len(gt_events),
        "gt_unknown": len(gt_unknown),
        "dur_s": round(dur_s, 1),
        "detection": {
            "enemy_vanish_total": len(enemy_vanishes),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "fp_per_min": round(fp_per_min, 2),
            "fp_reasons": dict(fp_reasons),
        },
        "hints": {
            "shown_total": policy.stats.get("shown", 0),
            "tp": tp2, "fp": fp2, "fn": fn2,
            "precision": round(p2, 4),
            "recall": round(r2, 4),
            "f1": round(f12, 4),
            "duplicate_hints_suppressed": dup_hints,
            "policy_summary": policy.summary(),
        },
        "latency_ms": latency,
        "trace": {
            "tp": tp_detail, "fp": fp_detail, "fn": fn_detail,
            "gt_unknown_samples": gt_unknown,
        },
        "note": ("" if gt_events else
                 "GT 缺失或为空：无法计算真实 P/R，此处为占位 0 值"),
    }

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    jp = out_root / f"{args.role}_{args.gt_kind}_metrics.json"
    jp.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                  encoding="utf-8")
    print(f"[eval] GT={len(gt_events)}(unknown={len(gt_unknown)}) "
          f"检测 P={precision:.3f} R={recall:.3f} F1={f1:.3f} "
          f"提示 P={p2:.3f} R={r2:.3f} F1={f12:.3f}")
    print(f"[eval] 结果 -> {jp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
