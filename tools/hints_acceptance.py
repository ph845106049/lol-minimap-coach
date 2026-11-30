"""验收对比：旧 ring 后端 vs 最新 bg 后端的敌方消失事件与提示展示率。

用法：
  python tools/hints_acceptance.py \
      --ring out/hints_accept/ring/clip_a_events.json \
      --bg out/hints_accept/bg/clip_a_events.json \
      --out out/hints/acceptance_summary.json

只读已有事件 JSON，不重跑检测。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.hints import HintPolicy  # noqa: E402


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _stats(events_json: dict, label: str) -> dict:
    evs = events_json["events"]
    van = [e for e in evs if e["type"] == "vanish"]
    en = [e for e in van if e["team"] == "enemy"]
    dur_s = events_json["selfcheck"]["dur_s"]
    policy = HintPolicy()
    hints = policy.update(evs)
    sc = events_json["selfcheck"]
    return {
        "label": label,
        "events_total": len(evs),
        "events_per_minute": sc["events_per_minute"],
        "vanish_total": len(van),
        "enemy_vanish": len(en),
        "enemy_vanish_per_minute": round(len(en) / dur_s * 60.0, 1),
        "fog_compliant": sc["fog_compliant"],
        "pos_basis_violations": sc["pos_basis_violations"],
        "conf_mean": events_json["engine"]["conf_mean"],
        "hints_shown": len(hints),
        "hint_policy_summary": policy.summary(),
        "hints": [
            {"t_ms": h["t_ms"], "slot_id": h["slot_id"], "zone": h["zone"],
             "confidence": h["confidence"], "inference_basis": h["inference_basis"],
             "direction_line": h["lines"][3]}
            for h in hints],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ring", required=True)
    ap.add_argument("--bg", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ring, bg = _stats(_load(a.ring), "ring(旧)"), _stats(_load(a.bg), "bg(最新)")
    red = lambda x, y: (x - y) / x * 100.0 if x else 0.0
    summary = {
        "ring": ring, "bg": bg,
        "reduction": {
            "events_per_minute_pct": round(red(ring["events_per_minute"],
                                               bg["events_per_minute"]), 1),
            "enemy_vanish_pct": round(red(ring["enemy_vanish"],
                                          bg["enemy_vanish"]), 1),
            "hints_shown_pct": round(red(ring["hints_shown"],
                                         bg["hints_shown"]), 1),
        },
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{'指标':<22}{'ring(旧)':>12}{'bg(最新)':>12}{'降幅':>10}")
    rows = [
        ("事件总数/20s", "events_total", ""),
        ("事件密度 条/分钟", "events_per_minute", ""),
        ("vanish 总数", "vanish_total", ""),
        ("敌方 vanish", "enemy_vanish", "enemy_vanish_pct"),
        ("敌方 vanish /分钟", "enemy_vanish_per_minute", ""),
        ("提示展示条数", "hints_shown", "hints_shown_pct"),
    ]
    for name, k, redk in rows:
        r, b = ring[k], bg[k]
        extra = f"  -{summary['reduction'][redk]}%" if redk else ""
        print(f"{name:<22}{r:>12}{b:>12}{extra:>10}")
    print(f"迷雾合规  ring={ring['fog_compliant']} bg={bg['fog_compliant']}  "
          f"pos_basis 违规 {ring['pos_basis_violations']}/{bg['pos_basis_violations']}")
    print(f"输出 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
