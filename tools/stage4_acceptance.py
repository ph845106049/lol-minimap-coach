"""第四阶段：多录像敌方英雄消失事件验收。

对每段录像：
1. 提取敌方 ``vanish`` 事件（事件引擎原始输出）；
2. 逐条生成「最后可见位置」放大复核图（人工判定真假）；
3. 生成误报原因分布（按 policy 过滤原因 + 置信度/可见帧分布）；
4. 汇总精确率（有标注时）/ 每段提示展示率。

人工判定结果写在 ``labels`` JSON 里（``{"video": {"event_id": "tp|fp|unsure"}}``），
再次运行时自动计算精确率与 Wilson 区间。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.capture import resolve_roi          # noqa: E402
from lolcoach.config import load_config           # noqa: E402
from lolcoach.hints import HintPolicy             # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def review_images(events_json: Path, source: str, out_dir: Path,
                  scale: int = 8, half: int = 70, max_n: int = 0) -> List[dict]:
    """为每条敌方 vanish 生成**特写**复核图（只裁判定点附近 ±half 像素）。

    整张小地图缩到联系表里图标只剩几个像素，人工根本判不了；改成围绕
    判定点裁 140px 见方再放大 8 倍，敌方图标是否真的在那儿一目了然。
    """
    rep = json.loads(events_json.read_text(encoding="utf-8"))
    evs = [e for e in rep["events"]
           if e["type"] == "vanish" and e["team"] == "enemy"]
    if max_n:
        evs = evs[:max_n]
    cfg = load_config(None)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    rows: List[dict] = []
    for e in evs:
        # 复核必须看「最后可见帧」：vanish 的 frame 是判定帧，那时图标本就
        # 该消失了；用判定帧判定真假会把真消失全判成「圈里没图标」。
        last_ms = float(e.get("last_seen_t_ms") or e["t_ms"])
        f_idx = int(round(last_ms / 1000.0 * fps))
        # 三联：-0.5s / 最后可见帧 / +0.8s。判定语义：
        #   before/last 有图标 且 after 该处无图标 → 真消失（TP）
        #   after 仍有图标                        → 检测丢了但英雄还在（TP=闪烁误报）
        #   before/last 本来就没图标              → 空地误检（FP）
        gap_ms = float(e.get("age_since_last_seen_ms") or 700.0)
        after_idx = f_idx + max(2, int((gap_ms + 120.0) / 1000.0 * fps))
        frames = {}
        for key, fi in (("before", max(0, f_idx - int(fps * 0.5))),
                        ("last", f_idx), ("after", after_idx)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            okx, fx = cap.read()
            frames[key] = fx if okx else None
        frame = frames["last"]
        if frame is None:
            continue
        roi = resolve_roi(frame, cfg, None, None)
        crop = roi.crop(frame)
        px, py = int(float(e["x"])), int(float(e["y"]))
        x0, y0 = max(0, px - half), max(0, py - half)
        x1 = min(crop.shape[1], px + half)
        y1 = min(crop.shape[0], py + half)
        patch = crop[y0:y1, x0:x1]
        if patch.size == 0:
            continue
        big = cv2.resize(patch, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_NEAREST)
        # 依次贴上 before / last / after 三块（ROI 若有轻微漂移，按 patch 原点裁）
        panels = []
        for key, tagp in (("before", "-0.5s"), ("last", "last"), ("after", "after")):
            fx = frames.get(key)
            if fx is None:
                continue
            roi_k = resolve_roi(fx, cfg, None, None)
            crop_k = roi_k.crop(fx)
            patch_k = crop_k[y0:y1, x0:x1]
            if patch_k.shape[:2] != patch.shape[:2]:
                continue
            panels.append((tagp, cv2.resize(patch_k, None, fx=scale, fy=scale,
                                            interpolation=cv2.INTER_NEAREST)))
        big = cv2.hconcat([p[1] for p in panels])
        w_panel = panels[0][1].shape[1]
        for k, (label, _) in enumerate(panels):
            cv2.putText(big, label, (8 + k * w_panel, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 4,
                        cv2.LINE_AA)
            cv2.putText(big, label, (8 + k * w_panel, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1,
                        cv2.LINE_AA)
        cx, cy = (px - x0) * scale, (py - y0) * scale
        for k in range(len(panels)):
            cv2.circle(big, (cx + k * w_panel, cy), 26,
                       (0, 80, 255), 3, cv2.LINE_AA)
        tag = f"#{e['event_id']} S{e['slot_id']} {e['t_ms']/1000:.1f}s"
        for dx, dy, col, th in ((-2, 0, (0, 0, 0), 4), (0, 0, (255, 255, 255), 1)):
            cv2.putText(big, tag, (6 + dx, 26 + dy), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, col, th, cv2.LINE_AA)
        p = out_dir / f"v{e['event_id']:03d}_S{e['slot_id']}_{int(e['t_ms'])}ms.png"
        cv2.imwrite(str(p), big)
        rows.append({"event_id": e["event_id"], "slot_id": e["slot_id"],
                     "t_ms": e["t_ms"], "last_seen_t_ms": last_ms,
                     "zone": e["zone"],
                     "confidence": round(float(e["confidence"]), 3),
                     "visible_frames": e["visible_frames"],
                     "duration_ms": e["duration_ms"],
                     "note": e.get("note", ""),
                     "review": str(p)})
    cap.release()
    return rows


def policy_breakdown(events_json: Path) -> dict:
    rep = json.loads(events_json.read_text(encoding="utf-8"))
    p = HintPolicy()
    p.update(rep["events"])
    return p.summary()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="每段: 名称=事件JSON路径=源视频路径")
    ap.add_argument("--out", default="out/stage4/acceptance")
    ap.add_argument("--labels", default=None, help="人工判定 JSON")
    ap.add_argument("--max-review", type=int, default=0)
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    labels: Dict[str, Dict[str, str]] = {}
    if args.labels and Path(args.labels).exists():
        labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))

    summary = {}
    for spec in args.runs:
        name, ej, src = spec.split("=")
        ej, src = Path(ej), src
        if not ej.exists():
            print(f"[skip] 缺少 {ej}")
            continue
        rdir = out_root / name
        rows = review_images(ej, src, rdir / "review", max_n=args.max_review)
        pol = policy_breakdown(ej)
        lab = labels.get(name, {})
        tp = sum(1 for r in rows if lab.get(str(r["event_id"])) == "tp")
        fp = sum(1 for r in rows if lab.get(str(r["event_id"])) == "fp")
        un = sum(1 for r in rows if str(r["event_id"]) not in lab)
        lo, hi = wilson(tp, tp + fp) if (tp + fp) else (0.0, 0.0)
        summary[name] = {
            "events_json": str(ej),
            "source": src,
            "enemy_vanish": len(rows),
            "labeled": {"tp": tp, "fp": fp, "unlabeled": un},
            "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
            "precision_ci95": [round(lo, 4), round(hi, 4)] if (tp + fp) else None,
            "hint_policy": pol,
            "reviews": rows,
        }
        print(f"{name}: 敌方vanish {len(rows)}  标注 tp={tp} fp={fp} "
              f"未标注={un}  展示 {pol.get('shown', 0)}"
              f"（展示率 {pol.get('display_rate', 0):.1%}）")

    (out_root / "acceptance_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n写出 {out_root / 'acceptance_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
