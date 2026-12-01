"""消失事件的离线验收通道（支持召唤师峡谷 / 极地大乱斗）。

一条命令完成：
    录像 → 事件回放 → 消失事件审计（持续时长口径）→ 原始/展示双口径精确率
         → 分区统计 → 小结（JSON + Markdown）

与第四阶段脚本的区别：不再把「审计」当成事后手工步骤，而是固定成流程的一环，
所以换地图、换录像只需要改 ``--map`` 和 ``--source``，不用再拼命令。

没有录像时用 ``--check``：它只做环境自检（profile / 配置 / 检测器 / 素材可达性），
不读视频，用来确认「SR 素材一到就能直接跑」。

用法::

    # SR 素材到位后（阶段五唯一缺的输入）
    python tools/vanish_acceptance.py --source data/real/sr_bot_01.mp4 --map sr

    # ARAM 复算
    python tools/vanish_acceptance.py --source data/real/clip_a.mp4 --map aram

    # 只检查通道是否就绪
    python tools/vanish_acceptance.py --check --map sr --source data/real/sr_bot_01.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2                                                  # noqa: E402

from lolcoach.capture import resolve_roi                     # noqa: E402
from lolcoach.config import load_config                      # noqa: E402
from lolcoach.detector import build_detector                 # noqa: E402
from lolcoach.maps import profile, warn_if_suspicious        # noqa: E402
from tools.audit_vanish_v2 import (                          # noqa: E402
    audit, displayed_ids, summarise)


def _read_video_meta(src: str) -> dict:
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        return {"ok": False}
    meta = {"ok": True,
            "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    cap.release()
    return meta


def _run_events(src: str, out_dir: Path, args) -> dict:
    from lolcoach.events_runner import run_events

    ns = SimpleNamespace(
        config=args.config, backend=args.backend, out=str(out_dir),
        source=src, roi=args.roi, roi_json=args.roi_json,
        no_static=args.no_static, stride=1,
        max_frames=args.max_frames, start=args.start, end=args.end,
        snap_events=0, emit_suppressed=False,
        no_phase_gate=args.no_phase_gate,
    )
    return run_events(ns)


def _by_zone(rows, ids=None) -> dict:
    groups = defaultdict(list)
    for r in rows:
        if ids is not None and r["event_id"] not in ids:
            continue
        groups[r["zone"]].append(r)
    out = {}
    for zone, sub in groups.items():
        s = summarise(sub)
        out[zone] = {k: s[k] for k in
                     ("n", "total", "tp", "fp_short", "fp_flicker",
                      "fp_empty", "invalid_video", "precision")}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["total"]))


def _markdown(rep: dict) -> str:
    prof = rep["map"]
    raw, dis = rep["summary"]["raw"], rep["summary"]["shown"]
    L = [f"# 消失事件离线验收 · {Path(rep['source']).name}", "",
         f"- 地图：**{prof['name']}**（`{prof['key']}`，"
         f"{'有' if prof['has_fog'] else '无'}战争迷雾）",
         f"- 帧数：{rep['frames']}　时长：{rep['seconds']:.1f}s　后端：{rep['backend']}",
         f"- 敌方 vanish：{rep['vanish_total']} 条，"
         f"{rep['vanish_per_min']:.1f} 次/分钟", "",
         "## 双口径精确率（完整采样且持续消失 ≥2s 才算 TP）", "",
         "| 口径 | 可判定 | 缺帧剔除 | TP | 空地 | 短复现 | 闪断 | 精确率 | 95% CI |",
         "|---|---|---|---|---|---|---|---|---|",
         f"| 原始事件 | {raw['n']} | {raw['invalid_video']} | {raw['tp']} | {raw['fp_empty']} | "
         f"{raw['fp_short']} | {raw['fp_flicker']} | {raw['precision']:.1%} | "
         f"{raw['ci95'][0]:.1%}–{raw['ci95'][1]:.1%} |",
         f"| 展示提示 | {dis['n']} | {dis['invalid_video']} | {dis['tp']} | {dis['fp_empty']} | "
         f"{dis['fp_short']} | {dis['fp_flicker']} | {dis['precision']:.1%} | "
         f"{dis['ci95'][0]:.1%}–{dis['ci95'][1]:.1%} |", "",
         f"缺帧/截断不可判定 {raw['invalid_video']} 条，不计入精确率分母。", "",
         "## 分区统计（原始事件）", "",
         "| 区域 | 可判定 | 缺帧剔除 | TP | 空地 | 精确率 |", "|---|---|---|---|---|---|"]
    for zone, z in rep["zones"].items():
        L.append(f"| {zone} | {z['n']} | {z['invalid_video']} | {z['tp']} | "
                 f"{z['fp_empty']} | {z['precision']:.1%} |")
    if rep["warnings"]:
        L += ["", "## 提醒", ""] + [f"- {w}" for w in rep["warnings"]]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="消失事件离线验收（SR / ARAM）")
    ap.add_argument("--source", default=None, help="录像路径")
    ap.add_argument("--map", default="aram", help="地图 profile：sr / aram")
    ap.add_argument("--out", default=None, help="输出目录（默认 out/accept/<视频名>）")
    ap.add_argument("--events-json", default=None,
                    help="复用已有事件报告，跳过检测（快速复算）")
    ap.add_argument("--config", default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--roi", default=None)
    ap.add_argument("--roi-json", default=None)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--no-static", action="store_true")
    ap.add_argument("--no-phase-gate", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="只做就绪自检，不跑视频")
    args = ap.parse_args()

    prof = profile(args.map)

    # ---------------------------------------------------------- 就绪自检
    if args.check:
        ok = True
        print(f"地图 profile：{prof['name']}（{prof['key']}）")
        print(f"  迷雾：{'有' if prof['has_fog'] else '无'}　"
              f"消失密度上限：{prof['enemy_vanish_per_min_max']}/分钟")
        try:
            cfg = load_config(args.config)
            det = build_detector(cfg)
            print(f"  配置：OK（检测后端 {getattr(det, 'backend', cfg['detector']['backend'])}）")
        except Exception as exc:                       # noqa: BLE001
            ok = False
            print(f"  配置：FAIL {exc}")
        print(f"  闸门：{'关闭' if args.no_phase_gate else '开启'}")

        if not args.source:
            print("  素材：未指定（--source），仅验证通道本身")
        else:
            p = Path(args.source)
            if not p.exists():
                ok = False
                print(f"  素材：缺失 {p}")
                print("        通道已就绪，把录像放到该路径即可直接跑：")
                print(f"        python tools/vanish_acceptance.py --source {p} --map {prof['key']}")
            else:
                m = _read_video_meta(str(p))
                if not m.get("ok"):
                    ok = False
                    print(f"  素材：无法解码 {p}")
                else:
                    print(f"  素材：OK  {m['width']}x{m['height']}  "
                          f"{m['fps']:.0f}fps  {m['frames']} 帧 "
                          f"({m['frames'] / max(1e-6, m['fps']):.1f}s)")
                    cap = cv2.VideoCapture(str(p))
                    okf, fr = cap.read()
                    cap.release()
                    if okf:
                        roi = resolve_roi(fr, cfg, args.roi_json, args.roi)
                        print(f"  定位：{roi.source} {roi.w}x{roi.h} "
                              f"score={roi.score:.2f}")
        print("就绪" if ok else "未就绪")
        return 0 if ok else 1

    if not args.source and not args.events_json:
        print("需要 --source 或 --events-json")
        return 2

    out_dir = Path(args.out or
                   f"out/accept/{Path(args.source or args.events_json).stem}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------- 事件
    if args.events_json:
        ej = Path(args.events_json)
        rep_events = json.loads(ej.read_text(encoding="utf-8"))
        src = args.source or rep_events.get("video", {}).get("path")
        print(f"[accept] 复用事件：{ej}")
    else:
        src = args.source
        print(f"[accept] 事件回放：{src}")
        rep_events = _run_events(src, out_dir / "events", args)
        ej = Path(rep_events["_json_path"])
        print(f"[accept] 事件：{ej}  ({rep_events['frames_processed']} 帧)")

    if not src:
        print("事件报告里没有视频路径，无法做像素复核")
        return 2

    meta = _read_video_meta(src)
    fps = meta.get("fps") or 30.0
    seconds = rep_events["frames_processed"] / max(1e-6, fps)

    # ---------------------------------------------------------- 审计
    print("[accept] 像素复核（ring 后端独立审计）…")
    r = audit(ej, src)
    rows = r["rows"]
    shown = displayed_ids(ej)
    raw = summarise(rows)
    dis = summarise(rows, shown)
    vanishes = sum(1 for e in rep_events["events"]
                   if e["type"] == "vanish" and e["team"] == "enemy")

    report = {
        "source": src, "map": prof, "events_json": str(ej),
        "backend": rep_events.get("backend"),
        "frames": rep_events["frames_processed"],
        "seconds": round(seconds, 1),
        "vanish_total": vanishes,
        "vanish_per_min": round(vanishes / max(1e-6, seconds) * 60.0, 2),
        "summary": {"raw": raw, "shown": dis},
        "video_audit": r["video_audit"],
        "zones": _by_zone(rows),
        "zones_shown": _by_zone(rows, shown),
        "warnings": warn_if_suspicious(prof, vanishes, seconds),
        "phase_gate": rep_events.get("phase_gate"),
        "engine": {k: rep_events.get("engine", {}).get(k) for k in
                   ("events", "by_type", "suppressed_video_end",
                    "suppressed_phase_exit", "retracted_phase_exit")},
        "criteria": r["criteria"],
        "rows": rows,
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "report.md").write_text(_markdown(report), encoding="utf-8")

    print("=" * 68)
    print(f" {prof['name']} · {Path(src).name}  {seconds:.1f}s  "
          f"敌方 vanish {vanishes}（{report['vanish_per_min']}/分钟）")
    print("=" * 68)
    print(f" 原始事件   可判定={raw['n']:3d}  缺帧剔除={raw['invalid_video']:3d}  "
          f"TP={raw['tp']:3d}  空地={raw['fp_empty']:3d} "
          f"短复现={raw['fp_short']:3d}  闪断={raw['fp_flicker']:3d}  "
          f"精确率={raw['precision']:.1%}")
    print(f" 展示提示   可判定={dis['n']:3d}  缺帧剔除={dis['invalid_video']:3d}  "
          f"TP={dis['tp']:3d}  精确率={dis['precision']:.1%}")
    for w in report["warnings"]:
        print(f" 提醒：{w}")
    print(f" 报告：{out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
