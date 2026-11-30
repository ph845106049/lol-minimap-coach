"""文字提示管线（第三阶段）：复用检测/跟踪/事件，只在末端消费事件。

数据流（算法零改动）::

    录像/屏幕 ──> ROILocator ──> build_detector ──> CentroidTracker
                 ──> EventEngine ──> HintPolicy(保守准入) ──> FloatingHintWindow

HintPolicy 只读事件字段做准入判断，不反喂检测/跟踪/事件；
提示文案由 ``hints.make_hint`` 生成，坐标永不出现在文本里（迷雾合规）。

离线模式产出三类证据（``out/hints/<video>/``）：
- ``hintXX_window.png``   真实悬浮窗口 PrintWindow 截图（不是离屏重绘）
- ``hintXX_desktop.png``  桌面实景截图：录像回放窗口 + 置顶提示窗
- ``hintXX_frame.png``    事件触发帧 + 卡片合成复核图
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .compliance import COMPLIANCE, live_gate
from .hints import HintPolicy
from .overlay import (FloatingHintWindow, card_size, composite, grab_desktop,
                      save_card)

# 合成复核图上提示卡的默认摆放（离线证据用，独立于用户悬浮窗配置）
EVIDENCE_OVERLAY = {
    "position": "top-right", "margin": 28,
    "width": 560, "opacity": 0.95, "font_size": 24,
    "duration_ms": 5000,
    "font_family": "Microsoft YaHei UI",
}
VIDEO_WIN = (60, 60, 960, 540)          # 桌面证据里回放窗口的位置与大小


def _ensure(args, **defaults) -> None:
    for k, v in defaults.items():
        if not hasattr(args, k) or getattr(args, k) is None:
            setattr(args, k, v)


def _seek_frame(path: str, frame_idx: int) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


# ---------------------------------------------------------------- 离线模式

def run_hints(args) -> dict:
    """录像 → 事件流（复用 run_events，零算法改动）→ 提示准入 → 证据输出。"""
    _ensure(args, config=None, backend=None, out=None, roi=None, roi_json=None,
            stride=1, max_frames=0, start=0.0, end=0.0, snap_events=0,
            no_static=False, emit_suppressed=False,
            no_window=False, max_hints=0, evidence_dir=None,
            live=False, confirm_rules_reviewed=False)

    from .config import load_config
    from .events_runner import run_events

    cfg = load_config(args.config)
    if args.backend:
        cfg["detector"]["backend"] = args.backend
    stem = Path(args.source).stem
    out_root = Path(args.out or f"out/hints/{stem}")
    args.out = str(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    rep = run_events(args)

    policy = HintPolicy(cfg)
    hints = policy.update(rep["events"])
    if args.max_hints:
        hints = hints[:int(args.max_hints)]

    win = None
    overlay_cfg = dict(cfg["hints"]["overlay"])
    if not args.no_window:
        # CLI 覆盖项（位置/透明度/字号/时长），未给则用配置文件默认值
        for k, argk in (("position", "overlay_position"),
                        ("opacity", "overlay_opacity"),
                        ("font_size", "overlay_font_size"),
                        ("duration_ms", "overlay_duration_ms")):
            v = getattr(args, argk, None)
            if v is not None:
                overlay_cfg[k] = v
        if getattr(args, "overlay_position", None) is None:
            # 离线证据模式：提示窗悬在回放窗口右上角内侧，等同真实对局用法，
            # 且桌面截图可以只裁窗口区域，不暴露桌面上的其他内容
            hw, hh = card_size(overlay_cfg)
            overlay_cfg["position"] = "custom"
            overlay_cfg["x"] = VIDEO_WIN[0] + VIDEO_WIN[2] - hw - 24
            overlay_cfg["y"] = VIDEO_WIN[1] + 24
        win = FloatingHintWindow(overlay_cfg)

    ev_dir = Path(args.evidence_dir) if args.evidence_dir else out_root / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    records: List[dict] = []

    try:
        for i, hint in enumerate(hints, 1):
            rec = dict(hint)
            frame = _seek_frame(args.source, int(hint["frame"]))

            # 1) 真实悬浮窗口截图（PrintWindow，非离屏重绘）
            if win is not None:
                win.show(hint)
                cap = win.capture()
                if cap is not None:
                    p = ev_dir / f"hint{i:02d}_window.png"
                    cv2.imwrite(str(p), cap)
                    rec["evidence_window"] = str(p)

            # 2) 桌面实景：回放窗口显示触发帧 + 置顶提示窗，一起截屏
            if win is not None and frame is not None:
                disp = cv2.resize(frame, (VIDEO_WIN[2], VIDEO_WIN[3]))
                cv2.namedWindow("LoL minimap text hints - replay",
                                cv2.WINDOW_AUTOSIZE)
                cv2.moveWindow("LoL minimap text hints - replay",
                               VIDEO_WIN[0], VIDEO_WIN[1])
                cv2.imshow("LoL minimap text hints - replay", disp)
                cv2.waitKey(1)
                time.sleep(0.15)          # 给合成器留出上屏时间
                hw, hh = card_size(win.cfg)
                hx, hy = win._xy(hw, hh)
                x0 = max(0, VIDEO_WIN[0] - 10)
                y0 = max(0, VIDEO_WIN[1] - 44)   # 带上回放窗口标题栏
                x1 = VIDEO_WIN[0] + VIDEO_WIN[2] + 10
                y1 = VIDEO_WIN[1] + VIDEO_WIN[3] + 10
                desktop = grab_desktop()
                crop = desktop[y0:min(desktop.shape[0], y1),
                               x0:min(desktop.shape[1], x1)]
                p = ev_dir / f"hint{i:02d}_desktop.png"
                cv2.imwrite(str(p), crop)
                rec["evidence_desktop"] = str(p)
                cv2.destroyWindow("LoL minimap text hints - replay")

            # 3) 事件触发帧 + 卡片合成复核图（固定摆放，便于并排比较）
            if frame is not None:
                p = ev_dir / f"hint{i:02d}_frame.png"
                cv2.imwrite(str(p), composite(frame, hint, EVIDENCE_OVERLAY))
                rec["evidence_frame"] = str(p)

            p = ev_dir / f"hint{i:02d}_card.png"
            save_card(p, hint, EVIDENCE_OVERLAY)
            rec["evidence_card"] = str(p)
            records.append(rec)
            print(f"[hints] {i}/{len(hints)}  {hint['lines'][0]}  "
                  f"{hint['zone']}  conf={hint['confidence']:.2f}")
    finally:
        if win is not None:
            win.close()

    report = {
        "mode": "offline",
        "source": args.source,
        "backend": rep.get("backend"),
        "video": rep["video"],
        "frames_processed": rep["frames_processed"],
        "compliance": COMPLIANCE,
        "overlay": overlay_cfg if win is not None else cfg["hints"]["overlay"],
        "policy_summary": policy.summary(),
        "engine": rep.get("engine"),
        "selfcheck": rep.get("selfcheck"),
        "events_csv": rep["_csv_path"],
        "events_json": rep["_json_path"],
        "hints_total": len(hints),
        "hints": records,
    }
    jp = out_root / "hints_report.json"
    jp.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    report["_json_path"] = str(jp)
    return report


# ---------------------------------------------------------------- 实时模式

class ScreenSource:
    """GDI 屏幕位图复制的只读帧源；不接触任何进程。"""

    def __init__(self, region=None, fps: float = 10.0):
        self.region = region
        self.fps = float(fps)
        self._t0 = time.monotonic()

    def read(self):
        target = (time.monotonic() - self._t0) * self.fps
        time.sleep(max(0.0, (int(target) + 1) / self.fps -
                       (time.monotonic() - self._t0)))
        return grab_desktop(self.region), 0.0

    def release(self) -> None:
        pass

    def info(self) -> dict:
        return {"kind": "screen", "region": self.region, "fps": self.fps}


def run_live_hints(args) -> dict:
    """实时屏幕模式。三重合规闸门全过才允许启动（见 compliance.live_gate）。"""
    _ensure(args, config=None, region=None, live_fps=10.0,
            confirm_rules_reviewed=False)

    from .capture import ROILocator, resolve_roi
    from .config import load_config
    from .detector import build_detector
    from .events import EventEngine
    from .static_filter import StaticSuppressor
    from .tracker import CentroidTracker

    cfg = load_config(args.config)
    live_gate(True, args.confirm_rules_reviewed, cfg)

    src = ScreenSource(args.region, float(args.live_fps))
    locator = ROILocator(cfg, every=int(cfg["roi"].get("relocate_every", 45)),
                         min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    detector = build_detector(cfg)
    tracker = CentroidTracker(cfg)
    sf = cfg["detector"].get("static_filter", {})
    suppressor = StaticSuppressor(
        cell=int(sf.get("cell", 16)), static_frames=int(sf.get("static_frames", 75)),
        jitter=float(sf.get("jitter", 8.0)), gap_reset=int(sf.get("gap_reset", 15))) \
        if sf.get("enabled", True) else None
    policy = HintPolicy(cfg)
    win = FloatingHintWindow(cfg["hints"]["overlay"])

    fixed_roi = None
    engine = None
    fps = src.fps
    idx = 0
    seconds = float(getattr(args, "live_seconds", 0) or 0)
    shown = 0
    report = {"mode": "live", "compliance": COMPLIANCE,
              "policy_summary": None, "hints_total": 0}
    try:
        t_end = time.monotonic() + seconds if seconds > 0 else None
        while True:
            frame, _ = src.read()
            idx += 1
            if fixed_roi is None:
                fixed_roi = resolve_roi(frame, cfg, None, None)
                engine = EventEngine(cfg, fixed_roi.w, fixed_roi.h, fps)
                print(f"[live] ROI ({fixed_roi.x},{fixed_roi.y}) "
                      f"{fixed_roi.w}x{fixed_roi.h} score={fixed_roi.score:.2f}")
            roi = locator.update(frame, idx) if cfg["roi"]["mode"] != "fixed" \
                else fixed_roi
            crop = roi.crop(frame)
            dets = detector.detect(crop)
            if suppressor is not None:
                dets = suppressor.filter(dets, idx)
            tracks = tracker.update(dets, idx)
            evs = engine.update(tracks, idx)
            for hint in policy.update(evs):
                win.show(hint)
                shown += 1
            if idx % fps == 0:
                print(f"\r[live] {idx} 帧  提示 {shown}", end="", flush=True)
            if t_end is not None and time.monotonic() >= t_end:
                break
    finally:
        print()
        src.release()
        win.close()
    engine.flush() if engine is not None else None
    if engine is not None:
        engine.finalize()
        policy.update(engine.events())
    report["policy_summary"] = policy.summary()
    report["hints_total"] = shown
    return report


# ---------------------------------------------------------------- 汇报打印

def print_hints_report(rep: dict) -> None:
    ps = rep["policy_summary"]
    print("=" * 66)
    tag = "实时屏幕" if rep.get("mode") == "live" else "录像离线"
    print(f" 文字提示层 · {tag}  {Path(rep['source'] if 'source' in rep else 'screen').name}")
    print("=" * 66)
    if rep.get("mode") == "offline":
        sc = rep.get("selfcheck") or {}
        print(f" 素材      {rep['frames_processed']} 帧  后端 {rep.get('backend')}")
        print(f" 事件流    {rep.get('engine', {}).get('events', 0)} 条"
              f"（消失 {rep.get('engine', {}).get('by_type', {}).get('vanish', 0)}）"
              f"  迷雾合规 {'PASS' if sc.get('fog_compliant') else 'FAIL'}")
    by = {k: v for k, v in ps.items() if k.startswith("filtered_") or k == "shown"}
    print(f" 准入      敌方消失 {ps.get('enemy_vanish_seen', 0)} → 展示 "
          f"{ps.get('shown', 0)}（展示率 {ps.get('display_rate', 0):.1%}）")
    print(" 过滤      " + "  ".join(f"{k.split('_', 1)[1]}={v}" for k, v in sorted(by.items())
                                    if k != "shown"))
    for h in rep.get("hints", []):
        print(f"  · t={h['t_ms'] / 1000:.1f}s  {h['zone']}  "
              f"conf={h['confidence']:.2f}  {h['lines'][3]}")
        if h.get("evidence_desktop"):
            print(f"    截图 {h['evidence_desktop']}")
    print("=" * 66)
