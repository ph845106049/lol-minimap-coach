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
from .gamephase import GamePhaseGate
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


class PhaseEventBuffer:
    """对局退出观察窗内的事件缓冲，防止伪 vanish 先弹到浮层再被撤销。

    闸门只是疑似退出时暂存；恢复对局则按原顺序释放，确认退出则丢弃。
    这不改检测或事件判定，只把浮层消费推迟到画面状态可信之后。
    """

    def __init__(self):
        self._pending: List[dict] = []
        self.dropped_phase_exit = 0
        self.released_after_recovery = 0

    def update(self, events: List[dict], in_game: bool,
               exit_pending: bool) -> List[dict]:
        if not in_game:
            self.dropped_phase_exit += len(self._pending)
            self._pending.clear()
            return []                     # 非对局画面不消费任何事件
        if exit_pending:
            self._pending.extend(events)
            return []
        ready = self._pending + list(events)
        self.released_after_recovery += len(self._pending)
        self._pending.clear()
        return ready

    def reset(self) -> None:
        self._pending.clear()

    def summary(self) -> dict:
        return {"pending": len(self._pending),
                "dropped_phase_exit": self.dropped_phase_exit,
                "released_after_recovery": self.released_after_recovery}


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
            win.poll()  # 每帧必 poll：泵消息 + 到期隐藏，否则提示永不关闭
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


# ---------------------------------------------------------------- 连续回放模式

def run_replay_hints(args) -> dict:
    """完整录像连续回放：检测/事件/提示全部按视频时间轴实时驱动。

    与离线模式（``run_hints``）的区别：
    - 离线模式先跑完全片再逐条补截图，悬浮窗只是取证道具；
    - 回放模式逐帧消费事件，提示在事件发生的视频时刻**立即弹出**，
      并按 wall-clock 时长自动消失（每帧 ``win.poll()``），
      与真实对局中的使用方式一致。

    同时对每帧做过期审计：提示 ``expires_at`` 到点后若窗口仍可见，
    记一次 ``expiry_violation``——这是「poll 是否被持续调用」的直接证据。
    """
    _ensure(args, config=None, backend=None, out=None, roi=None, roi_json=None,
            stride=1, max_frames=0, start=0.0, end=0.0, speed=0.0,
            no_window=False, max_hints=0, evidence_dir=None,
            no_display=False, monitor_interval=5.0, repeat=1, min_seconds=0.0)
    from .capture import ROILocator, VideoSource, resolve_roi
    from .config import load_config
    from .detector import build_detector
    from .events import EventEngine
    from .static_filter import StaticSuppressor
    from .sysmon import ResourceMonitor
    from .tracker import CentroidTracker

    cfg = load_config(args.config)
    if args.backend:
        cfg["detector"]["backend"] = args.backend
    stem = Path(args.source).stem
    out_root = Path(args.out or f"out/replay/{stem}")
    out_root.mkdir(parents=True, exist_ok=True)

    src = VideoSource(args.source)
    locator = ROILocator(cfg, every=int(cfg["roi"].get("relocate_every", 45)),
                         min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    detector = build_detector(cfg)
    tracker = CentroidTracker(cfg)
    sf = cfg["detector"].get("static_filter", {})
    suppressor = StaticSuppressor(
        cell=int(sf.get("cell", 16)), static_frames=int(sf.get("static_frames", 75)),
        jitter=float(sf.get("jitter", 8.0)), gap_reset=int(sf.get("gap_reset", 15))) \
        if sf.get("enabled", True) else None
    gate = GamePhaseGate(cfg)
    policy = HintPolicy(cfg)
    phase_events = PhaseEventBuffer()

    overlay_cfg = dict(cfg["hints"]["overlay"])
    for k, argk in (("position", "overlay_position"),
                    ("opacity", "overlay_opacity"),
                    ("font_size", "overlay_font_size"),
                    ("duration_ms", "overlay_duration_ms")):
        v = getattr(args, argk, None)
        if v is not None:
            overlay_cfg[k] = v
    win = None if args.no_window else FloatingHintWindow(overlay_cfg)

    monitor = ResourceMonitor(out_root / "resources.jsonl",
                              interval=float(args.monitor_interval))
    monitor.start()

    if args.roi:
        cfg["roi"]["mode"] = "fixed"
    fixed_roi = None
    engine: Optional[EventEngine] = None
    fps = src.fps
    speed = float(args.speed) if args.speed and args.speed > 0 else 1.0
    pace = speed > 0
    start_s = float(args.start or 0)
    end_s = float(args.end or 0)
    if start_s > 0:
        src.cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
        gate.reset_content()
    idx = int(start_s * fps) - 1
    t_wall0 = time.perf_counter()
    t_pass0, idx_pass0 = t_wall0, idx

    hints_shown: List[dict] = []
    expiry_violations = 0
    lat = {"det": [], "frame": []}
    roi_sizes: List[int] = []
    processed = skipped_phase = 0
    was_in_game = False
    phase_exit_overlay_hides = 0
    passes = 0
    ev_dir = Path(args.evidence_dir) if args.evidence_dir else out_root / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    repeat = max(1, int(args.repeat))
    min_seconds = float(args.min_seconds or 0)
    t_first_frame = None
    evidence_every = float(getattr(args, "evidence_every", 0) or 0)
    t_last_ev = time.perf_counter()
    snap_i = 0

    try:
        while True:
            frame, _rd = src.read()
            if frame is None:
                # 片尾：按 --repeat / --min-seconds 决定是否重放（长时稳定性跑）
                elapsed = time.perf_counter() - t_wall0
                passes += 1
                if passes < repeat or (min_seconds and elapsed < min_seconds):
                    if engine is not None:
                        engine.flush(note="video_end", suppress=True)
                        engine.finalize()
                    src.cap.set(cv2.CAP_PROP_POS_FRAMES,
                                int(start_s * fps) if start_s else 0)
                    gate.reset_content()
                    tracker = CentroidTracker(cfg)
                    policy.reset_stream()   # 视频时间轴归零，冷却/移动记忆必须清
                    phase_events.reset()
                    engine = EventEngine(cfg, fixed_roi.w, fixed_roi.h, fps) \
                        if fixed_roi is not None else None
                    idx = int(start_s * fps) - 1
                    t_pass0, idx_pass0 = time.perf_counter(), idx
                    was_in_game = False
                    continue
                break
            if t_first_frame is None:
                t_first_frame = time.perf_counter()
            idx += 1
            if end_s and idx / max(1e-6, fps) > end_s:
                break
            if (idx - int(start_s * fps)) % max(1, int(args.stride)):
                continue
            if args.max_frames and processed >= int(args.max_frames):
                break
            processed += 1

            # 视频时间轴 pacing：按视频时刻推进，而不是能跑多快跑多快
            if pace:
                vt = (idx - idx_pass0) / max(1e-6, fps)
                target = t_pass0 + vt / speed
                delay = target - time.perf_counter()
                if delay > 0:
                    # 分段 sleep，期间持续 poll，保证提示按时消失
                    while time.perf_counter() < target:
                        if win is not None:
                            win.poll()
                        time.sleep(min(0.004, max(0.0005,
                                       target - time.perf_counter())))

            t0 = time.perf_counter()
            if fixed_roi is None:
                fixed_roi = resolve_roi(frame, cfg,
                                        getattr(args, "roi_json", None),
                                        getattr(args, "roi", None))
                engine = EventEngine(cfg, fixed_roi.w, fixed_roi.h, fps)
            roi = locator.update(frame, idx) if cfg["roi"]["mode"] != "fixed" \
                else fixed_roi

            in_game = gate.update(frame, roi)
            if in_game and gate.exit_pending:
                if engine is not None:
                    engine.begin_phase_exit(idx * 1000.0 / max(1e-6, fps))
            elif in_game:
                if engine is not None:
                    engine.cancel_phase_exit()
            elif was_in_game:
                # 确认退出对局：撤销迟滞窗口内的伪消失并收尾，避免把
                # 「切到结算画面」当成英雄消失推到悬浮窗上。
                if engine is not None:
                    engine.retract_phase_exit()
                    engine.flush(idx, note="phase_exit", suppress=True)
                if win is not None and win.visible:
                    # 已存在的卡片也不能留到结算画面上。
                    win.hide()
                    phase_exit_overlay_hides += 1
                was_in_game = False
            if in_game:
                was_in_game = True
            if not in_game:
                # 非对局画面：不喂检测，tracker 靠 gap 自然清空
                skipped_phase += 1
                dets = []
            else:
                crop = roi.crop(frame)
                roi_sizes.append(int(min(roi.w, roi.h)))
                dets = detector.detect(crop)
                if suppressor is not None:
                    dets = suppressor.filter(dets, idx)
            t1 = time.perf_counter()

            tracks = tracker.update(dets, idx)
            evs = engine.update(tracks, idx) if engine is not None else []
            # 疑似退出期间先不交给提示策略；确认退出会在这里清空，恢复才释放。
            evs = phase_events.update(evs, in_game, gate.exit_pending)
            for hint in policy.update(evs):
                if args.max_hints and len(hints_shown) >= int(args.max_hints):
                    break
                if win is not None:
                    win.show(hint)
                hints_shown.append({**hint,
                                    "wall_t": round(time.perf_counter() - t_wall0, 2)})
                if win is not None:
                    cap = win.capture()
                    if cap is not None:
                        cv2.imwrite(str(ev_dir /
                                        f"hint{len(hints_shown):02d}_window.png"),
                                    cap)
            if win is not None:
                was_visible = win.visible
                win.poll()
                if was_visible and win.visible and \
                        time.monotonic() > win.expires_at + 0.25:
                    expiry_violations += 1
            t2 = time.perf_counter()
            lat["det"].append((t1 - t0) * 1000)
            lat["frame"].append((t2 - t0) * 1000)

            if not args.no_display:
                disp = frame
                if win is not None and win.visible and win.hint is not None:
                    disp = composite(frame, win.hint, EVIDENCE_OVERLAY)
                cv2.imshow("LoL minimap text hints - replay", disp)
                cv2.waitKey(1)

            if processed % 300 == 0:
                print(f"\r[replay] {processed} 帧  提示 {len(hints_shown)}  "
                      f"gate={'IN' if gate.in_game else 'OUT'}", end="",
                      flush=True)

            # 周期性证据：长跑时证明悬浮窗仍在正常工作（不依赖 hint 触发）
            if evidence_every > 0 and win is not None and \
                    time.perf_counter() - t_last_ev >= evidence_every and \
                    win.visible:
                t_last_ev = time.perf_counter()
                snap_i += 1
                hw, hh = card_size(win.cfg)
                hx, hy = win._xy(hw, hh)
                shot = grab_desktop((max(0, hx - 8), max(0, hy - 8),
                                     hw + 16, hh + 16))
                cv2.imwrite(str(ev_dir /
                                f"periodic_{snap_i:02d}_{int(time.perf_counter() - t_wall0)}s.png"),
                            shot)
    finally:
        print()
        monitor.stop()
        src.release()
        if win is not None:
            win.close()
        cv2.destroyAllWindows()

    if engine is not None:
        # 正常片尾同样不是英雄消失；重复回放分支此前已显式抑制。
        engine.flush(note="video_end", suppress=True)
        engine.finalize()

    def _stats(v):
        a = np.asarray(v, dtype=np.float64) if v else np.zeros(1)
        return {"mean": round(float(a.mean()), 2),
                "p95": round(float(np.percentile(a, 95)), 2),
                "max": round(float(a.max()), 2)}

    report = {
        "mode": "replay",
        "source": args.source,
        "backend": getattr(detector, "backend", "bg"),
        "video": src.info(),
        "frames_processed": processed,
        "frames_skipped_phase": skipped_phase,
        "passes": max(1, passes),
        "speed": speed,
        "wall_seconds": round(time.perf_counter() - t_wall0, 2),
        "compliance": COMPLIANCE,
        "overlay": overlay_cfg,
        "gate": gate.summary(),
        "policy_summary": policy.summary(),
        "engine": engine.summary() if engine is not None else {},
        "hints_total": len(hints_shown),
        "hints": hints_shown,
        "overlay_stats": ({
            "show_count": win.show_count,
            "expire_count": win.expire_count,
            "expiry_violations": expiry_violations,
            "phase_exit_hides": phase_exit_overlay_hides,
            "phase_event_buffer": phase_events.summary(),
        } if win is not None else None),
        "latency_ms": {"detect": _stats(lat["det"]),
                       "frame": _stats(lat["frame"])},
        "resources": monitor.summary(),
        "roi": {"size_min": int(min(roi_sizes)) if roi_sizes else 0,
                "size_max": int(max(roi_sizes)) if roi_sizes else 0},
    }
    jp = out_root / "replay_report.json"
    jp.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                  encoding="utf-8")
    report["_json_path"] = str(jp)
    return report


# ---------------------------------------------------------------- 汇报打印

def print_hints_report(rep: dict) -> None:
    ps = rep["policy_summary"]
    print("=" * 66)
    mode = rep.get("mode")
    tag = {"live": "实时屏幕", "replay": "连续回放"}.get(mode, "录像离线")
    src_name = Path(rep['source']).name if 'source' in rep else 'screen'
    print(f" 文字提示层 · {tag}  {src_name}")
    print("=" * 66)
    if mode == "offline":
        sc = rep.get("selfcheck") or {}
        print(f" 素材      {rep['frames_processed']} 帧  后端 {rep.get('backend')}")
        print(f" 事件流    {rep.get('engine', {}).get('events', 0)} 条"
              f"（消失 {rep.get('engine', {}).get('by_type', {}).get('vanish', 0)}）"
              f"  迷雾合规 {'PASS' if sc.get('fog_compliant') else 'FAIL'}")
    if mode == "replay":
        g = rep.get("gate", {})
        ov = rep.get("overlay_stats") or {}
        print(f" 素材      {rep['frames_processed']} 帧"
              f"（非对局画面跳过 {rep.get('frames_skipped_phase', 0)}）"
              f"  后端 {rep.get('backend')}")
        print(f" 对局闸门  进入 {g.get('entered', 0)} 次 / 退出 {g.get('exited', 0)} 次"
              f"  拒绝明细 "
              + " ".join(f"{k.split('reject_')[1]}={v}" for k, v in
                         sorted(g.items()) if k.startswith("reject_")))
        print(f" 悬浮窗    弹出 {ov.get('show_count', 0)} / 到期关闭 "
              f"{ov.get('expire_count', 0)} / 过期违规 "
              f"{ov.get('expiry_violations', 0)}")
        lat = rep.get("latency_ms", {})
        if lat.get("frame"):
            print(f" 延迟      检测 {lat['detect']['mean']:.1f}ms/"
                  f"帧(p95 {lat['detect']['p95']:.1f})  整帧 "
                  f"{lat['frame']['mean']:.1f}ms(p95 {lat['frame']['p95']:.1f})")
        res = rep.get("resources", {})
        if res.get("cpu_pct"):
            print(f" 资源      CPU 均值 {res['cpu_pct']['mean']:.1f}%"
                  f"(峰值 {res['cpu_pct']['max']:.1f}%)  "
                  f"内存 {res['rss_mb']['mean']:.0f}MB"
                  f"(峰值 {res['rss_mb']['max']:.0f}MB)"
                  + (f"  GPU {res['gpu_util_pct']['mean']:.0f}%"
                     if res.get("gpu_util_pct") else ""))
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
