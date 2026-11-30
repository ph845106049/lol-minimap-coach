"""第二阶段：事件引擎离线回放。

把「视频 → ROI → 检测 → 跟踪 → 事件」串起来，产出结构化 events.csv。
**只读像素、离线跑文件**，不碰游戏进程，不做任何操作注入。

本模块不做识别算法的任何改动：检测器与跟踪器原样复用第一阶段实现。
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .capture import ROILocator, VideoSource, resolve_roi
from .config import load_config
from .detector import build_detector
from .events import CSV_FIELDS, VANISH, EventEngine, write_events_csv
from .gamephase import GamePhaseGate
from .metrics import Meter
from .static_filter import StaticSuppressor
from .tracker import CentroidTracker

# 事件配色（BGR）
C_APPEAR = (90, 220, 90)
C_VANISH = (70, 70, 235)
C_MOVE = (60, 200, 250)


# ---------------------------------------------------------------- 绘图

def _draw_events(crop: np.ndarray, dets: List, evs: List[dict],
                 scale: float = 4.0) -> np.ndarray:
    """把「本帧检测」和「本帧事件」画在小地图放大图上。"""
    h, w = crop.shape[:2]
    img = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    for d in dets:
        p1 = (int(d.x * scale - 9), int(d.y * scale - 9))
        p2 = (int(d.x * scale + 9), int(d.y * scale + 9))
        col = C_VANISH if d.team == "enemy" else (200, 200, 90)
        cv2.rectangle(img, p1, p2, col, 1, cv2.LINE_AA)

    for e in evs:
        if e["type"] == "move":
            p1 = (int(e["from_x"] * scale), int(e["from_y"] * scale))
            p2 = (int(e["to_x"] * scale), int(e["to_y"] * scale))
            cv2.arrowedLine(img, p1, p2, C_MOVE, 2, cv2.LINE_AA, tipLength=0.25)
            cv2.circle(img, p2, 5, C_MOVE, -1, cv2.LINE_AA)
            continue
        x, y = int(e["x"] * scale), int(e["y"] * scale)
        if e["type"] == "appear":
            cv2.circle(img, (x, y), int(14 * scale / 2), C_APPEAR, 2, cv2.LINE_AA)
            tag = f"S{e['slot_id']} {e['team'][:1].upper()}"
        else:  # vanish：画叉 + last_seen 虚线框，明确「这是最后看到的位置」
            cv2.drawMarker(img, (x, y), C_VANISH, cv2.MARKER_TILTED_CROSS,
                           int(11 * scale / 2), 2, cv2.LINE_AA)
            r = int(12 * scale / 2)
            cv2.rectangle(img, (x - r, y - r), (x + r, y + r), C_VANISH, 1,
                          cv2.LINE_AA)
            tag = f"LOST S{e['slot_id']}"
        ty = max(14, y - int(9 * scale / 2) - 6)
        cv2.putText(img, tag, (max(2, x - 10), ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, tag, (max(2, x - 10), ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return img


ZONE_EN = {"上路": "TOP", "中路": "MID", "下路": "BOT", "上半野区": "UP-JG",
           "下半野区": "LOW-JG", "左下基地": "BASE-BL", "右上基地": "BASE-TR",
           "未知区域": "?"}


def _timeline_png(events: List[dict], path: Path, total_ms: float,
                  title: str = "") -> bool:
    """画 slot 时间线：每行一个英雄存在段，标出 appear / move / vanish。

    这张图是验收时最直观的证据：一眼能看出哪段时间有敌人、什么时候消失，
    也能看出事件是否在刷屏。X 轴按事件**实际发生的时间范围**取，而不是从
    0 开始——用 --start 跳过头几十秒时，事件全在 60s 之后，按 0 起画会全挤
    在右边（第一版就是这个 bug）。
    """
    if not events:
        return False
    spans: Dict[int, List[float]] = {}
    for e in events:
        lo, hi = spans.get(e["slot_id"], [1e18, -1e18])
        spans[e["slot_id"]] = [min(lo, e["t_start_ms"]), max(hi, e["t_end_ms"])]
    slots = sorted(spans)
    if not slots:
        return False

    t_lo = min(s[0] for s in spans.values())
    t_hi = max(max(s[1] for s in spans.values()),
               max(e["t_ms"] for e in events))
    if t_hi - t_lo < 1.0:
        t_hi = t_lo + 1000.0
    margin = (t_hi - t_lo) * 0.03
    t_lo -= margin
    t_hi += margin

    pad_l, pad_r, pad_t, row_h, pad_b = 150, 132, 54, 26, 40
    width = 1240
    height = pad_t + row_h * len(slots) + pad_b
    img = np.full((height, width, 3), 252, np.uint8)
    plot_w = width - pad_l - pad_r

    def X(ms: float) -> int:
        return int(pad_l + plot_w * (ms - t_lo) / max(1.0, t_hi - t_lo))

    cv2.putText(img, title or "Event timeline", (12, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.56, (25, 25, 25), 1, cv2.LINE_AA)
    cv2.line(img, (12, 32), (34, 32), C_APPEAR, 3, cv2.LINE_AA)
    cv2.putText(img, "appear", (38, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (90, 90, 90), 1, cv2.LINE_AA)
    cv2.rectangle(img, (100, 29), (108, 35), C_MOVE, -1)
    cv2.putText(img, "move", (113, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (90, 90, 90), 1, cv2.LINE_AA)
    cv2.drawMarker(img, (170, 32), C_VANISH, cv2.MARKER_TRIANGLE_DOWN, 9, 2)
    cv2.putText(img, "vanish (at last-seen position)", (180, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 90, 90), 1, cv2.LINE_AA)

    # 时间刻度
    for k in range(0, 11):
        x = pad_l + int(plot_w * k / 10)
        cv2.line(img, (x, pad_t - 8), (x, height - pad_b + 6), (228, 228, 228), 1)
        cv2.putText(img, f"{(t_lo + (t_hi - t_lo) * k / 10) / 1000:.1f}s",
                    (x - 16, height - pad_b + 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (140, 140, 140), 1, cv2.LINE_AA)

    by_slot: Dict[int, List[dict]] = defaultdict(list)
    for e in events:
        by_slot[e["slot_id"]].append(e)

    for i, sid in enumerate(slots):
        y = pad_t + i * row_h + row_h // 2
        lo, hi = spans[sid]
        es = by_slot[sid]
        team = es[0]["team"]
        cv2.putText(img, f"S{sid} {team[:1].upper()}", (10, y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (70, 70, 70), 1, cv2.LINE_AA)
        # 可见区间底色
        cv2.line(img, (X(lo), y), (X(hi), y), (208, 208, 208), 6, cv2.LINE_AA)
        for e in es:
            x = X(e["t_ms"])
            if e["type"] == "appear":
                cv2.circle(img, (x, y), 4, C_APPEAR, -1, cv2.LINE_AA)
            elif e["type"] == "vanish":
                cv2.drawMarker(img, (x, y), C_VANISH, cv2.MARKER_TRIANGLE_DOWN, 9, 2)
            elif e["type"] == "move":
                cv2.rectangle(img, (x - 2, y - 3), (x + 2, y + 3), C_MOVE, -1)
        # 行末摘要：区域 + 寿命 + 位移
        life = max(e["duration_ms"] for e in es) / 1000.0
        span = max(
            max(abs(float(a.get("x", 0)) - float(b.get("x", 0))),
                abs(float(a.get("y", 0)) - float(b.get("y", 0))))
            for a in es for b in es)
        note = ZONE_EN.get(es[0]["zone"], "?")
        cv2.putText(img, f"{note:6s} {life:5.1f}s  span {span:4.1f}px",
                    (pad_l + plot_w + 10, y + 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.36, (120, 120, 120), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(path), img))


# ---------------------------------------------------------------- 自检

def _selfcheck(events: List[dict], eng: EventEngine, total_ms: float) -> dict:
    """事件自洽性检查。这些不是「准不准」，而是「内部有没有自相矛盾」。

    迷雾合规放在第一条：任何事件都不能声称自己是当前位置估计。
    """
    n = len(events)
    appear = sum(1 for e in events if e["type"] == "appear")
    van = [e for e in events if e["type"] == VANISH]
    moves = [e for e in events if e["type"] == "move"]

    bad_basis = sum(1 for e in events if e["pos_basis"] != "last_seen")
    # 同一 slot 的 appear 次数：重连机制生效时应恒为 1
    ap_by_slot = Counter(e["slot_id"] for e in events if e["type"] == "appear")
    dup_slots = sum(1 for c in ap_by_slot.values() if c > 1)

    ages = [e["age_since_last_seen_ms"] for e in van]
    gap_cfg = float(eng.cfg.get("vanish_gap_ms", 700))
    # vanish 的时刻应该刚好越过阈值（含最后一帧的量化误差）
    age_ok = sum(1 for a in ages if gap_cfg - 60 <= a <= gap_cfg + 2000)

    secs = max(1e-3, total_ms / 1000.0)
    return {
        "pos_basis_violations": bad_basis,
        "fog_compliant": bad_basis == 0,
        "slots_with_multiple_appear": dup_slots,
        "appear_per_slot": round(appear / max(1, len(ap_by_slot)), 3),
        "vanish_per_appear": round(len(van) / max(1, appear), 3),
        "vanish_age_within_band": round(age_ok / max(1, len(ages)), 3) if ages else None,
        "events_total": n,
        "events_per_second": round(n / secs, 3),
        "events_per_minute": round(n / secs * 60.0, 2),
        "move_share": round(len(moves) / max(1, n), 3),
        "dur_s": round(secs, 1),
    }


# ---------------------------------------------------------------- 主流程

def run_events(args, on_events=None, on_tick=None) -> dict:
    """运行事件管线。

    ``on_events(events, frame, crop, frame_idx)`` 和 ``on_tick(...)`` 是可选的
    只读观察钩子，供文字悬浮窗复用同一条检测/跟踪/事件链路；钩子不返回值，
    也无法改变 detector、tracker 或 EventEngine 的状态。
    """
    cfg = load_config(args.config)
    if getattr(args, "backend", None):
        cfg["detector"]["backend"] = args.backend
    out_root = Path(getattr(args, "out", None) or Path(cfg["output"]["dir"]) / "events")
    out_root.mkdir(parents=True, exist_ok=True)
    stem = Path(args.source).stem
    snap_dir = out_root / f"{stem}_snaps"
    if getattr(args, "snap_events", 0):
        snap_dir.mkdir(parents=True, exist_ok=True)

    src = VideoSource(args.source)
    locator = ROILocator(cfg, every=int(cfg["roi"].get("relocate_every", 45)),
                         min_iou=float(cfg["roi"].get("relocate_min_iou", 0.55)))
    detector = build_detector(cfg)
    tracker = CentroidTracker(cfg)
    sf = cfg["detector"].get("static_filter", {})
    suppressor = None
    if sf.get("enabled", True) and not getattr(args, "no_static", False):
        suppressor = StaticSuppressor(cell=int(sf.get("cell", 16)),
                                      static_frames=int(sf.get("static_frames", 75)),
                                      jitter=float(sf.get("jitter", 8.0)),
                                      gap_reset=int(sf.get("gap_reset", 15)))

    if getattr(args, "roi", None):
        cfg["roi"]["mode"] = "fixed"
    fixed_roi = None
    engine: Optional[EventEngine] = None
    gate_cfg = dict(cfg.get("phase_gate") or {})
    if getattr(args, "no_phase_gate", False):
        gate_cfg["enabled"] = False
    gate = GamePhaseGate({"phase_gate": gate_cfg})
    was_in_game = False

    m_det, m_track, m_all = Meter(), Meter(), Meter()
    stride = max(1, int(getattr(args, "stride", 1) or 1))
    max_frames = int(getattr(args, "max_frames", 0) or 0)
    start_s = float(getattr(args, "start", 0) or 0)
    end_s = float(getattr(args, "end", 0) or 0)
    if start_s > 0:
        src.cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    idx = int(start_s * src.fps) - 1

    roi_sizes: List[int] = []
    processed = 0
    snap_budget = int(getattr(args, "snap_events", 0) or 0)
    snap_taken: Counter = Counter()
    bad_roi_frames = 0
    t_wall = time.perf_counter()

    while True:
        frame, _read_ms = src.read()
        if frame is None:
            break
        idx += 1
        if end_s and idx / max(1e-6, src.fps) > end_s:
            break
        if (idx - int(start_s * src.fps)) % stride:
            continue
        if max_frames and processed >= max_frames:
            break
        processed += 1

        t0 = time.perf_counter()
        if fixed_roi is None:
            fixed_roi = resolve_roi(frame, cfg, getattr(args, "roi_json", None),
                                    getattr(args, "roi", None))
            engine = EventEngine(cfg, fixed_roi.w, fixed_roi.h, src.fps)
        roi = locator.update(frame, idx) if cfg["roi"]["mode"] != "fixed" else fixed_roi
        crop = roi.crop(frame)

        # 非对局画面闸门：选人/大厅/加载/结算时定位器会把别的方形 UI 认成
        # 小地图（实测 score=1.00），检测结果全是垃圾。闸门关闭期间不喂检测。
        in_game = gate.update(frame, roi)
        if in_game and gate.exit_pending:
            # 疑似正在退出（结算画面已出现但闸门尚未确认）：开观察窗，
            # 窗口内若冒出 vanish，等闸门确认后一并撤销。
            engine.begin_phase_exit(idx * 1000.0 / max(1e-6, src.fps))
        elif in_game:
            engine.cancel_phase_exit()
        if was_in_game and not in_game:
            # 确认退出对局：撤销观察窗内的伪消失，再把残留 slot 以 phase_exit
            # 收尾（同样不进事件流）——英雄没有消失，是对局结束了。
            engine.retract_phase_exit()
            engine.flush(idx, note="phase_exit", suppress=True)
            was_in_game = False
        elif in_game:
            was_in_game = True

        # ROI 突变防护：画面切走（回放结束、切到浏览器、开商店）时定位器会把
        # 别的方形 UI 认成小地图（实测把聊天记录框认成 363px 小地图，score=1.0）。
        # 这时检测结果全是垃圾，宁可喂空列表让 tracker 自然 gap，也不能污染事件流。
        roi_ok = in_game
        if len(roi_sizes) >= 15:
            med = float(np.median(roi_sizes[-90:]))
            if med > 0 and abs(min(roi.w, roi.h) - med) > 0.12 * med:
                roi_ok = False
                bad_roi_frames += 1
        if roi_ok:
            roi_sizes.append(int(min(roi.w, roi.h)))
            dets = detector.detect(crop)
            if suppressor is not None:
                dets = suppressor.filter(dets, idx)
        else:
            dets = []

        t1 = time.perf_counter()
        tracks = tracker.update(dets, idx)
        evs = engine.update(tracks, idx)
        if on_events is not None and evs:
            on_events(evs, frame, crop, idx)
        if on_tick is not None:
            on_tick(frame, crop, idx)
        t2 = time.perf_counter()
        m_det.add((t1 - t0) * 1000.0)
        m_track.add((t2 - t1) * 1000.0)
        m_all.add((t2 - t0) * 1000.0)

        if evs:
            if snap_budget:
                for e in evs:
                    if snap_taken[e["type"]] < max(1, snap_budget // 3):
                        snap_taken[e["type"]] += 1
                        vis = _draw_events(crop, dets, [e])
                        cv2.imwrite(str(snap_dir /
                                        f"{e['type']}_{e['slot_id']}_{idx:06d}.png"), vis)

        if processed % 300 == 0:
            print(f"\r[events] {processed} 帧  事件 {len(engine.events())}",
                  end="", flush=True)

    print()
    if engine is not None:
        # 录像结束同样不是英雄消失：收尾事件收进旁表，不污染事件流。
        engine.flush(note="video_end", suppress=True)
        final = engine.finalize(keep_suppressed=bool(getattr(args, "emit_suppressed", False)))
        events = engine.events()
    else:
        final, events = {}, []
    src.release()

    wall = time.perf_counter() - t_wall
    total_ms = processed * 1000.0 / max(1e-6, src.fps)
    events = sorted(events, key=lambda e: (e["t_ms"], e.get("event_id", 0)))
    for i, e in enumerate(events, 1):
        e["event_id"] = i

    csv_path = out_root / f"{stem}_events.csv"
    write_events_csv(csv_path, events)
    tl_path = out_root / f"{stem}_timeline.png"
    _timeline_png(events, tl_path, total_ms,
                  title=f"Event timeline - {stem}  ({processed} frames / "
                        f"{total_ms / 1000:.1f}s, {len(events)} events)")

    sizes = np.array(roi_sizes) if roi_sizes else np.array([0])
    report = {
        "video": src.info(),
        "frames_processed": processed,
        "wall_seconds": round(wall, 2),
        "fps_wall": round(processed / wall, 1) if wall > 0 else 0.0,
        "backend": getattr(detector, "backend", "color"),
        "roi": {
            "size_mean": int(np.median(sizes)),
            "size_min": int(sizes.min()), "size_max": int(sizes.max()),
            "size_std": round(float(sizes.std()), 2),
            "variation_pct": round(float((sizes.max() - sizes.min()) /
                                         max(1, np.median(sizes)) * 100), 2),
            "bad_frames": bad_roi_frames,
        },
        "latency_ms": {"detect": m_det.stats(), "track_events": m_track.stats(),
                       "frame": m_all.stats()},
        "engine": engine.summary() if engine is not None else {},
        "finalize": final,
        "selfcheck": _selfcheck(events, engine, total_ms) if engine is not None else {},
        "static_filter": suppressor.stats() if suppressor is not None else None,
        "phase_gate": gate.summary(),
        "csv": str(csv_path),
        "timeline": str(tl_path) if tl_path.exists() else None,
        "events": [{k: e[k] for k in CSV_FIELDS} for e in events],
    }
    json_path = out_root / f"{stem}_events.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    report["_json_path"] = str(json_path)
    report["_csv_path"] = str(csv_path)
    return report
