"""端到端处理管线：读帧 -> 定位/裁剪 -> 检测 -> 跟踪 -> 预览/落盘 -> 统计。"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Dict, List

import cv2

from .capture import VideoSource, resolve_roi
from .config import load_config
from .detector import build_detector
from .hero_id import HeroMatcher
from .metrics import Meter, evaluate
from .static_filter import StaticSuppressor
from .tracker import CentroidTracker
from .visualize import CANVAS_H, CANVAS_W, HUD, draw_roi_box

WIN = "LoL Minimap Coach - Phase 1"
WIN_FULL = "Full frame + ROI"


def run_pipeline(args) -> dict:
    cfg = load_config(args.config)
    if getattr(args, "backend", None):
        cfg["detector"]["backend"] = args.backend
    if getattr(args, "device", None):
        cfg["detector"]["yolo"]["device"] = args.device
    if args.roi:
        cfg["roi"]["mode"] = "fixed"
    out_dir = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    src = VideoSource(args.source)
    first, _ = src.read()
    if first is None:
        raise RuntimeError("视频为空或无法解码")
    roi = resolve_roi(first, cfg, getattr(args, "roi_json", None), args.roi, debug=True)
    print(f"[roi] source={roi.source} rect=({roi.x},{roi.y},{roi.w},{roi.h}) score={roi.score:.3f}")
    print(f"[src] {src.width}x{src.height} @ {src.fps:.1f}fps  frames={src.total}")

    detector = build_detector(cfg)
    sf = cfg["detector"].get("static_filter", {})
    suppressor = None
    if sf.get("enabled", True) and not getattr(args, "no_static", False):
        suppressor = StaticSuppressor(cell=int(sf.get("cell", 16)),
                                      static_frames=int(sf.get("static_frames", 75)),
                                      jitter=float(sf.get("jitter", 8.0)),
                                      gap_reset=int(sf.get("gap_reset", 15)))
    tracker = CentroidTracker(cfg)
    matcher = None
    if getattr(args, "templates", None):
        m = HeroMatcher(args.templates)
        if m.ready:
            matcher = m
        else:
            print(f"[warn] 模板目录无可用图标: {args.templates}（hero 字段将为空）")
    hud = HUD(cfg, cfg["map"]["world_size"], cfg["map"]["flip_y"])

    m_decode, m_detect, m_post, m_draw, m_total = Meter(), Meter(), Meter(), Meter(), Meter()
    preds: Dict[int, List[dict]] = {}
    csv_rows: List[str] = []
    rw, rh = max(1, roi.w), max(1, roi.h)
    world_size = float(cfg["map"]["world_size"])
    flip_y = bool(cfg["map"]["flip_y"])

    writer = None
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        fourcc = getattr(cv2, "VideoWriter_fourcc", cv2.VideoWriter.fourcc)
        writer = cv2.VideoWriter(str(args.save), fourcc(*"mp4v"), 30.0, (CANVAS_W, CANVAS_H))
        if not writer.isOpened():
            print("[warn] 无法创建输出视频，跳过 --save")
            writer = None

    frames_iter = itertools.chain([(0, first, 0.0)], src.frames())
    n = 0
    paused = False
    show_masks = False
    canvas = None
    initial_tracks = None
    t_start = time.perf_counter()
    core_seconds = 0.0
    last_stats = {"lat": {}}

    for idx, frame, read_ms in frames_iter:
        t0 = time.perf_counter()
        crop = roi.crop(frame)

        t1 = time.perf_counter()
        dets = detector.detect(crop, keep_masks=show_masks)
        if suppressor is not None:
            dets = suppressor.filter(dets, idx)
        t2 = time.perf_counter()
        if matcher is not None:
            for d in dets:
                d.hero, d.hero_score = matcher.identify(crop, d)
        tracks = tracker.update(dets, idx)
        t3 = time.perf_counter()

        created = tracker._next["enemy"] + tracker._next["ally"] - 2
        if initial_tracks is None:
            initial_tracks = created

        detect_ms = (t2 - t1) * 1000.0
        post_ms = (t3 - t2) * 1000.0
        m_decode.add(read_ms)
        m_detect.add(detect_ms)
        m_post.add(post_ms)
        frame_core_ms = read_ms + detect_ms + post_ms
        core_seconds += frame_core_ms / 1000.0

        stats = {
            "fps": 1000.0 / max(1e-3, frame_core_ms),
            "frame": idx + 1,
            "total": src.total,
            "roi": roi,
            "tracks": len(tracks),
            "switches": max(0, created - initial_tracks),
            "lat": {"decode": m_decode.stats(), "detect": m_detect.stats(),
                    "post": m_post.stats(), "total": m_total.stats() if len(m_total) else
                    {"mean": frame_core_ms, "p95": frame_core_ms, "max": frame_core_ms}},
        }
        last_stats = stats

        need_render = args.display or writer is not None or args.snapshot_every
        draw_ms = 0.0
        if need_render:
            t4 = time.perf_counter()
            canvas = hud.compose(crop, dets, stats,
                                 masks=getattr(detector, "last_masks", None),
                                 show_masks=show_masks, paused=paused)
            draw_ms = (time.perf_counter() - t4) * 1000.0
            m_draw.add(draw_ms)
            hud.add_latency(detect_ms)
        m_total.add(frame_core_ms + draw_ms)

        if args.csv:
            for d in dets:
                nx, ny = d.x / rw, d.y / rh
                wx = nx * world_size
                wy = (1.0 - ny) * world_size if flip_y else ny * world_size
                row = (f"{idx},{d.track_id},{d.team},{d.x:.1f},{d.y:.1f},"
                       f"{nx:.4f},{ny:.4f},{wx:.0f},{wy:.0f},{d.hero or ''}")
                csv_rows.append(row)

        if args.gt or args.save_pred:
            preds[idx] = [{**d.to_dict(), "x": round(roi.x + d.x, 2), "y": round(roi.y + d.y, 2)}
                          for d in dets]

        if writer is not None and canvas is not None:
            writer.write(canvas)

        if args.snapshot_every and n % args.snapshot_every == 0 and canvas is not None:
            cv2.imwrite(str(out_dir / f"snap_{idx:05d}.png"), canvas)

        if args.display and canvas is not None:
            cv2.imshow(WIN, canvas)
            if args.show_full:
                full = draw_roi_box(frame, roi)
                fh, fw = full.shape[:2]
                cv2.imshow(WIN_FULL, cv2.resize(full, (900, int(900 * fh / fw))))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = True
            elif key == ord("m"):
                show_masks = not show_masks
            elif key == ord("s"):
                p = out_dir / f"snap_{idx:05d}.png"
                cv2.imwrite(str(p), canvas)
                print(f"\n[snap] {p}")
            while paused:
                k2 = cv2.waitKey(30) & 0xFF
                if k2 == ord(" "):
                    paused = False
                    cv2.imshow(WIN, hud.compose(crop, dets, last_stats, show_masks=show_masks, paused=False))
                elif k2 in (ord("q"), 27):
                    paused = False
                    args.display = False
                    break

        n += 1
        if n % 60 == 0:
            print(f"\r[run] {n}/{src.total or '?'}  detect={m_detect.stats()['mean']:.2f}ms  "
                  f"fps={stats['fps']:5.1f}", end="", flush=True)
        if args.max_frames and n >= args.max_frames:
            break

    print()
    src.release()
    if writer is not None:
        writer.release()
    if args.display:
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    report = {
        "video": src.info(),
        "roi": roi.to_dict(),
        "frames_processed": n,
        "wall_seconds": round(elapsed, 3),
        "fps_wall": round(n / elapsed, 2) if elapsed > 0 else 0.0,
        "fps_core": round(n / core_seconds, 2) if core_seconds > 0 else 0.0,
        "latency_ms": {k: {kk: round(vv, 3) for kk, vv in v.stats().items()}
                       for k, v in [("decode", m_decode), ("detect", m_detect),
                                    ("post", m_post), ("draw", m_draw), ("frame_total", m_total)]},
        "backend": getattr(detector, "backend", "color") if getattr(detector, "active", True) else "color(fallback)",
        "tracks_total": tracker._next["enemy"] + tracker._next["ally"] - 2,
        "device": getattr(args, "device", "cpu"),
        "static_filter": suppressor.stats() if suppressor is not None else None,
    }

    if args.gt:
        gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
        report["accuracy"] = evaluate(gt, preds, args.match_px, gt.get("map_size"))
        print("[accuracy] " + json.dumps(report["accuracy"], ensure_ascii=False))

    if args.csv and csv_rows:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        header = "frame,track_id,team,roi_x,roi_y,norm_x,norm_y,world_x,world_y,hero"
        csv_path.write_text(header + "\n" + "\n".join(csv_rows) + "\n", encoding="utf-8")
        print(f"[csv] {csv_path}  {len(csv_rows)} 行")

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.save_pred:
        (out_dir / "predictions.json").write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")
    report["_metrics_path"] = str(metrics_path)
    return report
