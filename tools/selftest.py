"""端到端自检：生成一小段测试录像 -> 跑完整管线 -> 校验指标是否达标。

用作 CI / 交付前的快速回归：
    python main.py selftest
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import cv2

from lolcoach.capture import VideoSource, resolve_roi
from lolcoach.config import load_config
from lolcoach.detector import ColorBlobDetector
from lolcoach.metrics import evaluate
from lolcoach.tracker import CentroidTracker

THRESHOLDS = {"recall": 0.80, "precision": 0.90, "team_accuracy": 0.98, "detect_ms": 12.0}


def run_selftest(frames: int = 120, size=(1280, 720), map_size: int = 250, quiet: bool = False) -> int:
    from tools.make_synthetic import make_synthetic

    root = Path(__file__).resolve().parent.parent
    vid = root / "data" / "selftest.mp4"
    gt_path = root / "data" / "selftest_gt.json"
    make_synthetic(str(vid), str(gt_path), frames=frames, fps=30, size=size,
                   map_size=map_size, seed=11)

    cfg = load_config(None)
    src = VideoSource(str(vid))
    first, _ = src.read()
    roi = resolve_roi(first, cfg, None, None)
    det = ColorBlobDetector(cfg)
    tr = CentroidTracker(cfg)
    gt = json.loads(gt_path.read_text(encoding="utf-8"))

    preds = {}
    detect_ms = []
    t0 = time.perf_counter()
    for i, frame, _ in itertools.chain([(0, first, 0.0)], src.frames()):
        a = time.perf_counter()
        d = det.detect(roi.crop(frame), keep_masks=False)
        detect_ms.append((time.perf_counter() - a) * 1000.0)
        tr.update(d, i)
        preds[i] = [{**x.to_dict(), "x": roi.x + x.x, "y": roi.y + x.y} for x in d]
    elapsed = time.perf_counter() - t0
    src.release()

    acc = evaluate(gt, preds, min(12.0, map_size * 0.05), gt.get("map_size"))
    mean_detect = sum(detect_ms) / len(detect_ms)
    checks = {
        "recall": acc["recall"] >= THRESHOLDS["recall"],
        "precision": acc["precision"] >= THRESHOLDS["precision"],
        "team_accuracy": acc["team_accuracy"] >= THRESHOLDS["team_accuracy"],
        "detect_ms": mean_detect <= THRESHOLDS["detect_ms"],
    }
    ok = all(checks.values())

    if not quiet:
        print("=" * 56)
        print(" 自检 (selftest)")
        print("=" * 56)
        print(f" 分辨率      {size[0]}x{size[1]}  小地图 {map_size}px  帧数 {frames}")
        print(f" ROI         ({roi.x},{roi.y}) {roi.w}x{roi.h} 来源={roi.source} 得分={roi.score:.2f}")
        print(f" 召回/精确   {acc['recall']:.3f} / {acc['precision']:.3f}"
              f"   (门槛 {THRESHOLDS['recall']}/{THRESHOLDS['precision']})")
        print(f" 队伍判定    {acc['team_accuracy']:.3f}")
        print(f" 定位误差    {acc['mean_pos_err_px']} px")
        print(f" 检测延迟    {mean_detect:.2f} ms/帧  ({elapsed and frames / elapsed:.0f} FPS 含解码)")
        print(f" 结论        {'PASS' if ok else 'FAIL'}  {checks}")
        print("=" * 56)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    raise SystemExit(run_selftest())
