"""合成数据检测评估（阶段八）：用精确 GT 算 Ring 后端的基础召回/精确/队别/定位。

与 selftest.py 的区别：这里评估 Ring 后端（生产后端），并支持 bench/selftest 两套数据。
用法:
  python tools/eval_synth.py --gt data/bench_gt.json --video data/bench.mp4 --backend ring
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
from lolcoach.capture import resolve_roi
from lolcoach.config import load_config
from lolcoach.detector import build_detector
from lolcoach.metrics import evaluate


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--backend", default="ring")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    cfg = load_config(None)
    cfg["detector"]["backend"] = a.backend
    gt = json.loads(Path(a.gt).read_text(encoding="utf-8"))
    det = build_detector(cfg)

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    roi = None
    preds = {}
    detect_ms = []
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        if roi is None:
            roi = resolve_roi(fr, cfg, None, None)
        t0 = time.perf_counter()
        ds = det.detect(roi.crop(fr), keep_masks=False)
        detect_ms.append((time.perf_counter() - t0) * 1000.0)
        preds[i] = [{**d.to_dict(), "x": roi.x + d.x, "y": roi.y + d.y} for d in ds]
        i += 1
    cap.release()

    map_size = gt.get("map_size", 300)
    thresh = min(12.0, map_size * 0.05)
    acc = evaluate(gt, preds, thresh, map_size)
    mean_ms = sum(detect_ms) / len(detect_ms) if detect_ms else 0.0

    print(f"=== 合成数据检测评估 ({Path(a.video).name}, backend={a.backend}) ===")
    print(f"  帧数 {i}  地图 {map_size}px  匹配阈值 {thresh:.1f}px")
    print(f"  召回率    {acc['recall']:.3f}")
    print(f"  精确率    {acc['precision']:.3f}")
    print(f"  F1        {acc['f1']:.3f}")
    print(f"  队别准确  {acc['team_accuracy']:.3f}")
    print(f"  定位误差  mean={acc['mean_pos_err_px']:.2f}px p95={acc['p95_pos_err_px']:.2f}px")
    print(f"  检测延迟  mean={mean_ms:.2f}ms")
    print(f"  TP={acc['tp']} FP={acc['fp']} FN={acc['fn']}")

    if a.out:
        out = {**acc, "backend": a.backend, "video": a.video,
               "detect_ms_mean": round(mean_ms, 3), "frames": i}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  已存 {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
