"""真实录像验收工具（真实场景，无 ground truth 也能跑）。

为什么单独做一套：
    `run` 是“实时预览 + 合成数据打分”的管线，依赖逐帧真值；
    真实录像没有真值，验收要看的是**稳定性**：定位是否抖、漏检/误检是否
    集中在特定条件、轨迹是否连续、换分辨率是否还成立。

本模块输出：
    1. ROI 稳定性（角落选择、尺寸标准差、重定位被拒次数）
    2. 检出统计（每帧数量分布、敌我占比、置信度分布）
    3. 轨迹质量（平均寿命、单帧轨迹占比 = 闪烁、帧间跳动 p95）
    4. 疑似失败帧（数量突变 / 只出现一帧 / 贴边被裁）→ 自动导出截图
    5. 多分辨率扫描（同帧缩放到 720/900/1080/1440 后重新定位与检测）
    6. 人工复核表（编号标注图），配合 --labels 计算真实精确率/召回率
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .capture import ROI, ROILocator, VideoSource, resolve_roi
from .config import load_config
from .detector import build_detector
from .metrics import Meter
from .static_filter import StaticSuppressor
from .tracker import CentroidTracker


# --------------------------------------------------------------- 工具
def _rolling_median(vals: List[int], w: int = 31) -> List[float]:
    out = []
    for i in range(len(vals)):
        a = vals[max(0, i - w // 2): i + w // 2 + 1]
        out.append(float(np.median(a)) if a else 0.0)
    return out


def _pct(vals: List[float], q: float) -> float:
    return float(np.percentile(vals, q)) if vals else 0.0


def _draw_crop(crop: np.ndarray, dets: List, scale: float = 4.0) -> np.ndarray:
    """放大裁剪图，检出按 (y,x) 编号并画队色圆圈，供人工复核。"""
    out = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    ordered = sorted(dets, key=lambda d: (round(d.y / 6), d.x))
    for i, d in enumerate(ordered, 1):
        col = (60, 60, 255) if d.team == "enemy" else (255, 190, 60)
        c = (int(d.x * scale), int(d.y * scale))
        rr = int(max(4, d.r) * scale)
        cv2.circle(out, c, rr, col, 2)
        lx, ly = c[0] + rr - 2, c[1] - rr + 12
        cv2.rectangle(out, (lx - 2, ly - 14), (lx + 20, ly + 4), (0, 0, 0), -1)
        cv2.putText(out, str(i), (lx + 1, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0), 2, cv2.LINE_AA)
    return out


def _contact_sheet(images: List[np.ndarray], cols: int = 4, cell: int = 320) -> np.ndarray:
    if not images:
        return np.zeros((10, 10, 3), np.uint8)
    tiles = []
    for im in images:
        h, w = im.shape[:2]
        s = cell / float(max(h, w))
        tiles.append(cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s)))))
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * cell, cols * cell, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * cell:r * cell + t.shape[0], c * cell:c * cell + t.shape[1]] = t
    return sheet


# --------------------------------------------------------------- 主流程
def run_accept(args) -> dict:
    cfg = load_config(args.config)
    if getattr(args, "backend", None):
        cfg["detector"]["backend"] = args.backend
    out_root = Path(getattr(args, "out", None) or Path(cfg["output"]["dir"]) / "accept")
    out_root.mkdir(parents=True, exist_ok=True)
    stem = Path(args.source).stem
    case_dir = out_root / f"{stem}_cases"
    case_dir.mkdir(parents=True, exist_ok=True)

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
    m_det, m_all, m_loc = Meter(), Meter(), Meter()

    stride = max(1, int(getattr(args, "stride", 1)))
    max_frames = int(getattr(args, "max_frames", 0) or 0)
    fixed_roi = None
    if getattr(args, "roi", None):
        cfg["roi"]["mode"] = "fixed"

    records: List[dict] = []
    track_life: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    track_pos: Dict[Tuple[str, int], List[Tuple[int, float, float, float]]] = defaultdict(list)
    roi_sizes: List[int] = []
    roi_scores: List[float] = []
    corners: Counter = Counter()
    frames_kept: List[np.ndarray] = []

    start_s = float(getattr(args, "start", 0) or 0)
    end_s = float(getattr(args, "end", 0) or 0)
    if start_s > 0:
        src.cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    idx = int(start_s * src.fps) - 1
    processed = 0
    while True:
        frame, read_ms = src.read()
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

        t0 = cv2.getTickCount()
        freq = cv2.getTickFrequency()
        if fixed_roi is None:
            fixed_roi = resolve_roi(frame, cfg, getattr(args, "roi_json", None),
                                    getattr(args, "roi", None))
        roi = locator.update(frame, idx) if cfg["roi"]["mode"] != "fixed" else fixed_roi
        crop = roi.crop(frame)
        t1 = cv2.getTickCount()
        dets = detector.detect(crop)
        raw_n = len(dets)
        if suppressor is not None:
            dets = suppressor.filter(dets, idx)
        tracker.update(dets, idx)
        t2 = cv2.getTickCount()
        # 定位（每 relocate_every 帧才真正做一次）和检测分开计时，
        # 否则平均延迟会被重定位的尖峰污染，看不出检测本身的成本
        m_loc.add((t1 - t0) / freq * 1000.0)
        m_det.add((t2 - t1) / freq * 1000.0)
        m_all.add((t2 - t0) / freq * 1000.0)

        roi_sizes.append(roi.w)
        roi_scores.append(roi.score)
        corners[roi.source] += 1
        for d in dets:
            key = (d.team, int(d.track_id))
            track_life[key].append(idx)
            track_pos[key].append((idx, d.x, d.y, max(1.0, d.r)))

        records.append({
            "idx": idx,
            "roi": roi.to_dict(),
            "n": len(dets),
            "n_raw": raw_n,
            "n_enemy": sum(1 for d in dets if d.team == "enemy"),
            "n_ally": sum(1 for d in dets if d.team == "ally"),
            "conf": [round(d.conf, 3) for d in dets],
            "dets": [{"x": round(d.x, 1), "y": round(d.y, 1), "r": round(d.r, 1),
                      "team": d.team, "conf": round(d.conf, 3),
                      "track_id": int(d.track_id)} for d in dets],
            "crop": (crop.copy(), dets) if (len(frames_kept) < 400) else None,
            "read_ms": round(read_ms, 2),
        })
        if records[-1]["crop"] is None:
            records[-1].pop("crop")

    src.release()
    if not records:
        raise RuntimeError("没有处理任何帧")

    counts = [r["n"] for r in records]
    med = _rolling_median(counts)

    # ---------------- 轨迹质量
    lives = [len(set(v)) for v in track_life.values()]
    single = sum(1 for L in lives if L == 1)
    jumps: List[float] = []
    for _, pts in track_pos.items():
        for a, b in zip(pts, pts[1:]):
            jumps.append(float(np.hypot(b[1] - a[1], b[2] - a[2]) / max(1.0, a[3])))

    # ---------------- 疑似失败帧
    cand = []
    for r, m in zip(records, med):
        dev = abs(r["n"] - m)
        flags = []
        if dev >= max(3.0, 0.6 * max(1.0, m)):
            flags.append(f"count_dev={r['n'] - m:+.0f}")
        s = r["roi"]["w"]
        if any(d["x"] < 0.015 * s or d["y"] < 0.015 * s
               or d["x"] > 0.985 * s or d["y"] > 0.985 * s for d in r["dets"]):
            flags.append("border")
        lo = [d for d in r["dets"] if d["conf"] < 0.35]
        if len(lo) >= 2:
            flags.append(f"low_conf={len(lo)}")
        if r["n"] == 0:
            flags.append("empty")
        if flags:
            score = dev * 3 + (2 if "border" in flags else 0) + len(lo)
            cand.append((score, r, flags))
    cand.sort(key=lambda t: -t[0])
    top_cases = cand[: int(getattr(args, "cases", 12))]

    thumbs = []
    case_meta = []
    for score, r, flags in top_cases:
        crop, dets = r.get("crop", (None, [])) if "crop" in r else (None, [])
        if crop is None:
            continue
        vis = _draw_crop(crop, dets)
        p = case_dir / f"f{r['idx']:06d}.png"
        cv2.imwrite(str(p), vis)
        thumbs.append(vis)
        case_meta.append({"frame": r["idx"], "file": str(p.name), "flags": flags,
                          "n": r["n"], "n_enemy": r["n_enemy"], "n_ally": r["n_ally"]})
    sheet_path = None
    if thumbs:
        sheet = _contact_sheet(thumbs)
        sheet_path = case_dir / "sheet.png"
        cv2.imwrite(str(sheet_path), sheet)

    # ---------------- 多分辨率扫描
    scales = [int(s) for s in str(getattr(args, "scales", "") or "").split(",") if s.strip()]
    scale_res: List[dict] = []
    if scales:
        scale_res = _scale_sweep(args, cfg, records, scales)

    # ---------------- 人工复核表（均匀抽样，用来手工标真值）
    review_meta = []
    n_review = int(getattr(args, "review", 0) or 0)
    frames_arg = str(getattr(args, "review_frames", "") or "")
    if frames_arg.strip():
        want = [int(v) for v in frames_arg.split(",") if v.strip()]
        review_meta = _export_review(args, cfg, records, 0, case_dir, want)
    elif n_review > 0:
        review_meta = _export_review(args, cfg, records, n_review, case_dir)

    # ---------------- 人工复核标签
    label_res = None
    if getattr(args, "labels", None):
        label_res = _score_labels(args.labels, records)

    if getattr(args, "dump_frames", False):
        frames_path = out_root / f"{stem}_frames.json"
        frames_path.write_text(json.dumps(
            [{k: v for k, v in r.items() if k != "crop"} for r in records],
            ensure_ascii=False, indent=1), encoding="utf-8")
        report_frames = str(frames_path)
    else:
        report_frames = None

    # ---------------- 汇总
    report = {
        "video": src.info(),
        "backend": getattr(detector, "backend", "ring"),
        "frames": len(records),
        "stride": stride,
        "roi": {
            "corners": dict(corners),
            "size_mean": round(float(np.mean(roi_sizes)), 1),
            "size_std": round(float(np.std(roi_sizes)), 2),
            "score_mean": round(float(np.mean(roi_scores)), 3),
            "locator": locator.stats(),
        },
        "detect": {
            "per_frame_mean": round(float(np.mean(counts)), 2),
            "per_frame_min": int(min(counts)),
            "per_frame_max": int(max(counts)),
            "enemy_mean": round(float(np.mean([r["n_enemy"] for r in records])), 2),
            "ally_mean": round(float(np.mean([r["n_ally"] for r in records])), 2),
            "conf_mean": round(float(np.mean([c for r in records for c in r["conf"]])) if any(r["conf"] for r in records) else 0.0, 3),
        },
        "tracking": {
            "tracks": len(track_life),
            "life_mean": round(float(np.mean(lives)), 2),
            "single_frame_ratio": round(single / max(1, len(lives)), 3),
            "jump_norm_p95": round(_pct(jumps, 95), 3),
        },
        "static_filter": suppressor.stats() if suppressor is not None else None,
        "raw_n_mean": round(float(np.mean([r.get("n_raw", r["n"]) for r in records])), 2),
        "review": review_meta,
        "anomaly": {
            "frames_flagged": len(cand),
            "flag_ratio": round(len(cand) / max(1, len(records)), 3),
            "cases": case_meta,
            "sheet": str(sheet_path) if sheet_path else None,
        },
        "scale_sweep": scale_res,
        "labels": label_res,
        "frames_json": report_frames,
        "latency_ms": {"detect": m_det.stats(), "locate": m_loc.stats(),
                       "frame_total": m_all.stats()},
    }
    rep_path = out_root / f"{stem}_accept.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = out_root / f"{stem}_accept.md"
    md_path.write_text(_to_markdown(report, Path(args.source).name), encoding="utf-8")
    report["_json_path"] = str(rep_path)
    report["_md_path"] = str(md_path)
    return report


def _export_review(args, cfg: dict, records: List[dict], n: int, out_dir: Path,
                   want: Optional[List[int]] = None) -> List[dict]:
    """均匀抽 n 帧导出编号复核图；返回 [{frame, file}]，供人工写 labels.json。

    直接用主流程记录下来的检出（而不是重新检测），这样图上的编号与报告里的
    数字完全一致，标注不会因为静态抑制等有状态环节而错位。
    """
    cap = cv2.VideoCapture(args.source)
    if want:
        by_idx = {r["idx"]: r for r in records}
        picks = [by_idx[i] for i in want if i in by_idx]
    else:
        step = max(1, len(records) // max(1, n))
        picks = records[::step][:n]
    meta = []
    for r in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, r["idx"])
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        roi = ROI.from_dict(r["roi"])
        crop = roi.crop(frame)
        dets = [_Shim(d) for d in r["dets"]]
        vis = _draw_crop(crop, dets)
        p = out_dir / f"review_f{r['idx']:06d}.png"
        cv2.imwrite(str(p), vis)
        meta.append({"frame": r["idx"], "file": str(p), "n": len(dets)})
    cap.release()
    return meta


class _Shim:
    """把落盘的检出 dict 还原成 `_draw_crop` 需要的属性对象。"""

    __slots__ = ("x", "y", "r", "team")

    def __init__(self, d: dict):
        self.x, self.y, self.r, self.team = d["x"], d["y"], d["r"], d["team"]


# --------------------------------------------------------------- 多分辨率
def _scale_sweep(args, cfg: dict, records: List[dict], scales: List[int]) -> List[dict]:
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        return []
    by_idx = {r["idx"]: r for r in records}
    sample_every = max(1, len(records) // 24)
    sampled = [r["idx"] for r in records[::sample_every]][:24]

    det = build_detector(cfg)
    out = []
    for h in scales:
        hits, deltas, roi_ok = 0, [], 0
        for fidx in sampled:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fh, fw = frame.shape[:2]
            sc = h / float(fh)
            small = cv2.resize(frame, (int(round(fw * sc)), h), interpolation=cv2.INTER_AREA)
            roi = resolve_roi(small, cfg, None, None)
            if roi.source.startswith("auto"):
                roi_ok += 1
            crop = roi.crop(small)
            n = len(det.detect(crop))
            ref = by_idx[fidx]["n"]
            deltas.append(abs(n - ref))
            hits += 1
        if hits:
            out.append({
                "height": h,
                "frames": hits,
                "roi_auto_rate": round(roi_ok / hits, 3),
                "mean_abs_count_diff": round(float(np.mean(deltas)), 2),
                "max_abs_count_diff": int(max(deltas)),
            })
    cap.release()
    return out


# --------------------------------------------------------------- 人工标签评分
def _score_labels(path: str, records: List[dict]) -> dict:
    """labels.json 三种写法（优先级从高到低）：

    ```json
    {"frames": {
       "300": {"gt": 6, "ok": 2, "bad": 3, "missed": 4},   // 直接给计数
       "150": {"enemy": 2, "ally": 4, "missed": 3},          // 只给真值和漏检数
       "470": {"ok": [1,3,5], "bad": [2,4], "missed": 1}     // 给复核图编号
    }}
    ```

    逐帧直接给 `ok/bad/missed` 最可靠：人工复核图上的编号会随检测器版本变化，
    而“看到几个英雄、圈对几个、圈错几个、漏几个”是稳定的。
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    by_idx = {r["idx"]: r for r in records}
    tp = fp = fn = 0
    rows = []
    for k, v in (data.get("frames") or {}).items():
        idx = int(k)
        r = by_idx.get(idx)
        if r is None:
            continue
        det = r["n"]
        missed = int(v.get("missed", 0))
        gt_n = int(v.get("gt", int(v.get("enemy", 0)) + int(v.get("ally", 0))))
        if isinstance(v.get("ok"), int):
            ok = int(v["ok"])
            bad = int(v["bad"]) if isinstance(v.get("bad"), int) else max(0, det - ok)
        elif "ok" in v or "bad" in v:
            ok = len(v.get("ok", []))
            bad = len(v.get("bad", []))
        else:
            ok = max(0, gt_n - missed)
            bad = max(0, det - ok)
        tp += ok
        fp += bad
        fn += max(0, missed)
        rows.append({"frame": idx, "gt": gt_n, "det": r["n"], "ok": ok, "bad": bad,
                     "missed": missed})
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"frames": rows, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3)}


# --------------------------------------------------------------- Markdown
def _to_markdown(rep: dict, name: str) -> str:
    v = rep["video"]
    roi = rep["roi"]
    d = rep["detect"]
    t = rep["tracking"]
    a = rep["anomaly"]
    lat = rep["latency_ms"]
    L: List[str] = []
    L.append(f"# 真实录像验收报告 · {name}\n")
    L.append(f"- 视频 `{Path(v['path']).name}`  {v['width']}x{v['height']} @ {v['fps']}fps")
    L.append(f"- 处理 {rep['frames']} 帧（stride={rep['stride']}），后端 `{rep['backend']}`")
    L.append(f"- 检测耗时 {lat['detect']['mean']:.2f} ms/帧（p95 {lat['detect']['p95']:.2f}），"
             f"定位 {lat['locate']['mean']:.2f} ms/帧，整帧 {lat['frame_total']['mean']:.2f} ms\n")
    L.append("## 1. 小地图定位稳定性\n")
    L.append(f"- 角落分布：{roi['corners']}")
    L.append(f"- 尺寸 {roi['size_mean']} px，标准差 **{roi['size_std']} px**（越小越稳）")
    L.append(f"- 定位评分均值 {roi['score_mean']}，重定位被拒 {roi['locator']['rejects']} 次\n")
    L.append("## 2. 检出统计\n")
    L.append(f"- 每帧检出 均值 {d['per_frame_mean']}（区间 {d['per_frame_min']}~{d['per_frame_max']}）")
    L.append(f"- 敌方 {d['enemy_mean']} / 我方 {d['ally_mean']}，置信度均值 {d['conf_mean']}\n")
    L.append("## 3. 轨迹连续性\n")
    L.append(f"- 轨迹 {t['tracks']} 条，平均寿命 {t['life_mean']} 帧")
    L.append(f"- 单帧轨迹占比 **{t['single_frame_ratio']}**（闪烁/误检代理指标）")
    L.append(f"- 帧间跳动（归一化半径）p95 {t['jump_norm_p95']}\n")
    L.append("## 4. 疑似失败帧\n")
    L.append(f"- 触发 {a['frames_flagged']} 帧（{a['flag_ratio']:.1%}），导出 {len(a['cases'])} 例")
    if a.get("sheet"):
        L.append(f"- 拼图：`{a['sheet']}`\n")
    if a["cases"]:
        L.append("| 帧 | 检出 | 敌 | 我 | 标记 | 截图 |")
        L.append("|---|---|---|---|---|---|")
        for c in a["cases"]:
            L.append(f"| {c['frame']} | {c['n']} | {c['n_enemy']} | {c['n_ally']} | "
                     f"{', '.join(c['flags'])} | `{c['file']}` |")
        L.append("")
    if rep["scale_sweep"]:
        L.append("## 5. 多分辨率一致性\n")
        L.append("同一批真实帧缩放到不同高度后重新定位 + 检测：\n")
        L.append("| 目标高度 | 帧数 | 自动定位成功率 | 检出数平均偏差 | 最大偏差 |")
        L.append("|---|---|---|---|---|")
        for s in rep["scale_sweep"]:
            L.append(f"| {s['height']}p | {s['frames']} | {s['roi_auto_rate']:.0%} | "
                     f"{s['mean_abs_count_diff']} | {s['max_abs_count_diff']} |")
        L.append("")
    if rep.get("review"):
        L.append("## 6. 人工复核表\n")
        L.append("| 帧 | 检出数 | 复核图 |")
        L.append("|---|---|---|")
        for r in rep["review"]:
            L.append(f"| {r['frame']} | {r['n']} | `{Path(r['file']).name}` |")
        L.append("")
    lab = rep.get("labels")
    if lab:
        L.append("## 7. 人工复核准确率\n")
        L.append(f"- TP {lab['tp']}  FP {lab['fp']}  FN {lab['fn']}")
        L.append(f"- **precision {lab['precision']}  recall {lab['recall']}  F1 {lab['f1']}**\n")
        L.append("| 帧 | 真值 | 检出 | 正确 | 误检 | 漏检 |")
        L.append("|---|---|---|---|---|---|")
        for r in lab["frames"]:
            L.append(f"| {r['frame']} | {r['gt']} | {r['det']} | {r['ok']} | {r['bad']} | {r['missed']} |")
        L.append("")
    return "\n".join(L)
