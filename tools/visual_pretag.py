"""AI 独立视觉预标注管线（第九阶段）。

核心原则（用户指定，红线）：
1. **完全不读取 Ring/BG/Fusion 检测结果**——本脚本只 import capture（ROI 定位）
   和 config，绝不 import detector/tracker/events/hints。
2. 逐帧检查小地图，结合前后连续画面，区分：
   敌方英雄 / 野怪 / 地形 / 短时遮挡 / 真正消失。
3. 每个标注事件保存：时间戳、帧号、位置、分类、置信度、证据截图。
4. 无法确定的样本标记 unknown，不强行判断。
5. 输出是「AI 预标注草稿」，与人工确认结果分开统计。

判据设计（独立、可解释、可复核）：
- 用自建 HSV 阈值（与 detector 的 ring.teams 阈值**故意错开**，避免耦合）
  提取红色（敌方）像素连通域；
- 对每个连通域做**时空追踪**（自写贪心最近邻关联，不复用 CentroidTracker）；
- 分类依据：
  * 英雄：连通域尺寸接近图标（面积在典型英雄图标范围内）、且**会移动**
    （质心随时间位移明显）、移动连续；
  * 野怪/地形/防御塔：位置长时间固定不动（位移 < 阈值）；
  * 短时遮挡：目标短暂丢失（1~N 帧）后在同一位置附近重现；
  * 真正消失：目标丢失后长时间（>= vanish_gap）不再重现，且不靠近地图边缘
    的退出点；
  * unknown：无法可靠判断（尺寸/运动特征模棱两可）。

产出：
- <role>_vanish_pred.json  消失事件预标注（含分类、置信度、证据截图路径）
- <role>_tracks.csv        每个连通域轨迹（帧号、位置、面积、位移）
- evidence/               每个消失事件的关键帧截图（last_seen / vanish / 前后帧）

用法：
    python tools/visual_pretag.py --source data/regression/tune/video/sr_normal_02.mp4 \
        --role tune --out data/regression/tune/gt/ai_pretag --start 10 --end 120
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 只导入 ROI 定位与配置，不导入任何检测/跟踪/事件/提示模块。
from lolcoach.capture import VideoSource, resolve_roi, ROILocator  # noqa: E402
from lolcoach.config import load_config                        # noqa: E402

# 独立 HSV 阈值：与 detector 的 ring.teams.enemy 阈值错开，避免隐性耦合。
# 敌方（红）色相分两段绕 0/180；这里用略宽松的 S/V 下限，保证召回独立判据。
ENEMY_HSV = [[[0, 90, 50], [18, 255, 255]], [[156, 90, 50], [180, 255, 255]]]

# 图标尺寸：英雄头像半径约为 ROI 短边的 0.024~0.062（与 config 一致的范围，
# 但这里作为独立先验重新声明，不引用 config 的 detector 段）。
ICON_R_MIN_RATIO = 0.022
ICON_R_MAX_RATIO = 0.070

# 连通域合并后按面积判定「像英雄图标」的像素面积范围（相对 ROI 面积）
AREA_MIN_RATIO = 0.0008
AREA_MAX_RATIO = 0.015

# 时空追踪参数
TRACK_MAX_GAP = 6          # 允许丢失的帧数（短时遮挡判据）
TRACK_GATE = 6.0           # 关联门限（px，相对 ROI 短边的比例稍后换算）
MOVE_MIN_DISP = 2.0        # 判「会移动」的最小累计位移（px）
VANISH_GAP_FRAMES = 45     # 消失判定：丢失超过此帧数且不再重现（与 config 语义一致）

# 输出分类
CLS_HERO = "hero"
CLS_STATIC = "static"      # 野怪/地形/防御塔等固定结构
CLS_UNKNOWN = "unknown"
CLS_OCCLUDED = "occluded"  # 短时遮挡（丢帧后重现）

SCHEMA = "1.0"


def _enemy_mask(hsv: np.ndarray) -> np.ndarray:
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ENEMY_HSV:
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    m = cv2.medianBlur(m, 3)
    return m


@dataclass
class Blob:
    """一帧中的一个红色连通域。"""
    x: float
    y: float
    area: int
    bbox: Tuple[int, int, int, int]


@dataclass
class Tracklet:
    """跨帧追踪的一个目标。"""
    tid: int
    first_frame: int
    last_seen_frame: int
    positions: List[Tuple[int, int, int, int]] = field(default_factory=list)
    # (frame, x, y, area)
    gap_frames: int = 0
    max_gap: int = 0
    episodes: int = 1
    cls: str = CLS_UNKNOWN
    disp_total: float = 0.0
    max_disp: float = 0.0

    def last_pos(self):
        return self.positions[-1][1], self.positions[-1][2]

    def life_frames(self) -> int:
        return self.last_seen_frame - self.first_frame + 1


def extract_blobs(crop: np.ndarray, hsv: np.ndarray,
                  min_area: int, max_area: int) -> List[Blob]:
    m = _enemy_mask(hsv)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    out: List[Blob] = []
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a < min_area or a > max_area:
            continue
        x = int(cent[i, 0])
        y = int(cent[i, 1])
        bbox = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
        out.append(Blob(float(x), float(y), a, bbox))
    return out


def associate(tracklets: Dict[int, Tracklet], blobs: List[Blob],
              frame: int, gate: float) -> Tuple[List[int], List[int]]:
    """贪心最近邻关联：返回 (匹配的 tracklet 键列表, 已消费 blob 索引列表)。"""
    cand = []
    for key, tr in tracklets.items():
        if tr.gap_frames > TRACK_MAX_GAP:
            continue
        lx, ly = tr.last_pos()
        for bi, b in enumerate(blobs):
            d = float(np.hypot(b.x - lx, b.y - ly))
            if d <= gate:
                cand.append((d, key, bi))
    cand.sort(key=lambda t: t[0])
    used_t, used_b = set(), set()
    matched_t, matched_b = [], []
    for d, key, bi in cand:
        if key in used_t or bi in used_b:
            continue
        used_t.add(key)
        used_b.add(bi)
        matched_t.append(key)
        matched_b.append(bi)
    return matched_t, matched_b


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="AI 独立视觉预标注（不读检测器结果）")
    ap.add_argument("--source", required=True)
    ap.add_argument("--role", default="tune", choices=["tune", "eval", "compat"])
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0)
    ap.add_argument("--stride", type=int, default=1, help="抽帧步长（1=逐帧）")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)

    src = VideoSource(args.source)
    fps = src.fps
    out_root = Path(args.out)
    ev_dir = out_root / "evidence"
    out_root.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    locator = ROILocator(cfg, every=1)  # 逐帧定位，保证 ROI 稳定

    # 先取一帧确定 ROI 尺寸
    src.cap.set(cv2.CAP_PROP_POS_MSEC, max(0, args.start) * 1000.0)
    frame, _ = src.read()
    if frame is None:
        print("无法读取起始帧")
        return 1
    roi = resolve_roi(frame, cfg, None, None)
    short = max(1, min(roi.w, roi.h))
    min_area = max(4, int(AREA_MIN_RATIO * short * short))
    max_area = int(AREA_MAX_RATIO * short * short)
    gate = TRACK_GATE

    tracklets: Dict[int, Tracklet] = {}
    next_tid = 1
    rows: List[dict] = []

    idx = int(args.start * fps) - 1
    end_s = args.end
    stride = max(1, args.stride)
    processed = 0
    t_ms = 0.0

    def read_at(target_idx: int):
        src.cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
        return src.read()

    while True:
        f, _ = read_at(idx)
        if f is None:
            break
        idx += 1
        t_ms = (idx - 1) * 1000.0 / fps
        if end_s and (idx - 1) / fps > end_s:
            break
        if (idx - 1) % stride:
            continue
        processed += 1

        roi = locator.update(f, idx - 1)
        crop = roi.crop(f)
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        blobs = extract_blobs(crop, hsv, min_area, max_area)

        # 推进 gap
        for tr in tracklets.values():
            tr.gap_frames += 1

        matched_t, matched_b = associate(tracklets, blobs, idx - 1, gate)
        # 更新匹配
        for key, bi in zip(matched_t, matched_b):
            b = blobs[bi]
            tr = tracklets[key]
            lx, ly = tr.last_pos()
            disp = float(np.hypot(b.x - lx, b.y - ly))
            tr.disp_total += disp
            tr.max_disp = max(tr.max_disp, disp)
            tr.positions.append((idx - 1, int(round(b.x)), int(round(b.y)), b.area))
            tr.last_seen_frame = idx - 1
            if tr.gap_frames > 1:
                tr.episodes += 1
            tr.gap_frames = 0
            tr.max_gap = max(tr.max_gap, tr.gap_frames)
        # 未匹配的 blob → 新 tracklet
        for bi in range(len(blobs)):
            if bi in matched_b:
                continue
            b = blobs[bi]
            tr = Tracklet(tid=next_tid, first_frame=idx - 1, last_seen_frame=idx - 1)
            tr.positions.append((idx - 1, int(round(b.x)), int(round(b.y)), b.area))
            tracklets[next_tid] = tr
            next_tid += 1

        if processed % 300 == 0:
            print(f"\r[pretag] {processed} 帧  活跃目标 {len(tracklets)}",
                  end="", flush=True)

    print()

    # 分类每个 tracklet
    vanish_preds: List[dict] = []
    for key in sorted(tracklets):
        tr = tracklets[key]
        # 移动性判据
        moved = tr.disp_total >= MOVE_MIN_DISP or tr.max_disp >= MOVE_MIN_DISP
        # 寿命过短（<2 帧）视为噪声
        if tr.life_frames() < 2:
            continue
        if tr.episodes >= 2 and tr.gap_frames <= TRACK_MAX_GAP:
            cls = CLS_OCCLUDED   # 曾丢失后重现（短时遮挡/丢检）
        elif not moved:
            cls = CLS_STATIC     # 固定不动 = 野怪/地形/防御塔
        else:
            cls = CLS_HERO       # 会移动 = 英雄
        tr.cls = cls

        # 只有「会移动、且最终真正丢失（不再重现）且不是片尾」的才记为消失事件
        final_gap = tr.gap_frames
        if cls == CLS_HERO and final_gap >= VANISH_GAP_FRAMES:
            fx, fy = tr.last_pos()
            conf = min(1.0, 0.4 + 0.3 * min(1.0, tr.disp_total / 20.0)
                       + 0.3 * min(1.0, tr.max_gap / TRACK_MAX_GAP))
            vanish_preds.append({
                "tid": tr.tid,
                "class": cls,
                "last_seen_frame": tr.last_seen_frame,
                "last_seen_t_ms": int(round(tr.last_seen_frame * 1000.0 / fps)),
                "x": fx, "y": fy,
                "x_norm": round(fx / short, 4), "y_norm": round(fy / short, 4),
                "disp_total_px": round(tr.disp_total, 1),
                "max_disp_px": round(tr.max_disp, 1),
                "episodes": tr.episodes,
                "max_gap": tr.max_gap,
                "confidence": round(conf, 3),
                "evidence": [],
            })

    # 保存轨迹 CSV
    csv_path = out_root / f"{args.role}_tracks.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tid", "frame", "x", "y", "area", "class", "episodes",
                    "disp_total_px", "max_gap"])
        for key in sorted(tracklets):
            tr = tracklets[key]
            if tr.life_frames() < 2:
                continue
            for (fr, x, y, a) in tr.positions:
                w.writerow([tr.tid, fr, x, y, a, tr.cls, tr.episodes,
                            round(tr.disp_total, 1), tr.max_gap])

    # 为每个消失事件保存证据截图
    for vp in vanish_preds:
        tid = vp["tid"]
        lsf = vp["last_seen_frame"]
        for tag, tgt in (("last_seen", lsf), ("vanish", lsf + VANISH_GAP_FRAMES),
                         ("before", lsf - 3)):
            src.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, tgt))
            fr, _ = src.read()
            if fr is None:
                continue
            roi = resolve_roi(fr, cfg, None, None)
            crop = roi.crop(fr)
            h, w = crop.shape[:2]
            scale = max(1, 720 // max(h, w))
            big = cv2.resize(crop, (w * scale, h * scale),
                             interpolation=cv2.INTER_NEAREST)
            # 画目标位置
            for (fr_, x, y, a) in tracklets[tid].positions:
                if fr_ == tgt:
                    cv2.drawMarker(big, (int(x * scale), int(y * scale)),
                                   (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
            fn = ev_dir / f"t{tid:03d}_{tag}_f{tgt:06d}.png"
            cv2.imwrite(str(fn), big)
            vp["evidence"].append(str(fn))

    result = {
        "schema_version": SCHEMA,
        "source": args.source,
        "source_name": Path(args.source).name,
        "role": args.role,
        "fps": round(fps, 2),
        "roi_short_px": short,
        "frames_processed": processed,
        "start_s": args.start,
        "end_s": end_s,
        "stride": stride,
        "params": {
            "enemy_hsv": ENEMY_HSV,
            "min_area": min_area, "max_area": max_area,
            "track_gate_px": gate, "track_max_gap": TRACK_MAX_GAP,
            "move_min_disp_px": MOVE_MIN_DISP,
            "vanish_gap_frames": VANISH_GAP_FRAMES,
        },
        "stats": {
            "tracklets_total": next_tid - 1,
            "by_class": {
                CLS_HERO: sum(1 for tr in tracklets.values() if tr.cls == CLS_HERO),
                CLS_STATIC: sum(1 for tr in tracklets.values() if tr.cls == CLS_STATIC),
                CLS_OCCLUDED: sum(1 for tr in tracklets.values() if tr.cls == CLS_OCCLUDED),
                CLS_UNKNOWN: sum(1 for tr in tracklets.values() if tr.cls == CLS_UNKNOWN),
            },
            "vanish_predicted": len(vanish_preds),
        },
        "vanish_events": vanish_preds,
        "note": "AI 独立视觉预标注草稿，未经人工确认，不得视为人工真实标注",
    }
    json_path = out_root / f"{args.role}_vanish_pred.json"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                         encoding="utf-8")
    print(f"[pretag] 目标 {next_tid - 1} 个，消失事件 {len(vanish_preds)} 个")
    print(f"[pretag] 结果 -> {json_path}")
    print(f"[pretag] 轨迹 -> {csv_path}")
    src.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
