"""背景差分英雄检测器（backend = "bg"）。

思路
----
小地图是**静态渲染**：地图底图、炮塔徽章、野怪营地、装饰、文字位置固定。
开局自校准若干帧取逐像素中位数，就得到一张纯背景图。之后每帧：

    mask = |frame - bg| > max(thr, k*std)          # std 来自同一批样本

只剩“此刻覆盖在地图上的动态元素”——英雄图标是主要成分，另有野怪计时数字、
信号/眼位、河道水流与视野渐变。这一步的价值在于**把全部静止干扰一次性清零**，
而之前用霍夫直接找圆时，炮塔徽章、蓝色菱形装饰、爪印都会被当成圆。

再用霍夫圆在遮罩内给精确圆心（差分只回答“这里有动态覆盖物”，不回答圆心），
最后用线性判别器按外观把“白色计时数字 / 装饰”这类非英雄剔除。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .bgdet import BgDetector, _fit, propose, robust_std
from .detector import Detection
from .herofeat import FEATURES, candidate_features, patch, ring_team, to_vector

ROOT = Path(__file__).resolve().parents[1]


class LinearJudge:
    """落地用的线性判别器：标准化 -> sigmoid。"""

    def __init__(self, path: Path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        self.mean = np.array(d["mean"], np.float64)
        self.std = np.array(d["std"], np.float64)
        self.w = np.array(d["w"], np.float64)
        self.b = float(d["b"])
        self.feat = d["features"]
        if self.feat != FEATURES:
            raise ValueError("模型特征顺序与代码不一致，请重新训练")

    def __call__(self, f: Dict[str, float]) -> float:
        x = (to_vector(f).astype(np.float64) - self.mean) / self.std
        z = float(x @ self.w + self.b)
        return 1.0 / (1.0 + np.exp(-max(-30.0, min(30.0, z))))


class BgHeroDetector:
    """先自校准背景，再做“差分闸门 + 霍夫圆心 + 判别器复核”。"""

    backend = "bg"

    def __init__(self, cfg: dict, model: Optional[str] = None):
        b = cfg.get("detector", {}).get("bg", {})
        self.cfg = cfg
        self.thr = float(b.get("diff_thr", 42.0))
        self.min_area = int(b.get("min_area", 110))
        self.hough_k = float(b.get("hough_k", 0.065))
        self.r_typ_rel = float(b.get("r_typ_rel", 0.030))
        self.score_min = float(b.get("score_min", 0.30))
        self.warmup = int(b.get("warmup_frames", 60))
        self.sample_every = int(b.get("sample_every", 2))
        self.std_k = float(b.get("std_k", 2.2))
        self.snap = bool(b.get("snap", True))
        self.temporal = bool(b.get("temporal", True))
        self.strong_min = float(b.get("strong_min", 0.78))
        self.judge = LinearJudge(ROOT / (model or b.get("model", "models/bg_lr.json")))

        self.bg: Optional[np.ndarray] = None
        self._bgf: Optional[np.ndarray] = None
        self._age: Optional[np.ndarray] = None
        self.slow_alpha = float(b.get("slow_alpha", 0.035))
        self.force_after = int(b.get("force_after", 300))
        self.nms = float(b.get("nms", 1.35))
        self.dedup_k = float(b.get("dedup_k", 1.6))
        self.refine = bool(b.get("refine", True))
        self.template_memory = bool(b.get("template_memory", True))
        self.memory_seed = float(b.get("memory_seed", 0.72))
        self.memory_ncc = float(b.get("memory_ncc", 0.50))
        self.memory_ring = float(b.get("memory_ring", 0.10))
        self.memory_conf_min = float(b.get("memory_conf_min", 0.55))
        self.static_scan = bool(b.get("static_scan", True))
        self.static_judge = float(b.get("static_judge", 0.90))
        self.static_ring = float(b.get("static_ring", 0.60))
        self.static_frames = int(b.get("static_frames", 3))
        self.static_conf = float(b.get("static_conf", 0.62))
        self._static_hits: Dict[Tuple[int, int], int] = {}
        self.memory_max_miss = int(b.get("memory_max_miss", 90))
        self.persist_veto = bool(b.get("persist_veto", True))
        self.persist_conf_max = float(b.get("persist_conf_max", 0.72))
        self.persist_min = int(b.get("persist_min", 80))
        self.persist_window = int(b.get("persist_window", 120))
        self.birth_min = int(b.get("birth_min", 12))
        self._hist: List[List[Tuple[float, float]]] = []
        self._memory: List[dict] = []
        self.age_thr_scale = float(b.get("age_thr_scale", 0.55))
        self.std: Optional[np.ndarray] = None
        # 仅用于离线核对：记录本轮被判别器/时序闸门拒掉的候选，
        # 方便评估工具把“漏检”直接标在图上。不参与任何判定。
        self.last_rejected: List[dict] = []
        self.det: Optional[BgDetector] = None
        self._buf: List[np.ndarray] = []
        self._frame_i = 0
        self._shape: Optional[tuple] = None
        self._base_resid = 0.0
        self._bad_streak = 0
        self.resid_thr = float(b.get("resid_thr", 0.0))
        self.last_masks = None
        self._prev_mask: Optional[np.ndarray] = None
        self.stats = {"bg_frames": 0, "rebuilds": 0, "cands": 0, "rejected": 0}
        self._resid_hist: List[float] = []

    # ---------------- 背景自校准 ----------------
    def feed(self, crop: np.ndarray) -> None:
        """喂入一帧用于建背景（未就绪时每帧都调用）。"""
        if self.bg is not None:
            return
        h, w = crop.shape[:2]
        if self._shape is None:
            self._shape = (h, w)
        elif (h, w) != self._shape:
            # HUD 尺寸变了（换分辨率）→ 重新校准
            self._buf.clear()
            self._shape = (h, w)
        if self._frame_i % self.sample_every == 0:
            self._buf.append(crop.copy())
        self._frame_i += 1
        if len(self._buf) < self.warmup:
            return
        stack = np.stack(self._buf[: self.warmup]).astype(np.float32)
        bg = np.median(stack, axis=0).astype(np.uint8)
        std = robust_std(stack, bg).astype(np.float32)
        self._set_bg(bg, std)

    def _set_bg(self, bg: np.ndarray, std: np.ndarray) -> None:
        self.bg = bg
        self._bgf = bg.astype(np.float32)
        self._age = np.zeros(bg.shape[:2], np.int32)
        self.std = std
        S = float(min(bg.shape[:2]))
        self.r_typ = self.r_typ_rel * S
        self.det = BgDetector(bg, bg_origin=(0, 0), thr=self.thr,
                              min_area=self.min_area, bg_std=std,
                              std_k=self.std_k, r_typ=self.r_typ_rel)
        self.stats["bg_frames"] = len(self._buf)
        # 基线残差：校准用的那批帧相对背景的中位差异。之后用它判断
        # “背景是否还成立”（小地图缩放、换局、切分辨率都会让它暴涨）。
        base = []
        for c in self._buf[: min(12, len(self._buf))]:
            cc = _fit(c, self.det.size)
            dd = np.abs(cc.astype(np.int16) - bg.astype(np.int16)).sum(axis=2)
            base.append(float(np.median(dd)))
        self._base_resid = float(np.median(base)) if base else 0.0
        self._bad_streak = 0

    def _guard_alignment(self, crop: np.ndarray) -> None:
        """尺寸或内容对不上就重开校准（分辨率切换/换局）。"""
        if self.bg is None:
            return
        if crop.shape[:2] != self.bg.shape[:2]:
            self.bg = None
            self.det = None
            self._buf.clear()
            self._shape = crop.shape[:2]
            self._frame_i = 0
            self._memory.clear()
            self._hist.clear()
            self._static_hits.clear()
            self.stats["rebuilds"] += 1
            return

    def _maintain(self, ref: np.ndarray, d: np.ndarray, mask: np.ndarray) -> None:
        """让背景跟随“永久性变化”，但不吞掉移动目标。

        对局里地图不是永远不变：塔被拆、视野归属变化、野怪营地状态刷新，
        都会让某块像素从此和开局背景不同。如果背景不更新，这些地方会
        每帧都被当成“动态覆盖物”，于是塔徽章又开始一批批冒出来（实测到
        第 1200 帧时单帧检测数从 5 涨到 25）。

        规则：
          - 安静像素（本轮差分判为背景）按 slow_alpha 缓慢跟随，吸收缓慢的
            光照/色调漂移；
          - 连续 force_after 帧都被判为目标的像素，认定为“地图状态变了”，
            直接并入背景。代价是长期站立不动的英雄会被吸收——这类目标由
            tracker / 事件引擎维持，且已在文档里写明。
        """
        if self._bgf is None:
            return
        quiet = (mask == 0)
        if self._age is None:
            self._age = np.zeros(mask.shape, np.int32)
        # 老化判据用**更宽松**的阈值：阈值附近的闪烁（塔徽章、视野渐变这类
        # 变化量随时间抖动）用严格阈值计数会不断被清零，永远达不到吸收门槛。
        loose = self.det.mask_from(d, scale=float(self.age_thr_scale)) > 0
        self._age = np.where(loose, np.minimum(self._age + 1, 30000), 0)
        stale = self._age > self.force_after
        if stale.any():
            self._bgf[stale] = ref[stale].astype(np.float32)
            self._age[stale] = 0
        a = self.slow_alpha
        sub = quiet & ~stale
        if sub.any():
            self._bgf[sub] += a * (ref[sub].astype(np.float32) - self._bgf[sub])
        # 必须原地写回：BgDetector.bg 引用的是同一个数组，
        # 重新赋值会导致“维护算是算了、检测仍在用旧背景”。
        np.clip(self._bgf, 0, 255, out=self._bgf)
        self.bg[...] = self._bgf.astype(np.uint8)

    # ---------------- 检测 ----------------
    def detect(self, roi_bgr: np.ndarray, keep_masks: bool = False) -> List[Detection]:
        if self.bg is None:
            self.feed(roi_bgr)
            return []
        self._guard_alignment(roi_bgr)
        if self.bg is None:
            return []

        ref = _fit(roi_bgr, self.det.size)
        d = self.det.diff(ref)
        # 背景失效检测：残差整体抬高说明“这张背景对不上了”（小地图被
        # 鼠标滚轮缩放、换局、HUD 变化）。此时**绝不能走吸收逻辑**——吸收
        # 会把当前整帧抄进背景，连在场的英雄一起吞掉，之后这些英雄再也
        # 检测不出来（实测 f1411 起连续 10 帧只剩 1 个检测）。
        resid = float(np.median(d))
        limit = max(12.0, 3.5 * self._base_resid + 8.0)
        if self.resid_thr > 0:
            limit = self.resid_thr
        # 更可靠的判据：遮罩**占比**。英雄图标最多覆盖百分之一点几的地图，
        # 一旦遮罩覆盖超过 8%，说明整张图都对不上了（缩放/换局），
        # 这时残差的中位数可能还没超阈值，但结构上已经全错。
        frac = float((d > (self.det.thr_map if self.det.thr_map is not None
                           else self.det.thr)).mean())
        if resid > limit or frac > 0.25:
            self._bad_streak += 1
            if self._bad_streak >= 4:
                self.stats["rebuilds"] += 1
                self.stats["last_resid"] = round(resid, 1)
                self.bg = None
                self._bgf = None
                self._age = None
                self.det = None
                self._buf.clear()
                self._frame_i = 0
                self._bad_streak = 0
                self._prev_mask = None
                self._memory.clear()
                self._hist.clear()
                self._static_hits.clear()
                self.feed(roi_bgr)
            return []
        self._bad_streak = 0
        mask = self.det.mask_from(d)
        self._maintain(ref, d, mask)
        md = cv2.dilate(mask, np.ones((5, 5), np.uint8))

        # 候选：霍夫圆 ∩ 差分遮罩，再把圆心吸附到圆盘投票峰
        keep = propose(ref, mask, self.r_typ, self.hough_k,
                       snap=self.snap, nms=self.nms)
        self.stats["cands"] += len(keep)

        out: List[Detection] = []
        self.last_rejected = []
        prev = self._prev_mask
        for (x, y, r) in keep:
            f = candidate_features(ref, mask, x, y, self.r_typ)
            sc = self.judge(f)
            if sc < self.score_min:
                self.stats["rejected"] += 1
                self.last_rejected.append({"x": float(x), "y": float(y),
                                           "r": float(r), "sc": float(sc),
                                           "why": "low"})
                continue
            # 时序一致性：英雄在相邻帧之间一定连续出现（小地图上最快也就
            # 每帧移动 2~3px），而地图的偶发变化、压缩块噪声不会。要求
            # 候选中心在上一帧的差分遮罩里“踩到”，否则只接受高置信的
            # （新进入视野的英雄通常外观很干净，分数很高）。
            if self.temporal and prev is not None:
                xi0, yi0 = int(round(x)), int(round(y))
                seen = (0 <= yi0 < prev.shape[0] and 0 <= xi0 < prev.shape[1]
                        and prev[yi0, xi0] > 0)
                if not seen and sc < self.strong_min:
                    self.stats["rejected"] += 1
                    self.stats["temporal_rej"] = self.stats.get("temporal_rej", 0) + 1
                    self.last_rejected.append({"x": float(x), "y": float(y),
                                               "r": float(r), "sc": float(sc),
                                               "why": "temporal"})
                    continue
            team, tfrac = ring_team(ref, x, y, self.r_typ)
            conf = float(np.clip(0.65 * sc + 0.35 * min(1.0, tfrac * 2.0), 0.0, 1.0))
            xi, yi = int(round(x)), int(round(y))
            rr = int(round(r))
            out.append(Detection(x=x, y=y, r=r, team=team, conf=conf,
                                 bbox=(max(0, xi - rr), max(0, yi - rr),
                                       2 * rr, 2 * rr)))
        self._prev_mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
        if keep_masks:
            self.last_masks = {"diff": mask}
        out = self._dedup(out, mask)
        if self.refine and out:
            out = self._refine_blobs(ref, mask, out)
        if self.persist_veto and out:
            out = self._persist_veto(out)
        if self.template_memory:
            out = self._apply_template_memory(ref, out)
        if self.static_scan:
            out = self._static_corners(ref, out)
        return out

    def _static_corners(self, ref: np.ndarray,
                        out: List[Detection]) -> List[Detection]:
        """补检「从背景校准起就没动过」的英雄。

        背景是整段录像的逐像素中位数，一个从校准那一刻就站在泉水里的英雄
        本来就在背景里，差分恒为 0——后面所有机制（霍夫 ∩ 遮罩、判别器、
        模板记忆）都救不了它，因为它从来没有被检出过，也就没有记忆可言
        （实测 f660 泉水里那枚英雄，检不出、也补不回）。

        补检范围刻意限死在**两个出生点角落**（各取 22% 见方）：全图静态扫描
        会把炮塔、野怪营地一起提上来，而泉水角落只有基座装饰和这一枚英雄。
        三道闸门保证不误伤装饰：
          · 判别器 ≥0.90（英雄头像原画得分普遍 0.95+，基座装饰 0.92 左右）
          · 队色描边占比 ≥0.60（英雄有饱和圆环，装饰只有 0.4）
          · 同位置连续 3 帧都命中（偶发噪声过不了）
        输出的置信度压到 0.62，低于常规直接检出，避免在去重时压掉真身。
        """
        H, W = ref.shape[:2]
        r = float(self.r_typ)
        S = float(min(H, W))
        boxes = [(0, 0, int(0.22 * W), int(0.22 * H)),
                 (int(0.78 * W), int(0.78 * H), W, H)]
        found: List[Detection] = []
        seen: Dict[Tuple[int, int], int] = {}
        for (xa, ya, xb, yb) in boxes:
            sub = ref[ya:yb, xa:xb]
            if sub.shape[0] < 16 or sub.shape[1] < 16:
                continue
            gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
            cc = cv2.HoughCircles(cv2.medianBlur(gray, 3), cv2.HOUGH_GRADIENT,
                                  dp=1.2, minDist=max(8, int(0.8 * r)),
                                  param1=90, param2=max(8.0, 0.055 * S),
                                  minRadius=max(6, int(round(0.8 * r))),
                                  maxRadius=max(9, int(round(1.9 * r))))
            if cc is None:
                continue
            full = np.full((H, W), 255, np.uint8)
            for x, y, rr in cc[0]:
                gx, gy = float(x) + xa, float(y) + ya
                if any(float(np.hypot(gx - d.x, gy - d.y)) < 1.6 * r
                       for d in out + found):
                    continue
                _t, tf = ring_team(ref, gx, gy, r)
                if tf < self.static_ring:
                    continue
                sc = self.judge(candidate_features(ref, full, gx, gy, r))
                if sc < self.static_judge:
                    continue
                found.append(Detection(
                    x=gx, y=gy, r=float(rr), team=_t,
                    conf=self.static_conf,
                    bbox=(max(0, int(gx - rr)), max(0, int(gy - rr)),
                          2 * int(rr), 2 * int(rr))))
                seen[(int(gx) // 6, int(gy) // 6)] = 1
        # 同位置连续命中才认：偶发的圆（水面、特效）过不了这一关
        stable: List[Detection] = []
        for d in found:
            k = (int(d.x) // 6, int(d.y) // 6)
            self._static_hits[k] = self._static_hits.get(k, 0) + 1
            if self._static_hits[k] >= self.static_frames:
                stable.append(d)
        for k in list(self._static_hits):
            if k not in seen:
                self._static_hits[k] = 0
        if stable:
            self.stats["static_found"] = self.stats.get("static_found", 0) + len(stable)
            out = self._dedup(out + stable, np.zeros((H, W), np.uint8))
        return out

    def _persist_veto(self, out: List[Detection]) -> List[Detection]:
        """否决「长期原地不动且低置信」的检测。

        塔被拆、守卫消失这类地图状态变化会在差分遮罩里留下一块亮区，霍夫
        每帧都能在上面找到圆，判别器给的分数又恰好过线。针对这类误报有两条
        互补判据，都只作用在低置信（conf < persist_conf_max）的直接检测上：

        1) 静止结构否决：同一位置长期反复出现低置信检测（cnt_low 高）——
           真英雄不会几十秒钉在同一个像素上；
        2) 新生否决：候选位置在最近若干帧里**完全没有**检测历史（cnt_all
           为 0）——真英雄每帧只移动几像素，必然留下连续轨迹，而地图偶变
           是凭空冒出来的（实测左侧假目标 32/54 帧断断续续出现）。

        重叠补救（from_refine）和模板记忆恢复天然豁免：前者是被压住英雄
        的第一次亮相，本来就没有历史；后者在否决之后才加入。
        """
        r_typ = float(self.r_typ)
        near = 0.9 * r_typ
        kept: List[Detection] = []
        for d in out:
            low = d.conf < self.persist_conf_max
            if not low or d.from_refine:
                kept.append(d)
                continue
            cnt_all = 0
            cnt_low = 0
            for frame_pos in self._hist:
                hit_all = hit_low = False
                for (hx, hy, hlow) in frame_pos:
                    if abs(hx - d.x) <= near and abs(hy - d.y) <= near:
                        hit_all = True
                        if hlow:
                            hit_low = True
                if hit_all:
                    cnt_all += 1
                if hit_low:
                    cnt_low += 1
            if cnt_low >= self.persist_min:
                self.stats["persist_veto"] = self.stats.get("persist_veto", 0) + 1
                continue
            if cnt_all < self.birth_min:
                self.stats["birth_veto"] = self.stats.get("birth_veto", 0) + 1
                continue
            kept.append(d)
        self._hist.append([(float(d.x), float(d.y),
                            d.conf < self.persist_conf_max) for d in out])
        if len(self._hist) > self.persist_window:
            del self._hist[:len(self._hist) - self.persist_window]
        return kept

    def _apply_template_memory(self, ref: np.ndarray,
                               out: List[Detection]) -> List[Detection]:
        """用近期高置信检出的局部模板补回短暂消失的英雄。

        背景差分对静止目标天然失效，霍夫又会漏掉互相压住/贴边的圆。真英雄
        一旦消失，往往前十帧刚刚被高置信检出过（实测 f660/f960 的泉水英雄
        都是这种情况）。因此只为这些既有检测保存一个小模板；后续丢失时在
        原位置附近做 NCC，匹配失败则按时过期，不做全图静态扫描。
        """
        if not out and not self._memory:
            return out
        r_typ = float(self.r_typ)
        # 闸门要盖得住英雄在两次直接检出之间的位移；太紧会让锚点更新不上，
        # 记忆就对着旧位置不断发幽灵（实测 23px 的位移就漏配了）。
        gate = 2.6 * r_typ
        pairs = []
        for mi, m in enumerate(self._memory):
            for di, d in enumerate(out):
                dist = float(np.hypot(d.x - m["x"], d.y - m["y"]))
                if dist <= gate:
                    pairs.append((dist, mi, di))
        pairs.sort(key=lambda p: p[0])
        used_m, used_d = set(), set()
        matched: Dict[int, int] = {}
        for _dist, mi, di in pairs:
            if mi in used_m or di in used_d:
                continue
            used_m.add(mi)
            used_d.add(di)
            matched[mi] = di
        for mi, m in enumerate(self._memory):
            m["miss"] += 1
        for mi, di in matched.items():
            m = self._memory[mi]
            d = out[di]
            m.update(x=float(d.x), y=float(d.y), r=float(d.r),
                     team=d.team, conf=float(d.conf), miss=0,
                     hits=int(m["hits"]) + 1)
            if d.conf >= self.memory_seed:
                m["tpl"] = patch(ref, d.x, d.y, r_typ, sz=24, pad=1.9)

        recovered: List[Detection] = []
        search = int(round(1.4 * r_typ))
        for m in self._memory:
            if m["miss"] == 0 or m["miss"] > self.memory_max_miss:
                continue
            tpl = m.get("tpl")
            if tpl is None:
                continue
            th, tw = tpl.shape[:2]
            cx, cy = int(round(m["x"])), int(round(m["y"]))
            x0, y0 = cx - tw // 2 - search, cy - th // 2 - search
            x1, y1 = x0 + tw + 2 * search, y0 + th + 2 * search
            if x0 < 0 or y0 < 0 or x1 > ref.shape[1] or y1 > ref.shape[0]:
                continue
            win = ref[y0:y1, x0:x1]
            res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
            _mn, mx, _mnl, loc = cv2.minMaxLoc(res)
            if not np.isfinite(mx) or mx < self.memory_ncc:
                continue
            gx = float(x0 + loc[0] + tw // 2)
            gy = float(y0 + loc[1] + th // 2)
            if any(float(np.hypot(gx - d.x, gy - d.y)) < 1.2 * r_typ
                   for d in out + recovered):
                continue
            # 记忆恢复必须踩在队色描边上。英雄图标一定有饱和的蓝/红圆环，
            # 而水面、装饰、塔基没有——这条把 NCC 放宽后漏进来的假恢复挡住
            # （实测 NCC 0.50 时 f810 在河道和野区各多出一个假目标）。
            _team_m, tf_m = ring_team(ref, gx, gy, r_typ)
            if tf_m < self.memory_ring:
                continue
            rr = max(6.0, float(m["r"]))
            xi, yi = int(round(gx)), int(round(gy))
            ri = int(round(rr))
            conf = float(np.clip(m["conf"] * (0.72 + 0.28 * mx)
                                 * (0.93 ** int(m["miss"])), 0.0, 0.85))
            if conf < self.memory_conf_min:
                # 恢复结果直接按输出置信度把关：真英雄的模板相似度和锚点
                # 置信度都很高（输出 ~0.8），而错位恢复的产物只有 0.2 上下
                # （实测 f810 的假恢复 c0.22）。这条同时挡住置信度被老化到 0
                # 的幽灵——之前每次恢复都会再乘一次衰减因子却没写回记忆，
                # 几十帧后稳定滑到 0（实测出现过 conf=0.00 的检测）。
                continue
            recovered.append(Detection(
                x=gx, y=gy, r=rr, team=m["team"], conf=conf,
                bbox=(max(0, xi - ri), max(0, yi - ri), 2 * ri, 2 * ri)))
            # 锚点保持最后一次直接检出的位置，不跟随 NCC 峰移动——否则每次
            # 恢复的轻微偏移会逐帧累积，锚点慢慢漂到旁边的空地上，最后变成
            # 和真身并存的幽灵（实测 f2160 泉水英雄被复制成两个圈）。
            self.stats["memory_recovered"] = self.stats.get("memory_recovered", 0) + 1

        for di, d in enumerate(out):
            if di in used_d or d.conf < self.memory_seed:
                continue
            # 已有邻近锚点就不再建档。否则同一英雄会攒出多个锚点：直接检测
            # 总配给最近的那个，剩下的锚点永远「失踪→恢复」，在英雄旁边持续
            # 发幽灵（实测 f2160 泉水英雄旁边多出的 c0.15 检测就是这么来的）。
            if any(float(np.hypot(d.x - m["x"], d.y - m["y"])) <= gate
                   for m in self._memory):
                continue
            self._memory.append({
                "x": float(d.x), "y": float(d.y), "r": float(d.r),
                "team": d.team, "conf": float(d.conf), "miss": 0, "hits": 1,
                "tpl": patch(ref, d.x, d.y, r_typ, sz=24, pad=1.9),
            })
        # 合并重复锚点（历史原因已产生的），保留轨迹更长的那个
        merged: List[dict] = []
        for m in sorted(self._memory, key=lambda m: -int(m["hits"])):
            if any(float(np.hypot(m["x"] - k["x"], m["y"] - k["y"]))
                   < 1.8 * r_typ for k in merged):
                continue
            merged.append(m)
        self._memory = merged
        self._memory = [m for m in self._memory
                        if m["miss"] <= self.memory_max_miss]
        return self._dedup(out + recovered, np.zeros(ref.shape[:2], np.uint8))

    def _refine_blobs(self, ref: np.ndarray, mask: np.ndarray,
                      out: List[Detection]) -> List[Detection]:
        """补救「两枚英雄图标互相压住、只检出一个」的情况。

        这是整条链路最主要的漏检来源：两个英雄贴在一起时它们在差分遮罩里
        是**一块**连通域，全局霍夫为了压住整图的误报把灵敏度调得较高，被
        压住的那一枚圆边被切断，拿不到投票，于是整帧消失一个英雄（实测
        f960/f1410 中路那对红环/蓝环英雄、f660 左上角那对）。

        做法上刻意做窄：只处理「面积明显大于单枚图标、但里面只有一个检出」
        的连通域，在该连通域的小窗口内单独跑一次低门槛霍夫，新圆必须落在
        遮罩上、离已有检出至少 1.15r、且通过同一个判别器。这样常规帧
        （英雄分散）完全不受影响，也不会像全局降门槛那样把炮塔堆/河道全
        提上来（实测全局降到 0.048*S 时 f810 单帧从 5 个涨到 10 个）。
        """
        H, W = mask.shape[:2]
        r = float(self.r_typ)
        icon_area = float(np.pi * r * r)
        S = float(min(mask.shape[:2]))
        nl, lab, st, _c = cv2.connectedComponentsWithStats(
            (mask > 0).astype(np.uint8), 8)
        if nl <= 1:
            return out
        cnt: Dict[int, int] = {}
        for d in out:
            x, y = int(round(d.x)), int(round(d.y))
            if 0 <= y < H and 0 <= x < W:
                c = int(lab[y, x])
                if c > 0:
                    cnt[c] = cnt.get(c, 0) + 1
        extra: List[Detection] = []
        for i in range(1, nl):
            a = int(st[i, cv2.CC_STAT_AREA])
            if a < 1.45 * icon_area or cnt.get(i, 0) != 1:
                continue
            x0, y0 = int(st[i, cv2.CC_STAT_LEFT]), int(st[i, cv2.CC_STAT_TOP])
            w, h = int(st[i, cv2.CC_STAT_WIDTH]), int(st[i, cv2.CC_STAT_HEIGHT])
            pad = int(round(0.6 * r))
            xa, ya = max(0, x0 - pad), max(0, y0 - pad)
            xb, yb = min(W, x0 + w + pad), min(H, y0 + h + pad)
            sub = ref[ya:yb, xa:xb]
            if sub.shape[0] < 12 or sub.shape[1] < 12:
                continue
            gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
            cc = cv2.HoughCircles(cv2.medianBlur(gray, 3), cv2.HOUGH_GRADIENT,
                                  dp=1.2, minDist=max(6, int(0.5 * r)),
                                  param1=90, param2=max(9.0, 0.058 * S),
                                  minRadius=max(6, int(round(0.75 * r))),
                                  maxRadius=max(9, int(round(1.6 * r))))
            if cc is None:
                continue
            host = [d for d in out
                    if int(round(d.x)) >= xa and int(round(d.x)) < xb
                    and int(round(d.y)) >= ya and int(round(d.y)) < yb]
            # 一个可疑团块最多补 1 个：团战里叠住的多半只有两枚图标，
            # 补多了就是拿误报换假召回（实测放成无限补时单帧涨到 12 个）。
            best = None
            for x, y, rr in cc[0]:
                gx, gy = float(x) + xa, float(y) + ya
                xi, yi = int(round(gx)), int(round(gy))
                if not (0 <= yi < H and 0 <= xi < W) or mask[yi, xi] == 0:
                    continue
                dist = min([float(np.hypot(gx - d.x, gy - d.y)) for d in out + extra]
                           or [1e9])
                # 上限放到 4r：贴得极近的（1.2~2.2r）是图标互相压住，边缘被
                # 河道/小兵差分连成一片的（3~4r）也会进同一个连通域。实测
                # f1410 右下金髪英雄距宿主 35px≈3.2r，卡 2.6r 就漏掉了。
                if not (1.15 * r <= dist <= 4.0 * r):
                    continue
                # 半径必须和宿主检出同一量级；差太多说明是团块边缘的大圆
                if host and host[0].r > 0:
                    if not (0.6 <= rr / host[0].r <= 1.55):
                        continue
                f = candidate_features(ref, mask, gx, gy, r)
                sc = self.judge(f)
                if sc < max(self.score_min, 0.32):
                    continue
                if best is None or sc > best[0]:
                    best = (sc, gx, gy, float(rr))
            if best is None:
                continue
            sc, gx, gy, rr = best
            xi, yi = int(round(gx)), int(round(gy))
            team, tfrac = ring_team(ref, gx, gy, r)
            conf = float(np.clip(0.65 * sc + 0.35 * min(1.0, tfrac * 2.0), 0.0, 1.0))
            rr_i = int(round(rr))
            extra.append(Detection(
                x=gx, y=gy, r=rr, team=team, conf=conf,
                bbox=(max(0, xi - rr_i), max(0, yi - rr_i), 2 * rr_i, 2 * rr_i),
                from_refine=True))
        if extra:
            self.stats["refine"] = self.stats.get("refine", 0) + len(extra)
        return out + extra

    def _dedup(self, dets: List[Detection], mask: np.ndarray) -> List[Detection]:
        """同一枚英雄图标上只留一个检测。

        霍夫在一枚图标上会给出好几个圆：外圈队色环、内圈头像、旁边高光弧
        各成一个，圆心相差 1.0~1.8 个 r_typ（实测 f660 中路一个英雄被圈了
        3 次、右下角被圈了 2 次）。判据不能用固定的 r_typ 倍数——图标本身
        半径就有 12~21px 的差异，拿固定 2r_typ 当门限会把「两个贴在一起的
        英雄」一起合掉（实测中路那对红环/蓝环英雄正好落在 20~22px）。

        所以用**两个圆中较小的那个半径**当尺度：distance < k*min(r_i, r_j) 才
        算重复（小圆是大圆身上的一个杂散圆，它的圆心离大圆圆心不超过自己
        半径的 1.6 倍）。实测两类样本分得很开：重复对落在 0.94~1.47，两个
        真英雄（哪怕图标已经互相压住）都在 1.84 以上，k 取中间值 1.6 有
        0.2 以上的余量，比拿半径均值当尺度稳得多。
        """
        if len(dets) < 2:
            return dets
        order = sorted(range(len(dets)), key=lambda i: -dets[i].conf)
        keep: List[Detection] = []
        for i in order:
            d = dets[i]
            # 重叠补救的产物天然和被压住的那个英雄靠得很近：它已经通过了
            # 「离所有既有检测 ≥1.15r、半径同量级、判别器高分」三重校验，
            # 再让半径尺度去重过一遍反而会把它当成重复删掉（实测 f1410 中路
            # 那对英雄被补救出来后，间距 23.3px < 1.6*15.9=25.4 被判重复，
            # 整帧少一个人）。所以它既不参与被删，也不去删别人。
            if d.from_refine:
                keep.append(d)
                continue
            dup = False
            for k in keep:
                if k.from_refine:
                    continue
                scale = min(d.r, k.r)
                if float(np.hypot(d.x - k.x, d.y - k.y)) < self.dedup_k * scale:
                    dup = True
                    break
            if dup:
                self.stats["dedup"] = self.stats.get("dedup", 0) + 1
                continue
            keep.append(d)
        return keep
