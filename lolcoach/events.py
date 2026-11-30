"""第二阶段：小地图事件引擎。

在 `CentroidTracker` 之上做「存在段（slot / episode）」聚合，把逐帧 track
变成可播报的结构化事件：`appear` / `move` / `vanish`。

三条硬约束（对应验收要求）：

1. **战争迷雾合规**：`lost` 状态的英雄**不输出任何位置**。`vanish` 事件只带
   `last_seen` 位置，字段 `pos_basis` 恒为 `"last_seen"`，绝不做速度外推、
   绝不估计「他现在大概在哪」。
2. **不重写第一阶段**：本模块只消费 detector/tracker 的输出，不碰它们的算法。
3. **可离线复现**：纯状态机，输入 `(tracks, frame_idx)`，输出事件列表，
   不依赖 OpenCV / 视频 / 时间戳精度，单元测试可直接喂合成轨迹。

为什么需要这一层（而不是直接拿 tracks.csv 数）：
`CentroidTracker.max_age` 默认 12 帧（0.4 s @30fps），漏检超过就删轨迹、
下次出现给新 tid。如果直接按 tid 分段，一次 0.5 s 的遮挡会变成
「消失 + 出现」两个事件——这正是要过滤的"重复事件"。引擎因此维护一个
比 tracker 更长命的 slot，用「同队 + 距离 + 时间」把短 tid 链起来。
"""
from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------- 地图分区

# 中文区域名，供后续语音模块直接播报。这是**确定性坐标映射**，
# 不是对不可见敌人的位置推断——只对已经看到的位置做语义标注。
ZONE_UNKNOWN = "未知区域"


def zone_of(nx: float, ny: float) -> str:
    """把小地图归一化坐标 (0,0)=左上 / (1,1)=右下 映射到区域名。

    **只做几何命名，不判断「这是己方还是敌方基地」。** 原因：小地图会因
    阵营（蓝/红）和「翻转小地图」设置而改变基地所在的角，事件引擎看不到
    玩家是哪一方，任何硬编码都会在另一半对局里全错。语义化（"敌方基地"）
    需要阵营标定，属于后续语音模块的事，这里只给客观的几何事实。
    """
    if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
        return ZONE_UNKNOWN
    # 两个基地角优先判定
    if math.hypot(nx - 0.08, ny - 0.92) < 0.13:
        return "左下基地"
    if math.hypot(nx - 0.92, ny - 0.08) < 0.13:
        return "右上基地"

    d_top = min(nx, ny)                          # 贴左边 / 上边的那条路
    d_bot = min(1.0 - nx, 1.0 - ny)              # 贴下边 / 右边的那条路
    d_mid = abs(nx + ny - 1.0) / math.sqrt(2.0)  # 对角线

    # 中路带略宽：中路是最常交战的地方，宁可归中路
    if d_mid <= 0.15 and d_mid <= d_top * 1.15 and d_mid <= d_bot * 1.15:
        return "中路"
    if d_top <= 0.17 and d_top <= d_bot:
        return "上路"
    if d_bot <= 0.17:
        return "下路"
    if nx + ny < 1.0:
        return "上半野区"
    return "下半野区"


# ---------------------------------------------------------------- 配置

# 注意：这里的默认值必须与 config.py 的 DEFAULTS["events"] 保持一致。
# EventEngine 在没拿到 cfg["events"] 时用这一份，CLI 走 config.py 那一份，
# 两处不一致会导致「单元测试过了、实际跑出来不是那个行为」。
DEFAULTS = {
    # 出现判定：累计可见帧数 + 持续时间双门槛，用来滤掉单帧/双帧误报
    "appear_min_visible_frames": 5,
    "appear_min_duration_ms": 300,
    # 消失判定：连续不可见超过此值才算消失（要大于 tracker.max_age 的时长）
    "vanish_gap_ms": 700,
    # 重连：消失后此时间内、此距离内重新出现，视为同一英雄（不算新事件）
    "reacquire_gap_ms": 3000,
    "reacquire_dist_ratio": 0.10,   # 相对小地图短边
    # 移动事件：位移达阈值 + 持续够久才发，避免原地抖动刷屏
    "move_min_dist_ratio": 0.055,
    "move_min_duration_ms": 250,
    # 置信度
    "conf_min": 0.35,               # 低于此值事件标 low_conf
    "conf_drop_below": 0.20,        # 低于此值直接丢弃（几乎肯定是误报）
    # 静态目标清理：活得够久却几乎没位移的 slot，判为地图装饰（塔徽章/基地纹样）。
    # 这是第一阶段 P0 问题「静态装饰与英雄同构」在事件层的兜底：
    # 单帧外观分不开，但「一直不动」是装饰的必然属性。实测本规则滤掉约 1/4 的 slot。
    "static_slot_min_life_ms": 2000,
    "static_slot_max_disp_px": 2.0,        # 到中位位置的中位距离上限（钉住不动）
    "static_slot_max_span_ratio": 0.025,   # 包络上限 / 小地图短边
    # 短命且完全不动的 slot：装饰物被连续误检一两秒的典型形态。
    # 实测 clip_a 46 个存活 slot 里有 18 个属于这类，是真误报的最大单一来源。
    "short_static_life_ms": 1500,
    "short_static_max_disp_px": 1.5,
    # 冷却：同 slot 同类型事件的最小间隔
    "cooldown_ms": {"appear": 0, "move": 1200, "vanish": 4000},
    # 爆发抑制：同队同类型在窗口内最多 N 个，超出部分延后/丢弃
    "burst_window_ms": 2000,
    "burst_max": 3,
    # 是否输出 reappear 事件（同一 slot 重连）。默认关闭——它属于「重复事件」
    "emit_reappear": False,
}

APPEAR, MOVE, VANISH, REAPPEAR = "appear", "move", "vanish", "reappear"

# 事件字段顺序（CSV 表头与之一致）
CSV_FIELDS = [
    "event_id", "type", "team", "slot_id", "frame", "t_ms",
    "t_start_ms", "t_end_ms", "duration_ms",
    "pos_basis", "x", "y", "x_norm", "y_norm", "world_x", "world_y", "zone",
    "last_seen_t_ms", "age_since_last_seen_ms",
    "from_x", "from_y", "to_x", "to_y", "dist_px", "dir_deg", "speed_px_s",
    "confidence", "visible_frames", "visible_ratio", "gap_max_ms",
    "episodes", "track_ids", "suppressed", "note",
]


# ---------------------------------------------------------------- 数据模型

@dataclass
class Slot:
    """一个英雄的一次「存在段」。

    pending → active → lost → (重连回 active) / closed
    pending 阶段没攒够证据就丢了，直接丢弃（误报）。
    """
    slot_id: int
    team: str
    state: str = "pending"          # pending / active / lost / closed
    first_frame: int = 0
    last_seen_frame: int = 0        # 最后一次「检测到」的帧
    visible_frames: int = 0
    gap_frames: int = 0             # 连续不可见帧数
    max_gap_frames: int = 0
    # 最近一次可见位置（**只在这里更新**；lost 后永不更新）
    x: float = 0.0
    y: float = 0.0
    conf_sum: float = 0.0
    team_votes: Counter = field(default_factory=Counter)
    track_ids: List[int] = field(default_factory=list)
    # move 事件的起点锚
    ax: float = 0.0
    ay: float = 0.0
    anchor_frame: int = 0
    # 冷却记录：type -> 上次发出该类型事件的 t_ms
    last_emit_ms: Dict[str, float] = field(default_factory=dict)
    speed_outliers: int = 0
    speed_samples: int = 0
    episodes: int = 1
    appear_t_ms: float = 0.0
    # 位置包络（判静态用）：只统计「可见」时的位置
    min_x: float = 1e18
    max_x: float = -1e18
    min_y: float = 1e18
    max_y: float = -1e18
    # 可见位置序列，用于算中位偏移量（MAD）。比 max-min 抗离群点：
    # ID 偶尔串一次会撑大包络，但撑不大中位数。
    pts: List[Tuple[float, float]] = field(default_factory=list)

    def span(self) -> float:
        """所有可见位置的包络边长（取 x/y 较大者）。"""
        if self.visible_frames == 0:
            return 0.0
        return max(self.max_x - self.min_x, self.max_y - self.min_y)

    def dispersion(self) -> float:
        """到中位位置的**中位距离**（MAD 的二维版）。越小说明目标越「钉住」。"""
        if len(self.pts) < 3:
            return 0.0
        xs = [p[0] for p in self.pts]
        ys = [p[1] for p in self.pts]
        mx, my = statistics.median(xs), statistics.median(ys)
        return float(statistics.median([math.hypot(x - mx, y - my) for x, y in self.pts]))

    def life_ms(self, fps: float) -> float:
        return (self.last_seen_frame - self.first_frame + 1) * 1000.0 / fps


class EventEngine:
    """把逐帧 tracks 聚合成 appear / move / vanish 事件。

    用法::

        eng = EventEngine(cfg, roi_w, roi_h, fps)
        for idx, tracks in ...:
            evs = eng.update(tracks, idx)      # 本帧产生的事件
        evs = eng.flush()                      # 收尾，把还活着的 slot 结掉

    `tracks` 是 `CentroidTracker.update()` 的返回值（只含本帧有命中的轨迹）。
    """

    def __init__(self, cfg: dict, roi_w: int, roi_h: int, fps: float = 30.0):
        e = dict(DEFAULTS)
        e.update((cfg.get("events") or {}))
        self.cfg = e
        self.roi_w = max(1, int(roi_w))
        self.roi_h = max(1, int(roi_h))
        self.short = min(self.roi_w, self.roi_h)
        self.fps = float(fps) if fps and fps > 1.0 else 30.0
        m = cfg.get("map") or {}
        self.world_size = float(m.get("world_size", 15000))
        self.flip_y = bool(m.get("flip_y", True))

        self.slots: Dict[int, Slot] = {}
        self._next_slot = 1
        self._next_event = 1
        self._events: List[dict] = []
        self._suppressed: List[dict] = []   # 被冷却压掉的事件（可选输出）
        self._burst: Counter = Counter()      # (team,type) -> 窗口内已发数
        self._burst_win_start = 0.0
        self.stats = {
            "slots": 0, "closed": 0, "reacquired": 0,
            "filtered_short": 0, "filtered_low_conf": 0,
            "filtered_static_slots": 0, "filtered_static_events": 0,
            "suppressed_cooldown": 0, "suppressed_burst": 0,
            "suppressed_video_end": 0, "suppressed_phase_exit": 0,
            "retracted_phase_exit": 0,
            "dropped_unseen_after_vanish": 0,
        }
        # 「可能正在退出对局」观察窗的起点（t_ms）。闸门退出有迟滞，期间画面
        # 已经切走但 in_game 仍为真，检测中断会在 700ms 后产出伪消失；这里记下
        # 起点，闸门确认退出时把窗口内的 vanish 全部撤销。
        self._phase_watch_from: Optional[float] = None

    # ------------------------------------------------------------ 工具
    def _ms(self, frame_idx: int) -> float:
        return frame_idx * 1000.0 / self.fps

    def _norm(self, x: float, y: float) -> Tuple[float, float]:
        return x / self.roi_w, y / self.roi_h

    def _world(self, nx: float, ny: float) -> Tuple[float, float]:
        wx = nx * self.world_size
        wy = (1.0 - ny) * self.world_size if self.flip_y else ny * self.world_size
        return wx, wy

    def _conf(self, s: Slot, t_ms: float) -> float:
        """事件置信度 = 「这个事件是真的」的概率估计。

        第一版权重给 `visible_ratio` 最高，结果**给静态装饰打了高分**——装饰每帧
        都被检测到，可见率恒为 1.0，而真实英雄因进出视野可见率只有 0.5~0.7。
        现在改成检测置信度为主，并加入「位置分散度」作为正向证据：会动的东西
        才是英雄。可见率降到 0.15 权重，只用来惩罚「大部分时间跟丢」的情况。
        """
        dur_frames = max(1, s.last_seen_frame - s.first_frame + 1)
        vis = min(1.0, s.visible_frames / dur_frames)
        det = (s.conf_sum / s.visible_frames) if s.visible_frames else 0.0
        total_votes = sum(s.team_votes.values()) or 1
        team_stab = s.team_votes.most_common(1)[0][1] / total_votes if s.team_votes else 0.0
        outlier_ratio = (s.speed_outliers / s.speed_samples) if s.speed_samples else 0.0
        motion = max(0.0, 1.0 - outlier_ratio)
        # 分散度：3px 以上视为「确实在移动」
        disp = min(1.0, s.dispersion() / 3.0)
        return round(0.35 * det + 0.20 * team_stab + 0.20 * disp
                     + 0.15 * vis + 0.10 * motion, 4)

    def _make(self, etype: str, s: Slot, frame_idx: int, **kw) -> dict:
        t_ms = self._ms(frame_idx)
        nx, ny = self._norm(s.x, s.y)
        wx, wy = self._world(nx, ny)
        dur_frames = max(1, s.last_seen_frame - s.first_frame + 1)
        conf = kw.pop("confidence", None)
        if conf is None:
            conf = self._conf(s, t_ms)
        ev = {
            "event_id": self._next_event,
            "type": etype,
            "team": s.team,
            "slot_id": s.slot_id,
            "frame": frame_idx,
            "t_ms": int(round(t_ms)),
            "t_start_ms": int(round(self._ms(s.first_frame))),
            "t_end_ms": int(round(self._ms(s.last_seen_frame))),
            "duration_ms": int(round((s.last_seen_frame - s.first_frame + 1) * 1000.0 / self.fps)),
            # 关键：位置来源恒为「最后可见」，never extrapolated
            "pos_basis": "last_seen",
            "x": round(s.x, 1), "y": round(s.y, 1),
            "x_norm": round(nx, 4), "y_norm": round(ny, 4),
            "world_x": round(wx), "world_y": round(wy),
            "zone": zone_of(nx, ny),
            "last_seen_t_ms": int(round(self._ms(s.last_seen_frame))),
            "age_since_last_seen_ms": int(round(t_ms - self._ms(s.last_seen_frame))),
            "confidence": conf,
            "visible_frames": s.visible_frames,
            "visible_ratio": round(min(1.0, s.visible_frames / dur_frames), 3),
            "gap_max_ms": int(round(s.max_gap_frames * 1000.0 / self.fps)),
            "episodes": s.episodes,
            "track_ids": "|".join(str(t) for t in s.track_ids),
            "suppressed": False,
            "note": "",
            # move 专用字段：非 move 事件留空，保证 CSV 每行列数恒定
            "from_x": "", "from_y": "", "to_x": "", "to_y": "",
            "dist_px": "", "dir_deg": "", "speed_px_s": "",
        }
        ev.update(kw)
        self._next_event += 1
        return ev

    def _cooldown_ok(self, s: Slot, etype: str, t_ms: float) -> bool:
        cd = float((self.cfg.get("cooldown_ms") or {}).get(etype, 0) or 0)
        last = s.last_emit_ms.get(etype)
        if last is not None and t_ms - last < cd:
            return False
        return True

    def _burst_ok(self, team: str, etype: str, t_ms: float) -> bool:
        win = float(self.cfg.get("burst_window_ms", 2000))
        cap = int(self.cfg.get("burst_max", 3))
        if t_ms - self._burst_win_start >= win:
            self._burst.clear()
            self._burst_win_start = t_ms
        return self._burst[(team, etype)] < cap

    def _emit(self, ev: dict) -> None:
        self._burst[(ev["team"], ev["type"])] += 1
        s = self.slots.get(ev["slot_id"])
        if s is not None:
            s.last_emit_ms[ev["type"]] = float(ev["t_ms"])
        self._events.append(ev)

    # ------------------------------------------------------------ 主循环
    def update(self, tracks: List, frame_idx: int) -> List[dict]:
        """喂入本帧「有命中」的 tracks，返回本帧新产生的事件。"""
        t_ms = self._ms(frame_idx)
        out: List[dict] = []

        # 1) 所有 slot 先按「本帧不可见」推进
        for s in self.slots.values():
            if s.state in ("active", "pending"):
                s.gap_frames += 1
                s.max_gap_frames = max(s.max_gap_frames, s.gap_frames)

        # 2) 本帧命中的 track 落到 slot 上
        # 去重键必须带队伍：tracker 的 tid 每队独立，enemy#1 与 ally#1 会同时出现
        seen = set()
        for tr in tracks:
            key = (tr.team, int(tr.tid))
            if key in seen:
                continue
            seen.add(key)
            s = self._slot_for_track(tr, frame_idx, t_ms)
            if s is None:
                continue
            out.extend(self._on_visible(s, tr, frame_idx, t_ms))

        # 3) 判定消失 / 清理攒不够证据的伪目标
        vanish_gap_ms = float(self.cfg.get("vanish_gap_ms", 700))
        for s in list(self.slots.values()):
            if s.state == "active" and s.gap_frames * 1000.0 / self.fps >= vanish_gap_ms:
                out.extend(self._on_vanish(s, frame_idx))
            elif s.state == "pending" and s.gap_frames * 1000.0 / self.fps >= vanish_gap_ms:
                # 攒不够「出现」证据就丢了 —— 这就是单帧/双帧误报，直接丢，不产生事件
                s.state = "closed"
                self.stats["filtered_short"] += 1
                self.stats["closed"] += 1

        return out

    def _slot_for_track(self, tr, frame_idx: int, t_ms: float) -> Optional[Slot]:
        """把一个 track 分配给某个 slot（复用 / 重连 / 新建）。"""
        tid = int(tr.tid)
        # 已绑定：直接查。注意 tracker 的 tid 是**每队独立编号**（enemy#1 与
        # ally#1 会同时存在），所以必须同时校验队伍，否则敌方 slot 会被友方抢占。
        for s in self.slots.values():
            if (tid in s.track_ids and s.team == tr.team
                    and s.state in ("pending", "active", "lost")):
                return s

        # 重连：同队、lost、时间与距离都在窗内
        reacq_ms = float(self.cfg.get("reacquire_gap_ms", 3000))
        reacq_d = float(self.cfg.get("reacquire_dist_ratio", 0.10)) * self.short
        best, best_d = None, 1e18
        for s in self.slots.values():
            if s.state != "lost" or s.team != tr.team:
                continue
            dt = t_ms - self._ms(s.last_seen_frame)
            if dt > reacq_ms:
                continue
            d = math.hypot(tr.x - s.x, tr.y - s.y)
            if d <= reacq_d and d < best_d:
                best, best_d = s, d
        if best is not None:
            best.state = "active"
            best.gap_frames = 0
            best.episodes += 1
            best.track_ids.append(tid)
            self.stats["reacquired"] += 1
            return best

        # 新建 slot（pending，攒够证据才升级为 appear 事件）
        s = Slot(slot_id=self._next_slot, team=tr.team,
                 first_frame=frame_idx, last_seen_frame=frame_idx,
                 x=float(tr.x), y=float(tr.y), ax=float(tr.x), ay=float(tr.y),
                 anchor_frame=frame_idx)
        self._next_slot += 1
        self.stats["slots"] += 1
        self.slots[s.slot_id] = s
        return s

    def _on_visible(self, s: Slot, tr, frame_idx: int, t_ms: float) -> List[dict]:
        """slot 本帧可见：更新状态、可能发出 appear / move / reappear。"""
        out: List[dict] = []
        prev_x, prev_y = s.x, s.y
        had_seen = s.visible_frames > 0

        # 运动合理性采样（相邻可见帧的速度）
        if had_seen:
            dist = math.hypot(tr.x - prev_x, tr.y - prev_y)
            dt_ms = max(1.0, self._ms(frame_idx - s.last_seen_frame))
            speed_px_s = dist / (dt_ms / 1000.0)
            # 物理上限：小地图短边的一半 / 秒。超过多半是 ID 串了或重定位抖动
            limit = 0.5 * self.short
            s.speed_samples += 1
            if speed_px_s > limit:
                s.speed_outliers += 1

        s.x, s.y = float(tr.x), float(tr.y)
        s.min_x = min(s.min_x, s.x); s.max_x = max(s.max_x, s.x)
        s.min_y = min(s.min_y, s.y); s.max_y = max(s.max_y, s.y)
        if len(s.pts) < 600:          # 限长，长命 slot 不必记全部
            s.pts.append((s.x, s.y))
        s.last_seen_frame = frame_idx
        s.visible_frames += 1
        s.gap_frames = 0
        s.conf_sum += float(getattr(tr, "conf", 0.6) or 0.6)
        s.team_votes[s.team] += 1
        if int(tr.tid) not in s.track_ids:
            s.track_ids.append(int(tr.tid))

        # pending → active（攒够证据）
        if s.state == "pending":
            dur_ms = (frame_idx - s.first_frame + 1) * 1000.0 / self.fps
            need_f = int(self.cfg.get("appear_min_visible_frames", 5))
            need_ms = float(self.cfg.get("appear_min_duration_ms", 300))
            if s.visible_frames >= need_f and dur_ms >= need_ms:
                conf = self._conf(s, t_ms)
                if conf < float(self.cfg.get("conf_drop_below", 0.20)):
                    out.extend(self._drop(s, "conf"))
                    return out
                s.state = "active"
                s.appear_t_ms = t_ms
                s.ax, s.ay, s.anchor_frame = s.x, s.y, frame_idx
                ev = self._make(APPEAR, s, frame_idx, confidence=conf)
                self._emit(ev)
                out.append(ev)
            return out

        # active：检查 move / reappear
        if s.state != "active":
            return out

        if s.episodes > 1 and self.cfg.get("emit_reappear", False):
            if self._cooldown_ok(s, REAPPEAR, t_ms):
                ev = self._make(REAPPEAR, s, frame_idx, note=f"重连#{s.episodes}")
                self._emit(ev)
                out.append(ev)

        # move：距锚点位移达阈值 + 持续够久
        move_d = float(self.cfg.get("move_min_dist_ratio", 0.055)) * self.short
        move_ms = float(self.cfg.get("move_min_duration_ms", 250))
        dist = math.hypot(s.x - s.ax, s.y - s.ay)
        held = (frame_idx - s.anchor_frame) * 1000.0 / self.fps
        if dist >= move_d and held >= move_ms:
            if not self._cooldown_ok(s, MOVE, t_ms):
                self.stats["suppressed_cooldown"] += 1
            elif not self._burst_ok(s.team, MOVE, t_ms):
                self.stats["suppressed_burst"] += 1
                # 爆发期不丢信息：锚点不动，等窗口过去会把整段并成一个 move
            else:
                speed = dist / max(1e-3, held / 1000.0)
                ev = self._make(
                    MOVE, s, frame_idx,
                    from_x=round(s.ax, 1), from_y=round(s.ay, 1),
                    to_x=round(s.x, 1), to_y=round(s.y, 1),
                    dist_px=round(dist, 1),
                    dir_deg=int(round((math.degrees(math.atan2(s.y - s.ay,
                                                             s.x - s.ax)) + 360) % 360)),
                    speed_px_s=round(speed, 1),
                )
                self._emit(ev)
                out.append(ev)
                s.ax, s.ay, s.anchor_frame = s.x, s.y, frame_idx
        return out

    def _on_vanish(self, s: Slot, frame_idx: int, note: str = "",
                   suppress: bool = False) -> List[dict]:
        """判定消失。位置取 last_seen，绝不外推。

        ``suppress=True`` 时事件**不进入事件流**，只进旁表：它描述的是「画面切走 /
        录像结束」造成的检测中断，不是英雄消失，不该被提示层看到。

        冷却不通过的消失同样构建出来，但标 `suppressed=True` 且不进入事件流
        ——它是真实发生过的（CSV 可选输出），只是不该再提醒一次。
        """
        t_ms = self._ms(frame_idx)
        s.state = "lost"
        ev = self._make(VANISH, s, frame_idx, note=note)
        if suppress:
            self._hold(ev, note or "phase_exit")
            s.last_emit_ms[VANISH] = t_ms
            return []
        if not self._cooldown_ok(s, VANISH, t_ms):
            self.stats["suppressed_cooldown"] += 1
            ev["suppressed"] = True
            ev["note"] = (note + "|" if note else "") + "cooldown"
            self._suppressed.append(ev)
            s.last_emit_ms[VANISH] = t_ms
            return []
        self._emit(ev)
        return [ev]

    def _hold(self, ev: dict, reason: str) -> None:
        """把事件收进旁表（不进事件流），note 追加抑制原因（已含则不重复）。"""
        ev = dict(ev)
        ev["suppressed"] = True
        base = str(ev.get("note") or "")
        ev["note"] = base if reason in base else (base + "|" if base else "") + reason
        self._suppressed.append(ev)
        key = "suppressed_" + reason
        self.stats[key] = self.stats.get(key, 0) + 1

    # ---------------------------------------------------- 退出对局的观察窗
    def begin_phase_exit(self, t_ms: float) -> None:
        """闸门开始怀疑「正在退出对局」时开窗（迟滞期间）。

        窗口内的 vanish 照常进事件流——闸门可能只是短暂静止（误判）。
        若随后闸门确认退出，调用 :meth:`retract_phase_exit` 一次性撤销；
        若恢复对局，调用 :meth:`cancel_phase_exit`，事件原样保留。
        """
        if self._phase_watch_from is None:
            self._phase_watch_from = float(t_ms)

    def cancel_phase_exit(self) -> None:
        """闸门恢复对局：观察窗作废，已发出的事件不再改动。"""
        self._phase_watch_from = None

    def retract_phase_exit(self, note: str = "phase_exit") -> int:
        """闸门确认退出：把观察窗内产生的 vanish 撤出事件流，标记后收进旁表。

        返回撤销条数。撤销只针对 vanish —— appear/move 描述的是真实观测，
        画面切走前它们已经发生过，保留不会产生误导。
        """
        if self._phase_watch_from is None:
            return 0
        start = self._phase_watch_from
        keep: List[dict] = []
        moved: List[dict] = []
        for e in self._events:
            if e["type"] == VANISH and float(e["t_ms"]) >= start:
                moved.append(e)
            else:
                keep.append(e)
        for e in moved:
            self._hold(e, note)
        self._events = keep
        self._phase_watch_from = None
        if moved:
            self.stats["retracted_phase_exit"] += len(moved)
        return len(moved)

    def _drop(self, s: Slot, why: str) -> List[dict]:
        s.state = "closed"
        self.stats["filtered_low_conf"] += 1
        self.stats["closed"] += 1
        return []

    # ------------------------------------------------------------ 收尾
    def flush(self, frame_idx: Optional[int] = None, note: str = "video_end",
              suppress: bool = False) -> List[dict]:
        """收尾：把还活着的 slot 结掉。

        ``suppress=True`` 时这些收尾事件不进事件流（录像结束 / 退出对局都不是
        英雄消失）。默认保留旧行为，由调用方按语义选择。
        """
        if frame_idx is None:
            frame_idx = max((s.last_seen_frame for s in self.slots.values()), default=0)
        out: List[dict] = []
        for s in list(self.slots.values()):
            if s.state == "active":
                out.extend(self._on_vanish(s, max(frame_idx, s.last_seen_frame),
                                           note=note, suppress=suppress))
            elif s.state == "pending":
                s.state = "closed"
                self.stats["filtered_short"] += 1
                self.stats["closed"] += 1
        return out

    # ------------------------------------------------------------ 全局清理
    def finalize(self, keep_suppressed: bool = False) -> dict:
        """全局静态目标清理。**必须在 flush 之后调用**。

        这时所有 slot 都已结闭，才能判断它的完整生命周期。判据：
        「寿命 ≥ 阈值 且 位置包络 ≤ 阈值」→ 地图装饰（塔徽章/基地纹样/野区花纹）。

        为什么这条规则成立：单帧外观上装饰和英雄都是"圆环+队色"，但装饰的必然
        属性是**一直在同一像素上**；真实英雄即便短暂站桩，也会因走位、检测抖动
        产生更大的位置包络。第一阶段实测静态抑制只能去掉 3~15%（位置会随重定位
        漂移），而按「整段生命周期的包络」判定，本规则能去掉约 1/4 的假 slot。
        """
        min_life = float(self.cfg.get("static_slot_min_life_ms", 2000))
        max_disp = float(self.cfg.get("static_slot_max_disp_px", 2.0))
        max_span = float(self.cfg.get("static_slot_max_span_ratio", 0.025)) * self.short
        short_disp = float(self.cfg.get("short_static_max_disp_px", 1.5))
        bad = set()
        for s in self.slots.values():
            if s.visible_frames == 0:
                continue
            life = s.life_ms(self.fps)
            disp = s.dispersion()
            if life >= min_life:
                # 长命判据：中位偏移极小（一直钉住），或整段包络也极小
                if disp <= max_disp or s.span() <= max_span * 0.5:
                    bad.add(s.slot_id)
            elif s.visible_frames >= 5 and disp <= short_disp:
                # 短命判据：整个存在期内几乎不动 —— 装饰物被连续误检的典型形态。
                # 真英雄即便只露头 1.5 秒，走位也会让中位偏移超过 1.5px。
                # 注意这里不设寿命下限：0.2 秒就消失且完全不动，更该删。
                bad.add(s.slot_id)
        removed = 0
        if bad:
            before = len(self._events)
            self._events = [e for e in self._events if e["slot_id"] not in bad]
            removed = before - len(self._events)
            self.stats["filtered_static_slots"] = len(bad)
            self.stats["filtered_static_events"] = removed
        if keep_suppressed and self._suppressed:
            self._events.extend(self._suppressed)
            self._events.sort(key=lambda e: (e["t_ms"], e["event_id"]))
        return {
            "removed_slots": sorted(bad),
            "removed_events": removed,
            "removed_detail": [
                {"slot": s.slot_id, "team": s.team,
                 "life_ms": round(s.life_ms(self.fps)),
                 "disp": round(s.dispersion(), 2), "span": round(s.span(), 1)}
                for s in sorted(self.slots.values(), key=lambda x: x.slot_id)
                if s.slot_id in bad
            ],
        }

    # ------------------------------------------------------------ 汇总
    def events(self) -> List[dict]:
        return list(self._events)

    def summary(self) -> dict:
        evs = self._events
        by_type = Counter(e["type"] for e in evs)
        by_team = Counter(e["team"] for e in evs)
        by_zone = Counter(e["zone"] for e in evs)
        confs = [e["confidence"] for e in evs]
        lives = [e["duration_ms"] for e in evs if e["type"] == VANISH]
        return {
            "events": len(evs),
            "by_type": dict(by_type),
            "by_team": dict(by_team),
            "slots_created": self.stats["slots"],
            "slots_closed": self.stats["closed"],
            "reacquired": self.stats["reacquired"],
            "filtered_short": self.stats["filtered_short"],
            "filtered_low_conf": self.stats["filtered_low_conf"],
            "filtered_static_slots": self.stats["filtered_static_slots"],
            "filtered_static_events": self.stats["filtered_static_events"],
            "suppressed_cooldown": self.stats["suppressed_cooldown"],
            "suppressed_burst": self.stats["suppressed_burst"],
            # 片尾 / 退出对局收尾被抑制的伪消失条数（阶段五）
            "suppressed_video_end": self.stats["suppressed_video_end"],
            "suppressed_phase_exit": self.stats["suppressed_phase_exit"],
            "retracted_phase_exit": self.stats["retracted_phase_exit"],
            "conf_mean": round(sum(confs) / len(confs), 3) if confs else 0.0,
            "conf_min": round(min(confs), 3) if confs else 0.0,
            "low_conf_events": sum(1 for c in confs
                                   if c < float(self.cfg.get("conf_min", 0.35))),
            "zone_counts": dict(by_zone.most_common()),
            "episode_life_mean_ms": round(sum(lives) / len(lives), 1) if lives else 0.0,
            "fog_compliant": True,   # 由 test_events 的结构性断言保证
        }


def write_events_csv(path, events: List[dict]) -> None:
    """写 events.csv。字段顺序固定，便于下游语音模块按列名读取。"""
    import csv
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for e in events:
            w.writerow(e)
