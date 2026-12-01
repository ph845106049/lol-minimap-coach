"""小地图文字提示策略：只消费现有事件，不参与检测、跟踪或事件状态机。

安全边界：
- 仅把 ``vanish.pos_basis == "last_seen"`` 解释为最后可见位置；
- 推测只来自消失前的可见 move 事件，输出方向/区域，不输出迷雾坐标；
- 每条提示都带 ``inferred=True`` 和显式中文免责声明，避免把推测当事实。
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Optional, Tuple

from .events import MOVE, VANISH, zone_of

DEFAULTS = {
    "enemy_only": True,
    "min_confidence": 0.55,
    "min_visible_frames": 8,
    "min_duration_ms": 800,
    # 静态装饰往往有 appear/vanish 而没有 move。要求可见移动证据能显著降低
    # 误报，但也会漏掉“短暂露头且几乎没移动”的真英雄，这是刻意的保守取舍。
    "require_motion": True,
    "cooldown_ms": 6000,
    # 位置冷却（修复重复提醒）：tracker 碎片化会让同一英雄被拆成多个 slot，
    # 按 slot_id 冷却失效。这里额外按「最后可见位置」冷却：同一位置附近
    # （归一化距离 < pos_cooldown_dist）在 pos_cooldown_ms 内只提示一次。
    "pos_cooldown_ms": 8000,
    "pos_cooldown_dist": 0.10,
    "skip_video_end": True,
    # 推测区域只用于显示语义，步长不是距离或位置预测。
    "direction_zone_step": 0.18,
}

_DIR_NAMES = ("东", "东南", "南", "西南", "西", "西北", "北", "东北")


def direction_name(deg: float) -> str:
    """屏幕坐标方向角（0=右，90=下）转中文八方向。"""
    return _DIR_NAMES[int((float(deg) % 360.0 + 22.5) // 45.0) % 8]


def _last_move_hint(move: dict, vanish: dict, step: float) -> str:
    deg = float(move.get("dir_deg", 0.0) or 0.0)
    name = direction_name(deg)
    # 方向只用于选择粗略区域名。坐标留在函数内部，绝不进入提示文本。
    rad = math.radians(deg)
    nx = min(1.0, max(0.0, float(vanish["x_norm"]) + math.cos(rad) * step))
    ny = min(1.0, max(0.0, float(vanish["y_norm"]) + math.sin(rad) * step))
    target = zone_of(nx, ny)
    if target == vanish.get("zone"):
        return f"可能去向（推测）：向{name}离开最后可见点"
    return f"可能去向（推测）：向{name}，或接近{target}"


def make_hint(vanish: dict, last_move: Optional[dict], cfg: Optional[dict] = None) -> dict:
    """把已接受的 vanish 转成显示模型；本身不做准入判断。"""
    options = dict(DEFAULTS)
    options.update(cfg or {})
    if last_move is not None:
        possible = _last_move_hint(last_move, vanish, float(options["direction_zone_step"]))
    else:
        possible = "可能去向（推测）：可见轨迹不足，无法判断"
    last_s = float(vanish.get("last_seen_t_ms", 0)) / 1000.0
    lines = [
        "敌方英雄消失",
        f"最后可见区域：{vanish.get('zone') or '未知区域'}",
        f"最后可见时刻：录像 {last_s:.1f}s",
        possible,
        "推测仅供参考，不是迷雾中的当前位置",
    ]
    return {
        "event_id": int(vanish.get("event_id", 0)),
        "slot_id": int(vanish["slot_id"]),
        "frame": int(vanish["frame"]),
        "t_ms": int(vanish["t_ms"]),
        "team": vanish["team"],
        "zone": vanish.get("zone", "未知区域"),
        "confidence": float(vanish.get("confidence", 0.0)),
        "pos_basis": vanish.get("pos_basis"),
        "inferred": True,
        "inference_basis": "last_visible_move" if last_move is not None else "insufficient_visible_motion",
        "title": lines[0],
        "lines": lines,
        "text": "\n".join(lines),
    }


class HintPolicy:
    """面向提示场景的保守准入门；不修改 EventEngine 的事件流。"""

    def __init__(self, cfg: Optional[dict] = None):
        # 同时接受完整配置和仅 hints 段，方便离线工具与单元测试使用。
        source = (cfg or {}).get("hints", cfg or {})
        self.cfg = dict(DEFAULTS)
        self.cfg.update(source.get("policy", source) or {})
        self._last_move: Dict[int, dict] = {}
        self._last_emit_ms: Dict[int, float] = {}
        # 位置冷却：最近展示提示的 (x_norm, y_norm, t_ms)，按位置去重
        self._last_pos: List[Tuple[float, float, float]] = []
        self.stats = Counter()

    def update(self, events: List[dict]) -> List[dict]:
        out: List[dict] = []
        for ev in events:
            # 只记住会展示的队伍的 move；enemy_only=False 时我方也要记，
            # 否则我方 vanish 永远落在 filtered_no_motion（单测抓出来的坑）。
            remember = ev.get("team") == "enemy" or not self.cfg["enemy_only"]
            if ev.get("type") == MOVE and remember:
                self._last_move[int(ev["slot_id"])] = dict(ev)
                continue
            if ev.get("type") != VANISH:
                continue
            self.stats["vanish_seen"] += 1
            if self.cfg["enemy_only"] and ev.get("team") != "enemy":
                self.stats["filtered_team"] += 1
                continue
            self.stats["enemy_vanish_seen"] += 1
            if ev.get("pos_basis") != "last_seen":
                # 非 last_seen 是不可显示的硬错误，不做任何兜底猜测。
                self.stats["filtered_pos_basis"] += 1
                continue
            if self.cfg["skip_video_end"] and \
                    any(k in str(ev.get("note", "")) for k in ("video_end", "phase_exit")):
                # 片尾 / 退出对局产生的「消失」是画面切走，不是英雄离开。
                if "phase_exit" in str(ev.get("note", "")):
                    self.stats["filtered_phase_exit"] += 1
                else:
                    self.stats["filtered_video_end"] += 1
                continue
            if float(ev.get("confidence", 0.0)) < float(self.cfg["min_confidence"]):
                self.stats["filtered_confidence"] += 1
                continue
            if int(ev.get("visible_frames", 0)) < int(self.cfg["min_visible_frames"]):
                self.stats["filtered_visible_frames"] += 1
                continue
            if int(ev.get("duration_ms", 0)) < int(self.cfg["min_duration_ms"]):
                self.stats["filtered_duration"] += 1
                continue
            sid = int(ev["slot_id"])
            move = self._last_move.get(sid)
            if self.cfg["require_motion"] and move is None:
                self.stats["filtered_no_motion"] += 1
                continue
            t_ms = float(ev["t_ms"])
            last = self._last_emit_ms.get(sid)
            # 时间轴回退（视频循环重放 / 回放重开）时必须清状态：
            # 否则 t_ms - last 为负，所有事件都会被误判成「在冷却中」。
            if last is not None and t_ms < last:
                self._last_emit_ms.pop(sid, None)
                self._last_move.pop(sid, None)
                last = None
            if last is not None and t_ms - last < float(self.cfg["cooldown_ms"]):
                self.stats["filtered_cooldown"] += 1
                continue
            # 位置冷却：同一位置附近短时间内已提示过（tracker 碎片化的重复提醒）
            xn = float(ev.get("x_norm", 0.0) or 0.0)
            yn = float(ev.get("y_norm", 0.0) or 0.0)
            pcd = float(self.cfg["pos_cooldown_dist"])
            pcm = float(self.cfg["pos_cooldown_ms"])
            dup = False
            for px, py, pt in self._last_pos:
                # 时间轴回退时（pt > t_ms），旧记录属于「未来」，不参与冷却判断，
                # 否则 t_ms - pt 为负会恒小于 pcm，把回退后的正常提醒误判成重复。
                if 0.0 <= t_ms - pt < pcm and math.hypot(xn - px, yn - py) < pcd:
                    dup = True
                    break
            if dup:
                self.stats["filtered_pos_cooldown"] += 1
                continue
            self._last_emit_ms[sid] = t_ms
            self._last_pos.append((xn, yn, t_ms))
            # 只保留最近一段时间的记录，避免无限增长
            self._last_pos = [(px, py, pt) for px, py, pt in self._last_pos
                              if t_ms - pt < pcm]
            out.append(make_hint(ev, move, self.cfg))
            self.stats["shown"] += 1
        return out

    def reset_stream(self) -> None:
        """时间轴重开（循环回放 / 换视频）时清掉跨段状态，统计量保留。"""
        self._last_move.clear()
        self._last_emit_ms.clear()
        self._last_pos.clear()

    def summary(self) -> dict:
        raw = self.stats["enemy_vanish_seen"]
        shown = self.stats["shown"]
        return {
            **dict(sorted(self.stats.items())),
            "display_rate": round(shown / raw, 4) if raw else 0.0,
            "suppressed_rate": round((raw - shown) / raw, 4) if raw else 0.0,
            "policy": dict(self.cfg),
        }
