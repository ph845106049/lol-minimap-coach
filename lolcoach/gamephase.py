"""对局画面闸门：区分「小地图真的在对局里」与「客户端/选人/加载/结算画面」。

问题背景
--------
纯几何定位（``capture.auto_locate_roi``）只找「四边描边的方形面板」，
在选人、大厅、加载画面里会把其他方形 UI 认成小地图（实测 score=1.00），
垃圾裁剪喂给检测器会污染事件流。

实测特征（raw_seg 全程顺序扫描，30fps）：

=============  ============  ==========  ================  ==================
画面            定位结果      ROI 尺寸     motion p50/5s窗    尺寸稳定性
=============  ============  ==========  ================  ==================
选人            auto score=1  167~524    ~0.00             剧烈跳变
大厅            多数 fallback  291(回退)   ~0.08             —
加载            fallback      291(回退)   0.00              —
对局            auto score=1  稳定 368    ~0.29             几乎不变
=============  ============  ==========  ================  ==================

因此闸门判据（全部满足才算对局帧）：
1. 定位成功（非 fallback）且分数达标；
2. 尺寸落在合理区间，且最近一段窗口内尺寸稳定；
3. 最近一段窗口的逐帧 motion 中位数达标（小地图内容持续微动，客户端画面
   要么纯静止要么整块切换）。

进入需要连续 ``enter_frames`` 帧通过（防单帧抖动误判），退出需要连续
``exit_frames`` 帧失败（防对局内短暂静止被踢出）。退出时上层应让
EventEngine 按 video_end 收尾——提示层已有 ``skip_video_end`` 过滤，
不会产生「切到结算画面」的伪消失提示。
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Tuple

import cv2
import numpy as np

from .capture import ROI

DEFAULTS = {
    "enabled": True,
    "min_score": 0.85,          # auto_locate_roi 归一化分数
    "min_size": 140,            # 小地图边长合理区间（1080p 实测 308~368，
    "max_size": 560,            # 留 UI 缩放余量）
    "motion_win": 30,           # motion 统计窗口（帧）
    "motion_median_min": 0.12,  # 窗口内逐帧 motion 中位数下限
    "size_win": 45,             # 尺寸稳定性窗口（帧）
    "size_std_max": 8.0,        # 窗口内尺寸标准差上限
    "enter_frames": 30,         # 连续通过 N 帧才进入对局（1s@30fps）
    "exit_frames": 90,          # 连续 N 帧失败才退出对局（3s@30fps）
}


class GamePhaseGate:
    """有状态的对局闸门；逐帧喂 ``(frame, roi)``，返回当前是否在对局中。"""

    def __init__(self, cfg: Optional[dict] = None):
        src = (cfg or {}).get("phase_gate", cfg or {})
        self.cfg = dict(DEFAULTS)
        self.cfg.update({k: v for k, v in (src or {}).items()
                         if k in DEFAULTS and k != "enabled"})
        self.enabled = bool((cfg or {}).get("phase_gate", cfg or {})
                            .get("enabled", True))
        self.in_game = False
        self._pass_streak = 0
        self._fail_streak = 0
        self._motions: Deque[float] = deque(maxlen=int(self.cfg["motion_win"]))
        self._sizes: Deque[int] = deque(maxlen=int(self.cfg["size_win"]))
        self._prev_gray: Optional[np.ndarray] = None
        self.stats = {"frames": 0, "passed": 0, "entered": 0, "exited": 0,
                      "reject_fallback": 0, "reject_score": 0,
                      "reject_size": 0, "reject_size_unstable": 0,
                      "reject_motion": 0}

    # ---------------------------------------------------------- 单帧判据
    def _check(self, frame: np.ndarray, roi: ROI) -> Tuple[bool, str]:
        if roi.source == "fallback" or roi.score <= 0.0:
            return False, "fallback"
        if roi.score < float(self.cfg["min_score"]):
            return False, "score"
        s = min(roi.w, roi.h)
        if not (int(self.cfg["min_size"]) <= s <= int(self.cfg["max_size"])):
            return False, "size"
        crop = roi.crop(frame)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if (self._prev_gray is not None and
                self._prev_gray.shape == gray.shape):
            m = float(np.mean(cv2.absdiff(self._prev_gray, gray)))
            self._motions.append(m)
        self._prev_gray = gray
        self._sizes.append(s)
        if len(self._sizes) >= max(8, self.cfg["size_win"] // 3):
            if float(np.std(list(self._sizes))) > float(self.cfg["size_std_max"]):
                return False, "size_unstable"
        if len(self._motions) >= max(8, self.cfg["motion_win"] // 3):
            if float(np.median(list(self._motions))) < \
                    float(self.cfg["motion_median_min"]):
                return False, "motion"
        return True, "ok"

    # ---------------------------------------------------------- 状态机
    def update(self, frame: np.ndarray, roi: ROI) -> bool:
        """返回本帧是否按「对局中」处理。未启用时恒为 True（直通）。"""
        self.stats["frames"] += 1
        if not self.enabled:
            self.in_game = True
            return True
        ok, reason = self._check(frame, roi)
        if ok:
            self.stats["passed"] += 1
            self._pass_streak += 1
            self._fail_streak = 0
        else:
            self.stats[f"reject_{reason}"] = \
                self.stats.get(f"reject_{reason}", 0) + 1
            self._pass_streak = 0
            self._fail_streak += 1
        if not self.in_game:
            if self._pass_streak >= int(self.cfg["enter_frames"]):
                self.in_game = True
                self.stats["entered"] += 1
        else:
            if self._fail_streak >= int(self.cfg["exit_frames"]):
                self.in_game = False
                self.stats["exited"] += 1
        return self.in_game

    def reset_content(self) -> None:
        """视频切换/seek 后调用，清空跨文件无意义的时序状态。"""
        self._prev_gray = None
        self._motions.clear()
        self._sizes.clear()
        self._pass_streak = 0
        self._fail_streak = 0
        self.in_game = False

    def summary(self) -> dict:
        return {"enabled": self.enabled, "in_game": self.in_game,
                **self.stats, "cfg": dict(self.cfg)}
