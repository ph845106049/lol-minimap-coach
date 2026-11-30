"""地图 profile：把「验收判据」与地图类型绑定的部分集中在一处。

为什么需要这个
--------------
同一套检测/事件算法在两种地图上的**验收语义不同**：

- **召唤师峡谷（sr）**：有真实战争迷雾，敌人离开视野是常态，``vanish`` 天然
  成立。消失频率高不等于误报，验收要看「起点位置有没有图标」「离开多久」。
- **极地大乱斗（aram）**：单线团战、几乎无迷雾，敌方五人长期同屏。这时
  ``vanish`` 频繁出现本身就是异常信号——真实离开很少，大多是检测抖动。

所以验收工具需要知道地图，才能给「合理区间」和「可疑阈值」下判断。检测
算法本身与地图无关（小地图 UI 相同），这里只放验收侧参数，不参与识别。

新增地图只需要往 ``PROFILES`` 里加一项，不用改算法或验收流程。
"""
from __future__ import annotations

from typing import Dict

PROFILES: Dict[str, dict] = {
    "sr": {
        "name": "召唤师峡谷",
        "has_fog": True,
        "enemy_vanish_per_min_max": 6.0,   # 5 名敌人轮流进草/回城，正常偏高
        "expect_sustained": True,          # 真消失通常持续数秒
        "note": "有迷雾：vanish 是常态，重点看位置与持续时间",
    },
    "aram": {
        "name": "极地大乱斗",
        "has_fog": False,
        "enemy_vanish_per_min_max": 1.5,   # 单线团战，真离开很少
        "expect_sustained": True,
        "note": "近乎无迷雾：vanish 偏多即提示检测抖动",
    },
}

DEFAULT = "aram"


def profile(name: str | None) -> dict:
    """取地图 profile；未知名字直接报错，避免验收参数静默走默认值。"""
    key = (name or DEFAULT).strip().lower()
    if key not in PROFILES:
        raise ValueError(f"未知地图 profile: {name!r}（可选 {sorted(PROFILES)}）")
    return {"key": key, **PROFILES[key]}


def warn_if_suspicious(prof: dict, vanishes: int, seconds: float) -> list:
    """按地图给出「消失密度是否异常」的提醒，不改变任何判定。"""
    if seconds <= 0:
        return []
    per_min = vanishes / seconds * 60.0
    out = []
    if per_min > float(prof["enemy_vanish_per_min_max"]):
        out.append(
            f"敌方消失密度 {per_min:.1f} 次/分钟，超过 {prof['name']} 的经验上限 "
            f"{prof['enemy_vanish_per_min_max']}——{'该地图几乎无迷雾，' if not prof['has_fog'] else ''}"
            "优先怀疑检测抖动而非真实离开")
    if not prof["has_fog"] and vanishes and seconds > 60:
        out.append("本素材无战争迷雾，真消失样本天然稀缺：精确率可评，"
                   "召回率的外推价值有限")
    return out
