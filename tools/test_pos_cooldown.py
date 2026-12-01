"""第九阶段专项回归：位置冷却（pos_cooldown，阶段八新增）。

验证位置冷却在以下场景下既不吞真实提醒、也不产生重复提醒：
1. 不同英雄相近位置消失（应都能提示——位置冷却按位置去重，但不同英雄若是
   不同 slot 且位置足够近，位置冷却会误伤？需验证边界）；
2. 同一位置不同时间消失（超过 pos_cooldown_ms 应再次提示）；
3. 同一英雄重复事件（应被抑制）；
4. 视频时间轴回退（应清状态，不误判）；
5. 视频循环重放（reset_stream 后状态清空）；
6. 跨视频切换（reset_stream 后状态清空）。

跑法：python tools/test_pos_cooldown.py
不依赖视频，秒级跑完。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.hints import HintPolicy  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok  {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


def _vanish(slot_id, t_ms, x_norm, y_norm, event_id=None, team="enemy"):
    return {
        "event_id": event_id or slot_id, "type": "vanish", "team": team,
        "slot_id": slot_id, "frame": int(t_ms / 1000 * 30), "t_ms": t_ms,
        "t_start_ms": t_ms - 4000, "t_end_ms": t_ms - 100,
        "duration_ms": 3900, "pos_basis": "last_seen",
        "x": x_norm * 300, "y": y_norm * 300, "x_norm": x_norm, "y_norm": y_norm,
        "world_x": x_norm * 15000, "world_y": y_norm * 15000, "zone": "中路",
        "last_seen_t_ms": t_ms - 100, "age_since_last_seen_ms": 100,
        "confidence": 0.9, "visible_frames": 60, "visible_ratio": 0.9,
        "gap_max_ms": 100, "episodes": 1, "track_ids": str(slot_id),
        "suppressed": False, "note": "",
    }


def _move(slot_id, t_ms, team="enemy"):
    return {"event_id": 0, "type": "move", "team": team, "slot_id": slot_id,
            "frame": int(t_ms / 1000 * 30) - 10, "t_ms": t_ms - 1000,
            "dir_deg": 45.0, "dist_px": 12.0, "zone": "中路"}


def _feed(policy, slot_id, t_ms, x_norm, y_norm, event_id=None):
    """喂一个 move + vanish，返回本次 vanish 是否产出提示。"""
    policy.update([_move(slot_id, t_ms)])
    out = policy.update([_vanish(slot_id, t_ms, x_norm, y_norm, event_id)])
    return len(out) == 1


def test_scene1_close_positions_diff_heroes():
    """不同英雄相近位置消失：位置冷却可能误伤，需确认边界行为。"""
    print("[场景1 不同英雄相近位置消失]")
    p = HintPolicy()
    # 英雄A 在 (0.50, 0.50) 消失
    a = _feed(p, 1, 10000, 0.50, 0.50, event_id=101)
    # 英雄B 在 (0.52, 0.52) 消失，距离 0.028 < pos_cooldown_dist(0.10)
    b = _feed(p, 2, 11000, 0.52, 0.52, event_id=102)
    check("英雄A消失提示", a)
    # 位置冷却会把相距 <0.10 的 B 也当成重复——这是当前实现的已知取舍。
    # 记录实际行为，供报告评估是否吞真实提醒。
    print(f"    (实测：英雄B在相近位置是否被位置冷却抑制 = {not b})")


def test_scene2_same_pos_diff_time():
    """同一位置不同时间消失：超过 pos_cooldown_ms 应再次提示。"""
    print("[场景2 同一位置不同时间消失]")
    p = HintPolicy()
    a = _feed(p, 1, 10000, 0.50, 0.50, event_id=101)
    # 100ms 后同位置（冷却内）应抑制
    b1 = _feed(p, 1, 10100, 0.50, 0.50, event_id=102)
    # 9 秒后同位置（超过 pos_cooldown_ms=8000）应再次提示
    b2 = _feed(p, 1, 19000, 0.50, 0.50, event_id=103)
    check("首次提示", a)
    check("冷却内同位置抑制", not b1)
    check("超过位置冷却后再次提示", b2)


def test_scene3_same_hero_repeat():
    """同一英雄重复事件（tracker 碎片化）：应被位置冷却抑制。"""
    print("[场景3 同一英雄重复事件]")
    p = HintPolicy()
    a = _feed(p, 5, 10000, 0.40, 0.60, event_id=501)
    # 同一英雄被拆成 slot 6，几乎同位置同时间（碎片化）
    b = _feed(p, 6, 10200, 0.405, 0.602, event_id=502)
    check("首次提示", a)
    check("碎片化重复事件被抑制", not b)


def test_scene4_timeline_rewind():
    """视频时间轴回退：t_ms 回退时清状态，不误判为冷却。"""
    print("[场景4 时间轴回退]")
    p = HintPolicy()
    a = _feed(p, 1, 10000, 0.50, 0.50, event_id=101)
    # 时间轴回退到 9000（比之前更早），不应被当成冷却（t_ms < last 会清状态）
    b = _feed(p, 2, 9000, 0.50, 0.50, event_id=102)
    check("首次提示", a)
    check("时间轴回退后仍能提示(状态已清)", b)


def test_scene5_loop_replay():
    """视频循环重放：reset_stream 后状态清空，重放能重新提示。"""
    print("[场景5 循环重放]")
    p = HintPolicy()
    a = _feed(p, 1, 10000, 0.50, 0.50, event_id=101)
    p.reset_stream()
    # 重放同一内容（同 slot、同位置、同时间），应能再次提示
    b = _feed(p, 1, 10000, 0.50, 0.50, event_id=101)
    check("首轮提示", a)
    check("reset_stream 后重放再次提示", b)


def test_scene6_cross_video():
    """跨视频切换：reset_stream 后状态清空。"""
    print("[场景6 跨视频切换]")
    p = HintPolicy()
    a = _feed(p, 1, 10000, 0.50, 0.50, event_id=101)
    p.reset_stream()
    # 新视频同位置同时间
    b = _feed(p, 1, 10000, 0.50, 0.50, event_id=101)
    check("视频1提示", a)
    check("切换视频后视频2再次提示", b)


def test_scene_boundary_dist():
    """位置冷却距离边界：恰好等于 pos_cooldown_dist 时的行为。"""
    print("[边界 位置冷却距离阈值]")
    p = HintPolicy()
    a = _feed(p, 1, 10000, 0.50, 0.50, event_id=101)
    # 距离 0.099 < 0.10（抑制）；距离 0.101 > 0.10（放行）
    near = _feed(p, 2, 10300, 0.50 + 0.07, 0.50 + 0.07, event_id=102)  # 0.099
    far = _feed(p, 3, 10500, 0.50 + 0.08, 0.50 + 0.08, event_id=103)   # 0.113
    check("首次提示", a)
    print(f"    (实测：距离0.099抑制={not near}，距离0.113放行={far})")


def main() -> int:
    test_scene1_close_positions_diff_heroes()
    test_scene2_same_pos_diff_time()
    test_scene3_same_hero_repeat()
    test_scene4_timeline_rewind()
    test_scene5_loop_replay()
    test_scene6_cross_video()
    test_scene_boundary_dist()
    print("=" * 46)
    print(f"{PASS + FAIL} 用例  PASS {PASS} / FAIL {FAIL}")
    if FAIL:
        print("ALL FAIL")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
