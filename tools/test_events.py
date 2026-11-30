"""事件引擎独立单元测试（第二阶段）。

设计原则：
1. **不依赖视频 / OpenCV / detector**，纯合成轨迹喂进去，毫秒级跑完。
   这样每个边界条件（短暂丢失、重连、迷雾、抖动）都能精确构造，
   而不是靠真实录像碰运气才能触发。
2. 每个用例只测一个行为，失败时能直接定位到是哪条规则坏了。
3. 迷雾合规用**结构性断言**检查：所有事件 pos_basis 恒为 last_seen，
   且 vanish 的坐标必须逐位等于最后可见坐标——外推一像素都算失败。

跑法：``python tools/test_events.py``（退出码 0 = 全过）
"""
from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lolcoach.events import (  # noqa: E402
    APPEAR, CSV_FIELDS, MOVE, VANISH, EventEngine, write_events_csv, zone_of,
)

ROI = 320


class T:
    """最小的 track 替身：字段与 tracker.Track 对齐（只要引擎用到的部分）。"""
    __slots__ = ("tid", "team", "x", "y", "conf")

    def __init__(self, tid, team, x, y, conf=0.85):
        self.tid = int(tid)
        self.team = team
        self.x = float(x)
        self.y = float(y)
        self.conf = float(conf)


# 单测基准配置：把时间门槛调回最短，让用例只关心「状态机逻辑对不对」，
# 不被 5 帧/300ms 这类默认值绑架（改默认值就要改十几个用例的帧数，很脆）。
# 静态清理默认关闭——它需要 2 秒以上的真实寿命，单测用例都在 2 秒内。
TEST_CFG = {"events": {
    "appear_min_visible_frames": 3,
    "appear_min_duration_ms": 100,
    "static_slot_min_life_ms": 999999,
    "cooldown_ms": {"appear": 0, "move": 1200, "vanish": 0},
    "burst_max": 99,
}}


def _merge(base: dict, over: dict) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def run(spec, cfg=None, fps=30.0):
    """spec: 每帧一个 list，元素为 (tid, team, x, y[, conf])。"""
    eng = EventEngine({"events": _merge(TEST_CFG["events"],
                                        (cfg or {}).get("events", {}))}, ROI, ROI, fps)
    evs = []
    for i, frame in enumerate(spec):
        tracks = [T(*f) for f in frame]
        evs.extend(eng.update(tracks, i))
    evs.extend(eng.flush(len(spec)))
    return eng, evs


def of_type(evs, t):
    return [e for e in evs if e["type"] == t]


# ------------------------------------------------------------------ 断言

def eq(got, want, what):
    if got != want:
        raise AssertionError(f"{what}: 期望 {want!r}，实际 {got!r}")


def ge(got, want, what):
    if got < want:
        raise AssertionError(f"{what}: 期望 >= {want!r}，实际 {got!r}")


def le(got, want, what):
    if got > want:
        raise AssertionError(f"{what}: 期望 <= {want!r}，实际 {got!r}")


def near(got, want, tol, what):
    if abs(got - want) > tol:
        raise AssertionError(f"{what}: 期望 {want}±{tol}，实际 {got}")


# ------------------------------------------------------------------ 用例

CASES = []


def case(fn):
    CASES.append(fn)
    return fn


@case
def single_frame_noise_is_filtered():
    """单帧误报：攒不够「出现」证据，不得产生任何事件。"""
    eng, evs = run([[(1, "enemy", 100, 100)]] + [[]] * 40)
    eq(len(evs), 0, "事件数")
    ge(eng.summary()["filtered_short"], 1, "filtered_short")


@case
def two_frame_noise_is_filtered():
    """连续 2 帧也不够（阈值 3 帧 / 100ms），仍是误报。"""
    eng, evs = run([[(1, "enemy", 100, 100)], [(1, "enemy", 101, 100)]] + [[]] * 40)
    eq(len(evs), 0, "事件数")


@case
def appear_emitted_after_evidence():
    """连续 5 帧可见 → 恰好 1 个 appear，且带位置与区域。"""
    spec = [[(1, "enemy", 160 + i, 160)] for i in range(5)] + [[]] * 30
    eng, evs = run(spec)
    ap = of_type(evs, APPEAR)
    eq(len(ap), 1, "appear 数")
    eq(ap[0]["team"], "enemy", "队伍")
    eq(ap[0]["pos_basis"], "last_seen", "位置来源")
    eq(ap[0]["zone"], "中路", "区域")


def _mid_vanish(evs):
    """排除视频结尾收尾产生的那条 vanish，只看「过程中」判定的消失。"""
    return [e for e in of_type(evs, VANISH) if e["note"] != "video_end"]


@case
def short_gap_does_not_vanish():
    """丢失 10 帧（333ms）< 700ms 阈值，不应产生 vanish —— 这就是「短暂识别丢失」过滤。"""
    spec = ([[(1, "enemy", 150, 150)] for _ in range(5)]
            + [[] for _ in range(10)]
            + [[(1, "enemy", 150, 150)] for _ in range(5)])
    eng, evs = run(spec)
    eq(len(_mid_vanish(evs)), 0, "过程中 vanish 数")
    eq(len(of_type(evs, APPEAR)), 1, "appear 数")


@case
def long_gap_emits_vanish():
    """丢失 25 帧（833ms）> 阈值 → 1 个 vanish。"""
    spec = [[(1, "enemy", 150, 150)] for _ in range(5)] + [[]] * 25
    eng, evs = run(spec)
    van = of_type(evs, VANISH)
    eq(len(van), 1, "vanish 数")
    ge(van[0]["age_since_last_seen_ms"], 700, "消失后经过时间")


@case
def vanish_position_is_never_extrapolated():
    """迷雾合规的核心断言：向右快速移动后消失，
    vanish 的坐标必须逐位等于最后可见坐标，而不是按速度外推的下一个点。"""
    spec = [[(1, "enemy", 100 + i * 8, 100)] for i in range(10)] + [[]] * 30
    eng, evs = run(spec)
    van = of_type(evs, VANISH)
    eq(len(van), 1, "vanish 数")
    # 最后可见帧是第 9 帧 → x = 100 + 9*8 = 172
    eq(van[0]["x"], 172.0, "vanish x（必须是最后可见值）")
    eq(van[0]["y"], 100.0, "vanish y")
    # 外推会给出 180 / 188 之类，这里显式排除
    for bad in (180.0, 188.0):
        if van[0]["x"] == bad:
            raise AssertionError(f"vanish x 被外推成 {bad}")


@case
def all_events_declare_last_seen_basis():
    """结构性断言：任何事件都不得声称自己是当前位置估计。"""
    spec = [[(1, "enemy", 100 + i * 9, 100)] for i in range(20)] + [[]] * 30
    eng, evs = run(spec)
    ge(len(evs), 2, "事件数")
    for e in evs:
        eq(e["pos_basis"], "last_seen", f"{e['type']} 的 pos_basis")


@case
def reacquire_does_not_duplicate_appear():
    """消失后 500ms 内在原位重新出现（新 tid）→ 视为同一英雄，不重复发 appear。"""
    spec = ([[(1, "enemy", 160, 160)] for _ in range(6)]
            + [[]] * 25                                   # 833ms，触发 vanish
            + [[(2, "enemy", 162, 161)] for _ in range(6)])  # 新 tid，位置几乎不变
    eng, evs = run(spec)
    eq(len(of_type(evs, APPEAR)), 1, "appear 数（重连不应再发）")
    ge(len(_mid_vanish(evs)), 1, "过程中 vanish 数")
    ge(eng.summary()["reacquired"], 1, "reacquired")


@case
def far_reacquire_is_new_hero():
    """消失后在很远的地方出现 → 不是同一英雄，必须新建 slot 并发 appear。"""
    spec = ([[(1, "enemy", 60, 60)] for _ in range(6)]
            + [[]] * 25
            + [[(2, "enemy", 260, 260)] for _ in range(6)])
    eng, evs = run(spec)
    eq(len(of_type(evs, APPEAR)), 2, "appear 数（远距离应为新目标）")
    eq(eng.summary()["reacquired"], 0, "reacquired")


@case
def stale_reacquire_expires():
    """消失超过 reacquire 窗口（3s）后才出现 → 算新目标，不发重连。"""
    spec = ([[(1, "enemy", 160, 160)] for _ in range(6)]
            + [[]] * 100                                  # 3.3s
            + [[(2, "enemy", 160, 160)] for _ in range(6)])
    eng, evs = run(spec)
    eq(eng.summary()["reacquired"], 0, "reacquired（已超时窗）")


@case
def move_event_direction_and_distance():
    """持续向右移动 → 至少 1 个 move，方向约 0°，位移等于锚点到终点。"""
    spec = [[(1, "enemy", 100 + i * 8, 150)] for i in range(20)] + [[]] * 5
    eng, evs = run(spec)
    mv = of_type(evs, MOVE)
    ge(len(mv), 1, "move 数")
    # appear 在第 3 帧触发，此时 x = 100 + 2*8 = 116，move 的锚点就是这里
    eq(mv[0]["from_x"], 116.0, "move 起点 x（appear 位置）")
    ge(mv[0]["dist_px"], 17, "位移")
    near(mv[0]["dir_deg"], 0, 12, "方向（度）")
    ge(mv[0]["speed_px_s"], 1.0, "速度")


@case
def jitter_produces_no_move():
    """原地 ±1px 抖动不得产生 move 事件。"""
    spec = [[(1, "enemy", 150 + (i % 2), 150)] for i in range(40)] + [[]] * 5
    eng, evs = run(spec)
    eq(len(of_type(evs, MOVE)), 0, "move 数")


@case
def move_respects_cooldown():
    """长时间移动时，move 事件受 cooldown 限制，不会每帧刷一个。"""
    cfg = {"events": {"cooldown_ms": {"move": 1200}, "burst_max": 99}}
    spec = [[(1, "enemy", 40 + (i % 12) * 8, 150)] for i in range(90)] + [[]] * 5
    eng, evs = run(spec, cfg)
    mv = of_type(evs, MOVE)
    ge(len(mv), 1, "move 数")
    # 90 帧 = 3s，cooldown 1.2s → 理论上限 3 个（含首个）
    le(len(mv), 3, "move 数上限（冷却 1.2s / 3s 时长）")
    ge(eng.summary()["suppressed_cooldown"], 1, "被冷却抑制的次数")


@case
def burst_window_caps_event_storm():
    """爆发抑制：同一 2 秒窗口内，同队同类事件超上限就被压住。"""
    cfg = {"events": {"cooldown_ms": {"move": 0}, "burst_window_ms": 2000, "burst_max": 2}}
    spec = [[(1, "enemy", 40 + (i % 10) * 9, 150)] for i in range(50)] + [[]] * 5
    eng, evs = run(spec, cfg)
    le(len(of_type(evs, MOVE)), 2, "窗口内 move 数（上限 2）")
    ge(eng.summary()["suppressed_burst"], 1, "被爆发抑制的次数")


@case
def teams_are_separated():
    """敌我同帧出现 → 两个独立 slot，队伍各自正确。"""
    spec = [[(1, "enemy", 240, 240), (1, "ally", 60, 60)] for _ in range(6)] + [[]] * 25
    eng, evs = run(spec)
    ap = of_type(evs, APPEAR)
    eq(len(ap), 2, "appear 数")
    eq(sorted(e["team"] for e in ap), ["ally", "enemy"], "队伍")
    eq(eng.summary()["slots_created"], 2, "slot 数")


@case
def confidence_is_bounded_and_present():
    """每个事件的置信度必须在 [0,1]，且 vanish 的置信度不应因丢帧而崩到 0。"""
    spec = [[(1, "enemy", 120 + i * 5, 120)] for i in range(15)] + [[]] * 30
    eng, evs = run(spec)
    ge(len(evs), 2, "事件数")
    for e in evs:
        if not (0.0 <= e["confidence"] <= 1.0):
            raise AssertionError(f"置信度越界: {e['confidence']}")
    van = of_type(evs, VANISH)[0]
    ge(van["confidence"], 0.3, "vanish 置信度")


@case
def zones_cover_the_map():
    """区域映射是确定性的坐标函数，抽查八个关键点。"""
    eq(zone_of(0.5, 0.5), "中路", "中心")
    eq(zone_of(0.10, 0.50), "上路", "左侧上路")
    eq(zone_of(0.90, 0.50), "下路", "右侧下路")
    eq(zone_of(0.08, 0.92), "左下基地", "左下基地")
    eq(zone_of(0.92, 0.08), "右上基地", "右上基地")
    eq(zone_of(0.25, 0.25), "上半野区", "上半野区")
    eq(zone_of(0.75, 0.75), "下半野区", "下半野区")
    eq(zone_of(0.30, 0.60), "中路", "中路带")


@case
def csv_has_all_columns_and_rows():
    """events.csv 字段完整、行数一致，下游语音模块可按列名读取。"""
    spec = [[(1, "enemy", 120 + i * 6, 120)] for i in range(15)] + [[]] * 30
    eng, evs = run(spec)
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        write_events_csv(path, evs)
        with open(path, encoding="utf-8") as f:
            lines = [ln.rstrip("\n") for ln in f]
        eq(lines[0].split(","), CSV_FIELDS, "CSV 表头")
        eq(len(lines) - 1, len(evs), "CSV 数据行数")
        # 每行列数必须与表头一致（含引号内逗号的情况交给 csv 模块，这里只查朴素行）
        for ln in lines[1:]:
            if ln.count(",") != len(CSV_FIELDS) - 1:
                raise AssertionError(f"列数不匹配: {ln[:80]}")
    finally:
        os.remove(path)


@case
def video_end_flushes_active_slot():
    """视频结尾仍活跃的英雄要被收尾，事件标记 video_end，不能悄悄丢掉。"""
    spec = [[(1, "enemy", 150, 150)] for _ in range(10)]   # 一直是可见的，直到结尾
    eng, evs = run(spec)
    van = of_type(evs, VANISH)
    eq(len(van), 1, "vanish 数")
    eq(van[0]["note"], "video_end", "收尾标记")


@case
def empty_input_is_safe():
    """全空帧不得抛异常。"""
    eng, evs = run([[] for _ in range(50)])
    eq(len(evs), 0, "事件数")
    eq(eng.summary()["slots_created"], 0, "slot 数")


# ------------------------------------------------------------------ 主程序

def main() -> int:
    fails = 0
    print(f"事件引擎单元测试 —— {len(CASES)} 个用例\n" + "-" * 62)
    for fn in CASES:
        name = fn.__name__
        try:
            fn()
            print(f"  [PASS] {name}")
        except AssertionError as exc:
            fails += 1
            print(f"  [FAIL] {name}\n         {exc}")
        except Exception as exc:  # noqa: BLE001
            fails += 1
            print(f"  [ERR ] {name}\n         {type(exc).__name__}: {exc}")
    print("-" * 62)
    total = len(CASES)
    print(f"{total - fails}/{total} 通过" + ("  →  ALL PASS" if fails == 0 else f"  →  {fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
