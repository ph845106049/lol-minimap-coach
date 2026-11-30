"""第三阶段单测：提示策略、迷雾合规文案、悬浮窗配置、合规闸门。

不依赖视频，秒级跑完。跑法：python tools/test_hints.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.compliance import ComplianceError, live_gate          # noqa: E402
from lolcoach.hints import (DEFAULTS, HintPolicy, direction_name,    # noqa: E402
                            make_hint)
from lolcoach.overlay import (card_size, composite, normalize_config,  # noqa: E402
                              render_card)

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


def _vanish(**kw):
    base = {
        "event_id": 1, "type": "vanish", "team": "enemy", "slot_id": 3,
        "frame": 750, "t_ms": 25000, "t_start_ms": 20000, "t_end_ms": 24900,
        "duration_ms": 4900, "pos_basis": "last_seen",
        "x": 180.0, "y": 120.0, "x_norm": 0.5, "y_norm": 0.33,
        "world_x": 7500, "world_y": 10000, "zone": "中路",
        "last_seen_t_ms": 24900, "age_since_last_seen_ms": 100,
        "confidence": 0.88, "visible_frames": 60, "visible_ratio": 0.9,
        "gap_max_ms": 100, "episodes": 1, "track_ids": "7",
        "suppressed": False, "note": "",
    }
    base.update(kw)
    return base


def _move(slot_id=3, dir_deg=45.0, t_ms=24000, team="enemy"):
    return {"event_id": 0, "type": "move", "team": team, "slot_id": slot_id,
            "frame": 720, "t_ms": t_ms, "dir_deg": dir_deg, "dist_px": 12.0,
            "zone": "中路"}


# ---------------------------------------------------------------- 文案合规
def test_text_compliance():
    print("[文案迷雾合规]")
    h = make_hint(_vanish(), _move(dir_deg=45))
    text = h["text"]
    check("标题明确是敌方英雄消失", "敌方英雄消失" in text)
    check("包含最后可见区域", "最后可见区域" in text)
    check("包含最后可见时刻", "最后可见时刻" in text)
    check("推测带显式标注", "（推测）" in text)
    check("免责声明存在", "不是迷雾中的当前位置" in text)
    # 坐标绝不能出现在文本：不接受 (x,y)、x=、px、world 等形式
    bad = re.findall(r"\d+\s*[，,]\s*\d+|x_norm|world|px|坐标|X[:=]|Y[:=]", text)
    check("文本不含任何坐标/像素值", not bad, f"命中 {bad}")
    check("无运动证据时也标推测", "无法判断" in make_hint(_vanish(), None)["text"])
    check("inferred 恒为 True", h["inferred"] is True)
    check("inference_basis 记录依据",
          h["inference_basis"] == "last_visible_move")
    h2 = make_hint(_vanish(), None)
    check("无运动依据时 basis 正确",
          h2["inference_basis"] == "insufficient_visible_motion")
    check("pos_basis 原样透传供审计", h["pos_basis"] == "last_seen")


def test_direction():
    print("[方向映射]")
    cases = [(0, "东"), (45, "东南"), (90, "南"), (135, "西南"),
             (180, "西"), (225, "西北"), (270, "北"), (315, "东北"),
             (360, "东"), (-90, "北")]
    ok = all(direction_name(d) == n for d, n in cases)
    check("八方向 + 边界 + 负角", ok)


# ---------------------------------------------------------------- 准入策略
def test_policy():
    print("[保守准入]")
    p = HintPolicy()
    out = p.update([_move()])
    check("move 不直接产出提示", out == [])
    out = p.update([_vanish()])
    check("合格敌方消失产出 1 条", len(out) == 1)
    check("统计显示 shown=1", p.summary()["shown"] == 1)

    p = HintPolicy({"min_confidence": 0.9})
    p.update([])
    n0 = p.stats["shown"]
    p.update([_vanish(confidence=0.6)])
    check("低置信被拒", p.stats["shown"] == n0 and
          p.stats["filtered_confidence"] == 1)

    p = HintPolicy()
    p.update([_vanish(team="ally")])
    check("我方消失不提示", p.stats["filtered_team"] == 1)
    p.update([_vanish(pos_basis="predicted")])
    check("非 last_seen 硬拒绝", p.stats["filtered_pos_basis"] == 1)
    p.update([_vanish(note="cooldown|video_end")])
    check("视频结束的消失不提示", p.stats["filtered_video_end"] == 1)
    p.update([_vanish(visible_frames=3)])
    check("可见帧不足被拒", p.stats["filtered_visible_frames"] == 1)
    p.update([_vanish(duration_ms=300)])
    check("存在段过短被拒", p.stats["filtered_duration"] == 1)
    p.update([_vanish()])
    check("无移动证据被拒(require_motion)",
          p.stats["filtered_no_motion"] == 1)

    p = HintPolicy({"cooldown_ms": 6000})
    p.update([_move(dir_deg=10)])
    a = p.update([_vanish(t_ms=1000)])
    b = p.update([_vanish(t_ms=3000, event_id=2)])
    c = p.update([_vanish(t_ms=9000, event_id=3)])
    check("冷却内不重复提示", len(a) == 1 and len(b) == 0)
    check("冷却外可再次提示", len(c) == 1)

    p = HintPolicy({"enemy_only": False})
    p.update([_move(team="ally")])
    p.update([_vanish(team="ally")])
    check("enemy_only=False 时我方也展示", p.stats["shown"] == 1)

    p = HintPolicy()
    p.update([{"type": "appear", "team": "enemy", "slot_id": 9}])
    check("appear 事件被忽略", "shown" not in p.stats)
    # move 必须发生在 vanish 之前才被记住
    p = HintPolicy()
    p.update([_vanish(slot_id=5)])
    p.update([_move(slot_id=5)])
    check("vanish 之后的 move 不影响已拒绝判定",
          p.stats.get("filtered_no_motion") == 1)


# ---------------------------------------------------------------- 配置
def test_overlay_config():
    print("[悬浮窗配置]")
    n = normalize_config(None)
    check("默认值合法", n["position"] == "top-right" and 0 < n["opacity"] <= 1)
    n = normalize_config({"position": "左上", "opacity": 5, "font_size": 999,
                          "duration_ms": 1, "width": 99})
    check("非法位置回退默认", n["position"] == "top-right")
    check("透明度截断", n["opacity"] == 1.0)
    check("字号截断", n["font_size"] == 48)
    check("时长截断", n["duration_ms"] == 500)
    check("宽度截断", n["width"] == 320)
    for pos in ("top-left", "top-right", "bottom-left", "bottom-right", "custom"):
        c = normalize_config({"position": pos, "x": 10, "y": 20})
        w, hh = card_size(c)
        check(f"position={pos} 尺寸合法", w >= 320 and hh > 100)


def test_render():
    print("[离线渲染]")
    h = make_hint(_vanish(), _move())
    card = render_card(h, {"width": 480, "font_size": 18})
    check("卡片是 4 通道", card.ndim == 3 and card.shape[2] == 4)
    check("卡片非全黑", float(card[:, :, :3].mean()) > 5)
    frame = __import__("numpy").full((540, 960, 3), 90, __import__("numpy").uint8)
    out = composite(frame, h, {"position": "top-left", "width": 480,
                               "font_size": 18})
    check("合成图尺寸不变", out.shape == frame.shape)
    check("合成图发生了变化", float(abs(out.astype(int) - frame.astype(int)).sum()) > 0)
    check("原帧未被修改", frame[10, 10].tolist() == [90, 90, 90])


# ---------------------------------------------------------------- 合规闸门
def test_live_gate():
    print("[实时合规闸门]")
    try:
        live_gate(True, False, {})
        check("无确认拒绝 live", False)
    except ComplianceError:
        check("无确认拒绝 live", True)
    try:
        live_gate(True, True, {"compliance": {"allow_live_after_rules_check": False}})
        check("配置开关关闭拒绝 live", False)
    except ComplianceError:
        check("配置开关关闭拒绝 live", True)
    try:
        live_gate(True, True, {"compliance": {"allow_live_after_rules_check": True}})
        check("三重确认后放行", True)
    except ComplianceError:
        check("三重确认后放行", False)
    try:
        live_gate(False, False, None)
        check("离线模式不受闸门影响", True)
    except ComplianceError:
        check("离线模式不受闸门影响", False)
    # 默认配置里闸门必须默认关闭
    from lolcoach.config import load_config
    cfg = load_config(None)
    check("默认配置不允许实时", cfg["compliance"]["allow_live_after_rules_check"] is False)
    check("默认策略只报敌方", DEFAULTS["enemy_only"] is True)


def main() -> int:
    test_text_compliance()
    test_direction()
    test_policy()
    test_overlay_config()
    test_render()
    test_live_gate()
    print("=" * 46)
    print(f"{PASS + FAIL} 用例  PASS {PASS} / FAIL {FAIL}")
    if FAIL:
        print("ALL FAIL")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
