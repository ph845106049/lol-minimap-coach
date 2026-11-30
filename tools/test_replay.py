"""第四阶段单测：对局闸门 / 悬浮窗过期 / 回放时间轴。

不依赖真实录像：用合成帧构造「对局」与「非对局」两种形态。
悬浮窗过期测试需要真实 Win32 窗口（Windows 上可用，其它平台自动跳过）。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.capture import ROI                      # noqa: E402
from lolcoach.gamephase import GamePhaseGate          # noqa: E402

PASS = FAIL = 0
FAILED: list[str] = []


def check(name: str, cond: bool, extra: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [ok] {name}")
    else:
        FAIL += 1
        FAILED.append(name)
        print(f"  [FAIL] {name} {extra}")


# ---------------------------------------------------------------- 合成画面
def minimap_frame(seed: int, size: int = 360, moving: bool = True) -> np.ndarray:
    """模拟对局小地图：固定纹理底 + 少量随帧移动的图标。"""
    rng = np.random.default_rng(1234)
    base = rng.integers(40, 90, (size, size, 3), dtype=np.uint8)
    img = base.copy()
    if moving:
        r = 6
        for k in range(4):
            x = int((seed * (7 + k * 3) + k * 70) % (size - 2 * r)) + r
            y = int((seed * (5 + k * 2) + k * 55) % (size - 2 * r)) + r
            cv2.circle(img, (x, y), r, (60, 60, 230), -1)
    return img


def full_frame(crop: np.ndarray, W: int = 1920, H: int = 1080,
               corner: str = "bl") -> np.ndarray:
    """把小地图贴到屏幕角落，其余区域填静态 UI 纹理。"""
    f = np.full((H, W, 3), 35, np.uint8)
    s = crop.shape[0]
    x = 23 if corner == "bl" else W - s - 23
    y = H - s - 42
    f[y:y + s, x:x + s] = crop
    return f


def test_gate_accepts_game() -> None:
    print("对局闸门 · 对局画面")
    g = GamePhaseGate({"phase_gate": {"enabled": True}})
    roi = ROI(23, 1080 - 360 - 42, 360, 360, 0.95, "auto-bl")
    states = []
    for i in range(80):
        states.append(g.update(full_frame(minimap_frame(i * 3)), roi))
    check("连续对局帧后进入 IN_GAME", states[-1] is True)
    check("前 N 帧处于预热（仍在 OUT）", states[0] is False)
    check("enter 只发生一次", g.stats["entered"] == 1,
          f"entered={g.stats['entered']}")


def test_gate_rejects_fallback() -> None:
    print("对局闸门 · 定位失败（fallback）")
    g = GamePhaseGate({"phase_gate": {"enabled": True}})
    roi = ROI(1621, 781, 291, 291, 0.0, "fallback")
    for i in range(60):
        g.update(full_frame(minimap_frame(i)), roi)
    check("fallback 一律拒绝", g.in_game is False)
    check("计入 reject_fallback", g.stats["reject_fallback"] == 60,
          str(g.stats))


def test_gate_rejects_static() -> None:
    print("对局闸门 · 静止画面（加载/结算）")
    g = GamePhaseGate({"phase_gate": {"enabled": True}})
    roi = ROI(23, 678, 360, 360, 0.95, "auto-bl")
    still = minimap_frame(0, moving=False)
    for _ in range(90):
        g.update(full_frame(still), roi)
    check("完全静止 → 不进入对局", g.in_game is False)
    check("计入 reject_motion", g.stats["reject_motion"] > 0, str(g.stats))


def test_gate_rejects_size_jitter() -> None:
    print("对局闸门 · 尺寸跳变（选人界面）")
    g = GamePhaseGate({"phase_gate": {"enabled": True}})
    sizes = [180, 420, 300, 520, 200, 470, 260, 380]
    for i in range(120):
        s = sizes[i % len(sizes)]
        roi = ROI(23, 1080 - s - 42, s, s, 0.95, "auto-bl")
        g.update(full_frame(minimap_frame(i * 2, size=s)), roi)
    check("尺寸不稳定 → 不进入对局", g.in_game is False)
    check("计入 reject_size_unstable", g.stats["reject_size_unstable"] > 0,
          str(g.stats))


def test_gate_exits_after_failures() -> None:
    print("对局闸门 · 退出与重新进入")
    g = GamePhaseGate({"phase_gate": {"enabled": True}})
    roi = ROI(23, 678, 360, 360, 0.95, "auto-bl")
    for i in range(60):
        g.update(full_frame(minimap_frame(i * 3)), roi)
    entered = g.in_game
    still = minimap_frame(0, moving=False)
    for _ in range(120):
        g.update(full_frame(still), roi)
    check("对局中进入 IN_GAME", entered is True)
    check("连续失败后退出对局", g.in_game is False)
    check("exited 计数为 1", g.stats["exited"] == 1, str(g.stats))


def test_gate_disabled_passthrough() -> None:
    print("对局闸门 · 关闭时直通")
    g = GamePhaseGate({"phase_gate": {"enabled": False}})
    roi = ROI(0, 0, 100, 100, 0.0, "fallback")
    check("关闭后恒为 True", g.update(np.zeros((1080, 1920, 3), np.uint8), roi))


def test_gate_size_bounds() -> None:
    print("对局闸门 · 尺寸越界")
    g = GamePhaseGate({"phase_gate": {"enabled": True}})
    roi = ROI(0, 0, 900, 900, 0.95, "auto-br")
    for i in range(60):
        g.update(full_frame(minimap_frame(i), W=1200, H=1200), roi)
    check("超出 max_size 被拒", g.stats["reject_size"] > 0, str(g.stats))


# ---------------------------------------------------------------- 悬浮窗过期
def test_overlay_expiry() -> None:
    print("悬浮窗 · 到期自动关闭（poll 持续调用）")
    try:
        from lolcoach.overlay import FloatingHintWindow
        w = FloatingHintWindow({"position": "top-right", "duration_ms": 600,
                                "width": 460, "font_size": 18})
    except Exception as exc:                     # 非 Windows / 无桌面
        print(f"  [skip] 无可用窗口环境: {exc}")
        return
    hint = {"lines": ["测试标题", "第二行", "第三行", "第四行", "第五行"]}
    try:
        w.show(hint)
        check("show 后可见", w.visible is True)
        t0 = time.monotonic()
        while w.visible and time.monotonic() - t0 < 3.0:
            w.poll()
            time.sleep(0.01)
        elapsed = time.monotonic() - t0
        check("poll 循环内自动隐藏", w.visible is False, f"elapsed={elapsed:.2f}s")
        check("关闭时刻≈配置时长", 0.55 <= elapsed <= 1.6, f"elapsed={elapsed:.2f}s")
        check("expire_count 计入 1 次", w.expire_count == 1,
              str(w.expire_count))

        # 不调用 poll 的对照组：窗口不会自己消失（这正是原 bug 的形态）
        w2 = FloatingHintWindow({"position": "top-right", "duration_ms": 300,
                                 "width": 460, "font_size": 18})
        w2.show(hint)
        time.sleep(0.8)
        check("不 poll 时窗口保持可见（复现原 bug）", w2.visible is True)
        w2.poll()
        check("补一次 poll 立即关闭", w2.visible is False)
        w2.close()
    finally:
        w.close()


def main() -> int:
    print("=" * 62)
    print(" 第四阶段单测：对局闸门 / 悬浮窗过期")
    print("=" * 62)
    test_gate_accepts_game()
    test_gate_rejects_fallback()
    test_gate_rejects_static()
    test_gate_rejects_size_jitter()
    test_gate_exits_after_failures()
    test_gate_disabled_passthrough()
    test_gate_size_bounds()
    test_overlay_expiry()
    print("-" * 62)
    print(f" 通过 {PASS} / {PASS + FAIL}")
    if FAILED:
        print(" 失败用例: " + ", ".join(FAILED))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
