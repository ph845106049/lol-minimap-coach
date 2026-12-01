"""第九阶段 · 自动化回归测试入口。

一键跑全部测试套件（不依赖视频，秒级）。跑法：

    python tools/regression_stage9.py

包含：
- test_hints        提示策略/文案合规/悬浮窗/合规闸门
- test_events       事件引擎
- test_fusion       融合检测器
- test_audit        消失事件审计
- test_replay       连续回放/浮层
- test_pos_cooldown 位置冷却专项（第九阶段新增，含时间轴回退等 6 场景）

退出码：全部通过为 0，任一失败为 1。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def main() -> int:
    suites = [
        ("test_hints", "提示策略/文案/悬浮窗/合规"),
        ("test_events", "事件引擎"),
        ("test_fusion", "融合检测器"),
        ("test_audit", "消失事件审计"),
        ("test_replay", "连续回放/浮层"),
        ("test_pos_cooldown", "位置冷却专项（第九阶段新增）"),
    ]
    results = []
    for mod, desc in suites:
        print("=" * 60)
        print(f"[套件] {mod} — {desc}")
        print("=" * 60)
        try:
            m = __import__(mod)
            rc = m.main()
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        except Exception as e:  # noqa: BLE001
            print(f"[套件] {mod} 异常: {e}")
            rc = 1
        results.append((mod, rc == 0))
        print()

    print("=" * 60)
    print("回归汇总")
    print("=" * 60)
    ok = True
    for mod, passed in results:
        print(f"  {'PASS' if passed else 'FAIL'}  {mod}")
        ok = ok and passed
    total = len(results)
    passed_n = sum(1 for _, p in results if p)
    print(f"  套件 {passed_n}/{total} 通过")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
