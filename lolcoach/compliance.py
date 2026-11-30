"""合规边界声明与「实时对局」启用闸门。

本工具的设计边界（写入代码，不只是写在文档里）：

- **只读像素**：输入只能是录像文件，或 GDI 屏幕位图复制（``overlay.grab_desktop``）。
  不打开游戏进程，不读写内存，不注入 DLL，不发送任何键鼠/手柄输入。
- **不控制游戏**：没有任何按键、鼠标、窗口消息发送代码。
- **不做语音 / LLM / 完整英雄知识库**：提示层只消费事件结构化字段。
- **实时对局默认关闭**：``ScreenSource`` 必须同时满足
  1) CLI 显式 ``--live``；
  2) CLI 显式 ``--confirm-rules-reviewed``（用户声明已确认游戏规则允许）；
  3) 配置 ``compliance.allow_live_after_rules_check = true``。
  三者缺一，直接拒绝启动，而不是打警告继续跑。
"""
from __future__ import annotations

from typing import Optional

COMPLIANCE = {
    "reads": "video file pixels OR GDI screen bitmap copy (BitBlt)",
    "never": [
        "game process memory read/write",
        "DLL/code injection",
        "keyboard or mouse input simulation",
        "window message injection to the game",
        "voice output",
        "LLM calls",
        "paid APIs",
    ],
    "live_use": "必须先自行确认当前对局环境（官方规则/反作弊协议）允许此类纯视觉辅助工具",
}


class ComplianceError(PermissionError):
    """实时对局未通过合规确认时抛出。"""


def live_gate(args_live: bool, args_confirm: bool,
              cfg: Optional[dict] = None) -> None:
    """实时模式三重闸门；离线（录像）模式不受影响。"""
    if not args_live:
        return
    source = (cfg or {}).get("compliance", {})
    if not args_confirm:
        raise ComplianceError(
            "实时对局模式被拒绝：缺少 --confirm-rules-reviewed。\n"
            "启用前必须自行确认游戏规则允许使用纯视觉辅助工具；\n"
            "本工具不读内存、不注入、不模拟输入，但最终责任在使用者。")
    if not bool(source.get("allow_live_after_rules_check", False)):
        raise ComplianceError(
            "实时对局模式被拒绝：配置 compliance.allow_live_after_rules_check "
            "不为 true。\n请在确认游戏规则允许后，于配置文件中显式打开该开关。")
