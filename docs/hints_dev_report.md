# 第三阶段 · 小地图文字提示工具 —— 开发报告

> 目标调整：项目不再开发"完整 AI 教练"，收敛为**纯视觉小地图文字提示工具**。
> 敌方英雄从迷雾里消失时，在屏幕上弹一条中文文字卡片：最后可见区域、最后可见时刻、
> 可能去向（明确标注"推测"），**绝不输出迷雾中的确定坐标**。
> 配套文档：[`hints_acceptance.md`](./hints_acceptance.md)（测试结果与证据截图）

---

## 1. 复用边界：算法零改动

| 既有模块 | 角色 | 本阶段改动 |
|---|---|---|
| `detector.build_detector`（BG 后端） | 帧级英雄检测 | **无** |
| `tracker.CentroidTracker` | 质心跟踪、稳定 ID | **无** |
| `events.EventEngine` | slot 状态机：appear/move/vanish | **无** |
| `capture.ROILocator` | 小地图 ROI 定位 | **无** |
| `events_runner.run_events` | 离线回放主循环 | 仅加了两个只读钩子参数 |

新增的只有**事件消费者**，全部在管线的末端：

```
录像 ──> ROILocator ──> build_detector ──> CentroidTracker ──> EventEngine
                                                                │ 只读事件流
        ┌───────────────────────────────────────────────────────┘
        ├> hints.HintPolicy     保守准入（7 道闸门）
        ├> hints.make_hint      文案生成（坐标不出文本）
        └> overlay.FloatingHintWindow   Win32 悬浮窗 / 证据渲染
```

## 2. 新增模块

| 文件 | 职责 |
|---|---|
| `lolcoach/hints.py` | `HintPolicy` 准入门 + `make_hint` 文案模型。只消费事件字段，不反喂上游 |
| `lolcoach/overlay.py` | 纯标准库 `ctypes` Win32/GDI：置顶、透明、点击穿透的悬浮窗；离屏渲染同款卡片；`grab_desktop` 只读截屏 |
| `lolcoach/compliance.py` | 实时对局三重闸门（CLI 确认 × 配置开关 × 规则确认声明） |
| `lolcoach/hints_runner.py` | 离线/实时两条管线 + 证据图生成 |
| `tools/test_hints.py` | 49 用例单测（不依赖视频） |
| `tools/hints_acceptance.py` | ring vs bg 消失事件对比（只读事件 JSON） |

## 3. 关键设计决策

### 3.1 提示准入：宁可不提示，不能刷屏

`HintPolicy` 在事件引擎的冷却/爆发抑制之上再加 7 道独立闸门：

1. **只报敌方**（`enemy_only`，默认开）
2. **pos_basis 必须 `last_seen`** —— 非此值是硬错误，拒绝显示而不是兜底猜测
3. **跳过视频结尾**的 `video_end` 伪消失（素材截断产生，不是真消失）
4. **置信度 ≥ 0.55**
5. **可见帧 ≥ 8**
6. **存在段 ≥ 800ms**
7. **必须有可见移动证据**（`require_motion`）+ **同 slot 冷却 6s**

第 7 条是刻意的保守取舍：站桩后消失的英雄不会触发提示（漏报），
但静态装饰误报（appear/vanish 齐全却从不移动）被整类挡掉。实测 clip_a 20 秒内
敌方消失 15 条，只展示 2 条（展示率 13.3%），且 2/2 人工核对属实。

### 3.2 文案迷雾合规：坐标进不了文本

- 卡片五行：标题 / 最后可见区域 / 最后可见时刻 / **可能去向（推测）** / 免责声明。
- 可能去向只输出**方向词或粗区域名**（"向东北""或接近下半野区"），
  由消失前最后一个可见 move 的方向角推出；坐标计算留在函数内部，
  永不拼进文本。单测用正则断言文本中不得出现 `(x,y)`、`px`、`world`、`坐标` 等形式。
- 每条提示都带 `inferred=True` 与免责声明"推测仅供参考，不是迷雾中的当前位置"。
- 无可见移动证据时明说"可见轨迹不足，无法判断"，不编造方向。

### 3.3 悬浮窗：零新依赖的 Win32 原生实现

环境没有 Tkinter 和 Pillow，**不引入任何新依赖**，用 `ctypes` + Win32/GDI：

- 置顶（`TOPMOST`）、分层透明（`SetLayeredWindowAttributes`）、
  点击穿透 + 不抢焦点（`WS_EX_TRANSPARENT|NOACTIVATE`），
  全屏游戏中不会被点中、不偷键盘。
- 原生 GDI 文本渲染，中文用微软雅黑，无字体贴图问题。
- 位置（四角/自定义）、透明度、字号、提示时长全部来自 `config.hints.overlay`，
  CLI 可用 `--overlay-*` 覆盖，`normalize_config` 做范围钳制。
- `PrintWindow` 捕获**真实窗口**位图 → 运行截图是真实渲染，不是离屏重绘。

### 3.4 实时对局：默认锁死，三重闸门

`--live` 模式（GDI 屏幕位图复制，只读像素）必须同时满足才启动：

1. CLI 显式 `--live`
2. CLI 显式 `--confirm-rules-reviewed`（用户声明已确认游戏规则允许）
3. 配置 `compliance.allow_live_after_rules_check = true`（默认 `false`）

缺任何一个直接拒绝启动（退出码 2），打印合规说明——不是警告后继续跑。

### 3.5 证据链：离线验收三类截图

每条提示产出：`hintXX_window.png`（真实悬浮窗 PrintWindow 截图）、
`hintXX_desktop.png`（桌面实景：回放窗口 + 置顶提示窗一起截屏）、
`hintXX_frame.png`（触发帧 + 卡片合成复核图）、`hintXX_minimap_review.png`
（最后可见位置的小地图放大红圈图）。

## 4. 踩坑记录

| 坑 | 现象 | 修复 |
|---|---|---|
| `ctypes.wintypes` 类型缺失 | `LRESULT/HGDIOBJ/HFONT/HBITMAP/ATOM` 在 64 位下落到 32 位 int，窗口创建直接崩 | 显式定义 `LRESULT = c_longlong` 等，全部句柄用 `HANDLE` |
| `enemy_only=False` 时我方 move 不被记住 | `HintPolicy` 分支硬编码 `team=="enemy"`，我方 vanish 永远落在"无移动证据"被拒 | 记忆条件改为 `team=="enemy" or not enemy_only`（单测抓出） |
| 桌面截图泄露隐私 | 证据图里带出桌面其他窗口（浏览器等） | 提示窗悬到回放窗口右上角内侧，截图只裁窗口区域 |
| `video_end` 伪消失 | 20 秒素材截断处 8 条 vanish 其实是"录像结束了" | 准入门显式跳过 `note` 含 `video_end` 的事件 |
| BitBlt 不含分层窗口 | 截屏里透明提示窗消失 | `SRCCOPY | CAPTUREBLT` 组合 |

## 5. 已知限制

1. **展示率 13.3% 是取舍不是缺陷**：7 道闸门换来的低误报；站桩消失不提示。
2. **实时模式 ROI 定位器**在没有对局画面的桌面截图上会误锁定任意方形 UI
   （冒烟测试把桌面一个 567px 方块认成小地图，score=1.00）——与阶段二验收
   P2-6 同源，真实对局画面下未复现。
3. **事件精确率受上游检测精度限制**（阶段二 P=0.40 的教训）；BG 后端已把
   敌方消失误报源砍掉 44%（见验收报告 §3），提示层在此之上再过滤。
4. **推不了"他在哪"**：设计上就不可能——迷雾中的位置信息不存在于像素里。
