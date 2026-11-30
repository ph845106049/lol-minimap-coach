# LoL 纯视觉小地图文字提示工具（阶段一识别 / 阶段二事件 / 阶段三提示 / 阶段四连续回放 / 阶段五验收可信度）

只吃**像素**（录像文件，或 GDI 屏幕位图复制），在敌方英雄从迷雾里消失时，
在屏幕角落弹一条中文文字卡片：**最后可见区域、最后可见时刻、可能去向（明确标注"推测"）**。
不读内存、不注入、不模拟键鼠、不控制游戏、不做语音 / LLM / 英雄知识库、不调付费 API。
**实时对局启用前须确认游戏规则允许**（代码里有三重闸门，默认锁死）。

![HUD 预览](docs/hud_preview.png)

---

## 1. 这个阶段做了什么

| 能力 | 实现 |
| --- | --- |
| 小地图区域定位 | 四边独立直线检测 + 横竖边长一致性约束 + 多尺度阶梯，输出置信度 |
| 裁剪 | 只处理小地图 ROI，1080p 全帧 → 300×300 左右 |
| 敌我识别（合成/风格化） | `color` 后端：HSV 队色分割 + 轮廓几何过滤（红=敌 / 蓝=我） |
| 敌我识别（真实客户端） | `ring` 后端：霍夫圆生成候选 + 8 扇区环带队色验证（见 §4.1） |
| 图标粘连拆分 | 距离变换找内切圆心，两个贴在一起的图标能拆成两个 |
| 坐标输出 | ROI 像素坐标 / 归一化 0-1 / 换算后的游戏世界坐标（15000 单位制） |
| 稳定 ID | 轻量质心跟踪，容忍 12 帧丢失 |
| 预览窗口 | 左：放大小地图 + 检测框；右：FPS / 延迟 / 敌我数量 / 坐标表 / 延迟曲线 |
| 指标 | P/R/F1、队伍判定准确率、定位误差、ID 切换率、FPS、逐段延迟 |
| 真实录像验收 | `accept` 子命令：定位稳定性 / 检出分布 / 轨迹质量 / 失败案例截图 / 多分辨率扫描 / 人工复核评分 |
| 英雄身份（可选） | 自备图标模板做匹配，给 `hero` 字段，不需要训练 |
| **事件引擎（阶段二）** | **slot 状态机：出现 / 移动 / 消失事件 + 置信度 + 冷却 + `events.csv`** |
| **迷雾合规** | **`lost` 状态不更新位置，`vanish` 只带最后可见位置，不做任何外推** |
| **连跑与稳定性（阶段四）** | **`replay` 子命令：录像连续回放 + 对局闸门 + CPU/RSS/GPU 采样** |
| **验收与准确率（阶段五）** | **`accept-vanish` 子命令：消失事件双口径精确率 + 分区统计（峡谷/大乱斗）** |

**明确不做**：语音、LLM、RAG、完整英雄知识库、游戏进程交互（读内存/注入/模拟输入）。

---

## 4.3 第三阶段：文字提示层（当前形态）

复用 BG 检测 → 跟踪 → 事件引擎（算法零改动），在末端加一个**保守准入的提示层**，
把"敌方英雄消失"变成一条中文文字卡片，弹在独立的置顶悬浮窗里。

![实际运行](docs/evidence/hint02_desktop.png)

```bat
:: 离线：录像 → 悬浮窗 + 证据截图（真实运行画面）
python main.py hints --source data/real/clip_a.mp4 --backend bg --start 13 --end 33

:: 关闭悬浮窗，只要证据图
python main.py hints --source x.mp4 --no-window

:: 提示窗位置/透明度/字号/时长（也可在 config.hints.overlay 里配）
python main.py hints --source x.mp4 --overlay-position bottom-right --overlay-opacity 0.7 ^
    --overlay-font-size 18 --overlay-duration-ms 8000

:: 提示层单测（49 用例，秒级）
python main.py test-hints
```

卡片内容（五行，坐标永不出现在文本里）：

```
敌方英雄消失
最后可见区域：下路
最后可见时刻：录像 24.3s
可能去向（推测）：向东北离开最后可见点
推测仅供参考，不是迷雾中的当前位置
```

实测（人机录像 clip_a 13–33s，BG 后端）：敌方消失事件 15 条 → 保守准入后展示 2 条，
**2/2 人工核对属实**；对比旧 ring 后端，敌方 vanish 误报 **-44.4%**、提示条数 **-71.4%**。

合规边界（写进了代码）：

- 只读像素：输入只能是录像文件或 GDI 屏幕位图复制（`BitBlt`），不打开任何进程；
- 不模拟键鼠、不注入、不控制游戏；无语音、无 LLM、无英雄知识库、无付费 API；
- 迷雾合规：提示只带最后可见区域/时刻 + 方向词推测，单测断言文本中无坐标；
- **实时对局模式默认锁死**：`--live` + `--confirm-rules-reviewed` + 配置
  `compliance.allow_live_after_rules_check=true` 三者齐备才启动，
  且启用前须自行确认游戏规则允许。

详见 **[docs/hints_acceptance.md](docs/hints_acceptance.md)**（测试结果与证据截图）与
**[docs/hints_dev_report.md](docs/hints_dev_report.md)**（设计决策与踩坑）。

---

## 4.4 第四阶段：连续回放、对局闸门与稳定性

三个阶段合起来才能当工具用：**提示要按时消失、要跟着视频时间轴走、非对局画面
不能乱报、还要能连跑半小时不崩**。

```bat
:: 完整录像连续回放（提示随视频时间轴出现/消失，可循环重放做长跑）
python main.py replay --source data/real/raw_b.mp4 --backend bg --repeat 11 ^
    --min-seconds 1800 --no-display --evidence-every 60 --out out/stage4/stability

:: 关掉对局闸门做对照实验
python main.py events --source x.mp4 --backend bg --no-phase-gate

:: 回归
python tools/test_replay.py
```

**修掉的三个缺陷**

| 缺陷 | 根因 | 结果 |
| --- | --- | --- |
| 提示不按时关闭 | 过期是惰性的，只 `show()` 不 `poll()` | 1272 次显示 / 0 次过期违规 |
| 回放不按时间轴走 | 跑满全片再打印；循环重放时冷却时间轴回退 | 11 轮连续回放，节拍无漂移 |
| 非对局画面被当小地图 | ROI 定位器会锁到方形 UI | 完整流程素材放行率 10.4%，纯对局 98.5–100% |

**对局闸门**（`lolcoach/gamephase.py`）不猜界面语义，只用三条可测量：ROI 尺寸
稳定性、逐帧 motion 中位数、定位置信，配 30 帧进 / 90 帧出的迟滞双状态机。

**30 分钟稳定性**（32 分 39 秒 / 56551 帧 / 11 轮）：CPU 均值 12.0%、RSS 313MB
（净漂移 +3.6MB，无泄漏）、GPU 30.3%、检测 24.1ms/帧（p95 28.0）、提示 1272 条、
过期违规 0。

![资源曲线](docs/evidence/stage4/resource_curves.png)

**必须说清的一件事**：敌方消失事件的精确率**不达标**。第四阶段测得的 2.0% 已在
阶段五被证明是**测量错误**（审计脚本采样键冲突 + 归一化基准错位），修正后为
**8.0%**（525 条，95% CI 6.0–10.6%），展示提示口径 8.5%（258 条）。数字仍然很低，
但成因已从「位置错」改判为「短时丢检」：52% 的可复现事件在 100ms 内就回到原位，
而独立后端在同一帧能稳定看到图标。

详见 **[docs/stage4_acceptance.md](docs/stage4_acceptance.md)**（第四阶段 7 条结论）、
**[docs/stage4_dev_report.md](docs/stage4_dev_report.md)**，以及修正与重新验收的
**[docs/stage5_acceptance.md](docs/stage5_acceptance.md)**、
**[docs/stage5_fix_report.md](docs/stage5_fix_report.md)**。

---

## 4.5 第五阶段：验收可信度与事件准确性

**修掉的三个缺陷**

| 缺陷 | 根因 | 结果 |
| --- | --- | --- |
| 审计判定失真 | 采样键 `p:i` / `s:k` 都被压成同一整数互相覆盖；起点带实际只有 100ms | 精确率 2.0% → **8.0%**（重测） |
| 坐标基准错位 | 用引擎创建时冻结的 ROI 尺寸（302~374 浮动）做归一化，误差达 18% | 位置偏差不再被判成「空地」 |
| 退出对局伪消失 | 闸门 90 帧迟滞期内 + `flush()` 收尾都会产出 vanish | 事件流中收尾类消失 **0 条**（原 24 条） |

修复方式：采样键改成 `(事件, 带, 序号)` 三键；坐标用**事件所在帧**的真实 ROI 尺寸
归一化；闸门新增 `exit_pending`（0.5s 预警）→ 引擎开观察窗 → 确认退出时撤销窗口内的
vanish；片尾与退出的收尾事件统一进 `_suppressed` 旁表（`--emit-suppressed` 仍可取回）。

**双口径精确率**（525 条敌方消失，ARAM 4 段录像）

| 口径 | 样本 | TP | 精确率 | 95% CI |
| --- | --- | --- | --- | --- |
| 原始事件 | 525 | 42 | 8.0% | 6.0–10.6% |
| 展示提示 | 258 | 22 | 8.5% | 5.7–12.6% |

准入层**没有**提升精确率——它拦的是「低置信 / 短时可见」，而误报主体是「高置信的
短时丢检」，两者维度不匹配。这条结论比数字本身更重要。

**召唤师峡谷离线验收通道**（`accept-vanish --map sr`）：地图 profile（是否有迷雾、
消失密度经验上限）+ 事件回放 + 像素复核审计 + 原始/展示双口径 + 分区统计 + Markdown
报告，一条命令跑完。本机无峡谷素材，通道已就绪并有用例覆盖，`--check` 可自检。

```bash
python main.py accept-vanish --source data/real/clip_a.mp4 --map aram
python main.py accept-vanish --source data/real/<sr_video>.mp4 --map sr
python main.py accept-vanish --check --map sr --source data/real/<sr_video>.mp4
```

![审计修正前后对比](docs/evidence/stage5_compare.png)

---

## 2. 安装

Windows 10/11 + Python 3.10~3.13（本机实测 Python 3.13.14 / OpenCV 5.1.0 / RTX 4080 SUPER）。

```bat
cd lol-minimap-coach
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py doctor
```

`doctor` 会打印环境、显卡、以及一次 300×300 ROI 的实测检测耗时：

```
Python      3.13.14  (Windows-11-10.0.26300-SP0)
OpenCV      5.1.0
GPU         NVIDIA GeForce RTX 4080 SUPER, 16376 MiB, 621.24
PyTorch     未安装（默认 color 后端不需要；YOLO 后端需要）
自测        300x300 ROI 检测 0.68 ms/帧 (≈1475 FPS CPU)，命中 10 个图标
```

### 关于 GPU（RTX 4080 SUPER）

- 默认 `color` 后端是纯 OpenCV CPU 路径，**单帧 1.3ms 左右，30fps/60fps 实时都绰绰有余**，显卡基本闲置——这是“轻量化优先”的结果，不是没做加速。
- 需要 GPU 的路径是 YOLO 后端（第二阶段识别具体英雄/图标类型时才划算）：

```bat
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements-gpu.txt
python main.py doctor          :: 应显示 cuda=True device=NVIDIA GeForce RTX 4080 SUPER
python main.py run --source xxx.mp4 --backend yolo --device 0
```

- `--backend yolo` 但没给权重时会打印 warning 并自动回退 color 后端，不会崩。
- 权重需要自己标注小地图图标训练（`detector.yolo.weights`，类别名含 `enemy`/`ally`）。

---

## 3. 三条命令跑起来

```bat
:: 1) 生成带逐帧标注的测试录像（1080p / 450 帧 / 10 个英雄）
python main.py gen-test

:: 2) 跑识别 + 预览窗口 + 指标（窗口里按 q 退出）
python main.py run --source data/bench.mp4 --gt data/bench_gt.json

:: 3) 无窗口回归，产出视频和指标文件
python main.py run --source data/bench.mp4 --gt data/bench_gt.json --no-display --save out/preview.mp4 --save-pred
```

一键自检（生成小样本 → 跑完整管线 → 校验门槛，退出码 0/1，可直接进 CI）：

```bat
python main.py selftest
```

```
 ROI         (1019,459) 243x243 来源=auto-br 得分=1.00
 召回/精确   0.879 / 0.933   (门槛 0.8/0.9)
 队伍判定    1.000
 定位误差    1.18 px
 检测延迟    1.07 ms/帧  (430 FPS 含解码)
 结论        PASS
```

> `selftest` 用的是**合成数据 + `color` 后端**，只保证"改动不破坏已有能力"。
> 真实录像请用下一节的 `accept`，两者互不替代。

### 预览窗口

| 按键 | 作用 |
| --- | --- |
| `q` / `Esc` | 退出 |
| `空格` | 暂停 / 继续（暂停时画面叠加 PAUSED） |
| `s` | 存一张当前 HUD 到 `out/snap_*.png` |
| `m` | 切换队色掩膜叠加，用于调阈值 |

`--show-full` 额外弹一个“整帧 + ROI 框”窗口，用来确认小地图定位对不对。

---

## 4. 实测指标

测试数据：`data/bench.mp4`，1920×1080 @30fps，450 帧，5 敌 5 我，含相互遮挡、战争迷雾消失、噪声与亮度抖动。

```
[roi] auto score=1.000 rect=(1602,762,306,306)     ← 真值 (1606,766,300,300)，含 3px 面板描边
吞吐      core 256.9 FPS   wall 88.0 FPS（含 HUD 合成 + H.264 落盘）
延迟(ms)  解码 2.51 | 检测 1.32 (p95 1.62) | 跟踪 0.06 | 整帧 8.29
准确率    precision 0.987  recall 0.858  F1 0.918  队伍判定 0.997
定位误差  均值 1.29 px（小地图 300px 的 0.43%）
匹配      TP 3788  FP 49  FN 627   ID 切换率 0.010
各队召回  enemy 0.782  ally 0.931
```

怎么读这组数：

- **召回 0.858 已接近本测试集的上限 0.875。** 统计下来有 12.5% 的 GT 目标与另一个目标相距 <14px（两个 22px 的图标几乎重叠），一个色块只能给出一个中心，这部分物理上无法同时命中两个。
- **精确率 0.987**：FP 主要来自我方基地菱形在特定压缩噪声下短暂越过饱和度阈值，约每 9 帧 1 个。
- **定位误差 1.29px** 说明坐标本身很准，误差集中在重叠/半遮挡的少数帧（p95 = 8.06px）。
- **FPS**：`core` 是纯处理吞吐（不含预览与编码），`wall` 是把 HUD 合成并写 1140×666 视频的端到端速度。30fps 录像回放毫无压力，还能 2~8 倍速跑。

---

## 4.1 真实录像验收（`ring` 后端）

合成数据能证明"算法自洽"，但证明不了"在真实客户端上能用"。真实小地图上的英雄是
**20~30px 圆形头像 + 2~4px 队色描边**，`color` 后端的轮廓法在这里完全失效（描边断成圆弧，
面积/圆度全部失真）。所以新增 `ring` 后端并配一套真实验收工具：

```bat
:: 真实录像：定位稳定性 / 检出分布 / 轨迹质量 / 失败案例 / 多分辨率 / 人工复核
python main.py accept --source data/real/clip_b.mp4 --backend ring --stride 1 ^
    --max-frames 600 --review-frames 150,300,470 --dump-frames ^
    --labels data/real/labels_b2.json --out out/accept
```

产物：`out/accept/<片名>_accept.md`（报告）、`*_accept.json`（全量指标）、
`*_frames.json`（逐帧检出）、`<片名>_cases/`（失败帧截图 + 复核图 + 拼图）。

### 两段真实素材的结果

| 指标 | clip_b（排位，右下 308px） | clip_a（人机，左下 368px） |
|---|---|---|
| 画面 | 1920×1080 @30fps | 同 |
| 小地图定位 | 308.5 px **±1.1**，100% 自动 | 367.9 px **±1.09**，100% 自动 |
| 每帧检出 | 4.31（0~8） | 8.12（4~14） |
| 轨迹 / 平均寿命 | 47 条 / 55 帧 | 91 条 / 54 帧 |
| 单帧轨迹占比 | 31.9% | 20.9% |
| 检测耗时 | **3.45 ms/帧** | **4.16 ms/帧** |
| 定位耗时（摊薄） | 1.37 ms/帧 | 3.12 ms/帧 |
| 跨分辨率定位成功率 | 720p~1440p 均 100% | 同 |
| **识别精确率 / 召回率** | **0.615 / 0.471** | **0.500 / 0.778** |

结论：**定位、追踪、性能三项达标；图标识别未达标（合 F1 0.57）。**
瓶颈不是调参，而是信息量——308px 小地图上描边只有 2~3 px，再经视频二次压缩后，
英雄环和地图上的装饰环（眼位圆环链、基地纹样、塔徽章外圈）在单帧上几乎同分布。

![误报/漏报类型](docs/fp_taxonomy.png)

绿色的圈是正确检出，橙色的圈是误报：#4 塔盾形徽章、#5 野怪营地、#6 眼位圆环、
#7 基地装饰、#8 河道色块、#10 装饰环簇；#3 和 #11 是白色/浅金描边的英雄——
它们没有队色，是当前最大的漏检来源。

完整分析、失败清单和后续建议见 **[docs/real_acceptance.md](docs/real_acceptance.md)**；
本轮代码改动明细、算法决策依据与踩坑记录见 **[docs/dev_report.md](docs/dev_report.md)**。

> 实用建议：游戏内把「小地图尺寸」调到**最大**。本素材里 368px 的小地图比 308px 的
> 召回高 0.31、F1 高 0.08，是零成本提升。

---

## 4.2 第二阶段：小地图事件引擎

把逐帧检测聚合成可播报的事件（出现 / 移动 / 消失），输出 `events.csv`。
**不改动第一阶段的 detector / tracker**，事件层接在追踪器之后。

```bat
python main.py events --source data/real/clip_a.mp4 --backend ring --start 13 --max-frames 600
```

产出：

| 文件 | 内容 |
|---|---|
| `out/events/clip_a_events.csv` | 34 列结构化事件，供语音模块读取 |
| `out/events/clip_a_events.json` | 完整指标 + 自检 + 事件明细 |
| `out/events/clip_a_timeline.png` | 每个英雄存在段的时间线（最直观的验收证据） |
| `out/events/clip_a_snaps/` | 事件触发帧的小地图截图 |

实测（两段素材，20 s / 17 s）：

| 指标 | clip_a（人机 368px） | clip_b（排位 308px） |
|---|---|---|
| 事件总数 | 82（出现 20 / 移动 24 / 消失 38） | 72（16 / 27 / 29） |
| 事件引擎开销 | 0.18 ms/帧 | 0.09 ms/帧 |
| 战争迷雾合规 | 0 违规 | 0 违规 |
| 重复出现 slot | 0（`appear_per_slot=1.00`） | 0 |
| **事件语义正确率** | **0.40**（人工抽检 20 个） | — |

关于最后一行：事件的**机制**全部通过验证，但**语义精度**受限于第一阶段的检测
精确率（P≈0.5）。抽检出的 12 个误报全部来自上游（9 个蓝色防御塔图标、3 个左上角
UI 信号点），事件引擎无法用时序规则区分"圆形的塔"和"圆形的人"。

详见 **[docs/events_acceptance.md](docs/events_acceptance.md)**（验收）与
**[docs/events_dev_report.md](docs/events_dev_report.md)**（设计与踩坑）。

### 事件引擎做了什么

```
track ──关联──► slot（英雄存在段）──► appear / move / vanish
```

- **slot 层**：`tracker.max_age` 只有 0.4 s，漏检超时就会换新 ID。slot 用「同队 +
  距离 + 时间」把多个短命 track 链成一个存在段，这是"过滤重复事件"的核心。
- **迷雾合规**：`lost` 状态的 slot 位置**永不更新**，`vanish` 事件只带
  `last_seen` 位置 + `age_since_last_seen_ms`，字段 `pos_basis` 恒为 `last_seen`，
  机器可校验。不做任何速度外推。
- **三层过滤**：入场双门槛（5 帧 / 300 ms）→ 重连去重 → 静态 slot 清理（用中位
  偏移判「钉在像素上不动的装饰」）。
- **冷却两级**：同 slot 同类事件冷却（move 1.2 s / vanish 4 s）+ 全局爆发抑制
  （2 s 窗口内同队同类最多 3 条）。

---

## 5. 换成自己的录像

```bat
:: 1) 交互标定小地图（拖框 → 回车），结果写到 config/roi.json
python main.py calibrate --source D:\replays\match.mp4 --out config/roi.json

:: 2) 用标定结果跑
python main.py run --source D:\replays\match.mp4 --roi-json config/roi.json --save out/match.mp4

:: 或者直接给坐标
python main.py run --source D:\replays\match.mp4 --roi 1620,780,300,300
```

真实录像通常需要动 2~3 个参数（用 `--config config/example.json` 复制一份改）：

| 现象 | 调什么 |
| --- | --- |
| 真实客户端录像漏检多 | 先换 `--backend ring`；再调 `detector.ring.r_min_ratio` / `r_max_ratio`（图标半径 / 小地图短边，实测 0.024~0.062） |
| ring 后端误检装饰/塔图标 | 提高 `detector.ring.sector_need`（默认 6/8）、`cover_min`（0.42）、`radial_min`（0.55） |
| ring 后端召回过低 | 降低 `sector_need` 到 5、`sector_min` 到 0.35，或按你的客户端重标定 `ring.teams.*.hsv` |
| 漏检（图标偏暗/被压缩糊了，color 后端） | `detector.sat_min` 150 → 120；`detector.val_min` 90 → 70 |
| 误检 UI 元素、野怪、特效（color 后端） | 提高 `sat_min`、`min_area_ratio`、`min_r_ratio` |
| 图标尺寸和预期不符 | `min_area_ratio` / `max_area_ratio`（相对 ROI 面积） |
| 敌方/我方颜色不是纯红/蓝（皮肤、色盲模式、滤镜） | 改 `detector.teams.*.hsv`（color）/ `detector.ring.teams.*.hsv`（ring）色相区间 |
| ID 频繁跳变 | 提高 `tracker.gate_scale`、`tracker.max_age` |
| 固定位置的装饰总被误检 | 试 `detector.static_filter.enabled=true`（或 `--no-static` 反向对比），见验收报告第 8 节 |

小提示：直播间画面有缩放和 UI 覆盖，优先用**游戏内录像/回放**全屏录制；分辨率固定后 ROI 一次标定可长期复用。

---

## 6. 管线原理

```
录像帧 ──► ROI 定位 ──► 裁剪 ──► 检测（color / ring 两种后端）──► 跟踪(ID) ──► 坐标输出
```

1. **ROI 定位**：真实 HUD 的小地图边框是 2~4 条**平行装饰线**，靠"矩形边框评分"完全找不到。改成
   **四边独立直线检测**：左右两条贴边竖线给出边长和水平位置（配合"贴屏幕角落"约束），上下两条长横线
   给出顶/底边，并要求横竖两个边长一致（相对差 ≤ 0.10）；直线长度阈值按 0.55 → 0.30 → 0.18 三档阶梯
   放宽，适配 250~400px 的不同小地图尺寸。真实两段素材上评分都是 1.00、尺寸抖动 1.1px。
2. **`color` 后端（合成/风格化）**：敌方红环（H 0–8 / 172–180）、我方蓝环（H 98–128），S≥150、V≥90；
   面积/填充率/圆度/长宽比过滤；距离变换找内切圆心拆粘连。
3. **`ring` 后端（真实客户端）**：见下方"为什么换后端"。
4. **跟踪**：同队、距离门限内贪心最近邻关联，带速度预测与位置平滑；丢帧保留 12 帧，避免遮挡后 ID 全变。
5. **坐标换算**：`norm = (x/roi_w, y/roi_h)` → `world_x = norm_x·15000`，`world_y = (1-norm_y)·15000`
   （小地图 y 向下、世界坐标 y 向上）。

### 为什么真实录像要换后端

| 版本 | 做法 | 问题 |
|---|---|---|
| v1 | 队色掩膜做"环状核卷积"，平均覆盖率过阈值即为图标 | 真图标只有 1/6 进得了候选池；弧形河流、文字、圆形地形都能刷到高覆盖率 |
| v2 | **霍夫圆生成候选（与颜色无关）+ 逐候选队色验证** | 真图标 5/6 进候选池 |

v2 的验证分三道闸，缺一不可：

- **8 扇区闭合**：环带按 45° 切成 8 段分别算队色覆盖率，要求 ≥6 段闭合。弧形河流、盾形塔徽章、
  文字都过不了这一关（平均覆盖率能过，扇区完整性过不了）。
- **±18% 半径容差**：霍夫给出的半径常有 ±2px 误差，而真实描边只有 2~3px 厚，单一半径会把覆盖率
  算成 0；在 0.80~1.16 倍半径区间取最大值后，正样本覆盖率从 0.25 提到 0.88。
- **径向梯度一致性**：圆环边缘的梯度方向必须指向圆心，排除圆形色块的"假边界"。

实现上把 N 个候选 × 6 个半径 × 32 个角度的采样合并成一次 numpy 索引，30 个候选的验证总耗时 <1ms；
检测整体 3.5~4.2 ms/帧（308~368px 小地图）。

---

## 7. 输出文件

| 文件 | 内容 |
| --- | --- |
| `out/metrics.json` | 本次运行全部指标（含 accuracy、延迟分位数、ROI） |
| `out/predictions.json` | 逐帧检测结果（整帧坐标，`--save-pred`） |
| `out/tracks.csv` | 逐帧轨迹：`frame,track_id,team,roi_x,roi_y,norm_x,norm_y,world_x,world_y,hero` |
| `out/preview.mp4` | 带 HUD 的可视化视频 |
| `out/snap_*.png` | 预览截图 |

`tracks.csv` 是第二阶段的输入：谁在什么时候往哪走、几人抱团、谁消失了多久。

阶段二额外产出（`python main.py events`）：

| 文件 | 内容 |
| --- | --- |
| `out/events/*_events.csv` | 34 列结构化事件（出现/移动/消失 + 位置 + 置信度 + 冷却标记） |
| `out/events/*_events.json` | 完整指标、自检结果、事件明细 |
| `out/events/*_timeline.png` | slot 时间线图 |
| `out/events/*_snaps/` | 事件触发帧截图 |

阶段三额外产出（`python main.py hints`）：

| 文件 | 内容 |
| --- | --- |
| `out/hints/<片名>/hints_report.json` | 准入统计、提示明细、合规声明、证据索引 |
| `out/hints/<片名>/evidence/hintXX_desktop.png` | 实际运行截图（回放窗口 + 置顶提示窗） |
| `out/hints/<片名>/evidence/hintXX_window.png` | 真实悬浮窗 PrintWindow 截图 |
| `out/hints/<片名>/evidence/hintXX_frame.png` | 触发帧 + 卡片合成复核图 |
| `out/hints/<片名>/evidence/hintXX_minimap_review.png` | 最后可见位置红圈放大核对图 |

---

## 8. 目录结构

```
lol-minimap-coach/
├─ main.py                 CLI: gen-test / run / calibrate / doctor / selftest / accept / events / hints / test-hints
├─ lolcoach/
│  ├─ capture.py           视频读取、ROI 四边直线定位与裁剪
│  ├─ detector.py          color / ring / bg / yolo 检测后端
│  ├─ bghero.py / bgdet.py / herofeat.py   【bg 后端】静态背景差分 + 线性判别器（帧级 P/R 96.8%）
│  ├─ accept.py            真实录像验收：稳定性/分布/轨迹/失败帧/多分辨率/人工复核评分
│  ├─ static_filter.py     可选：静态装饰抑制（默认关闭，收益有限，见验收报告）
│  ├─ events.py            【阶段二】事件引擎：slot 状态机 / 事件生成 / 静态清理 / CSV
│  ├─ events_runner.py     【阶段二】离线回放：串起 detector→tracker→engine（含只读钩子）
│  ├─ hints.py             【阶段三】提示策略：保守准入门 + 文案模型（坐标不出文本）
│  ├─ overlay.py           【阶段三】Win32 悬浮窗（ctypes 零依赖）/ 卡片渲染 / 只读截屏
│  ├─ compliance.py        【阶段三】实时对局三重合规闸门
│  ├─ hints_runner.py      【阶段三】离线/实时提示管线 + 证据图生成
│  ├─ tracker.py           质心跟踪 + 稳定 ID
│  ├─ hero_id.py           可选：图标模板匹配出英雄名
│  ├─ metrics.py           延迟统计 + 与 GT 对齐评估
│  ├─ visualize.py         HUD 合成与预览
│  ├─ pipeline.py          端到端主循环
│  └─ config.py            默认阈值（JSON 可覆盖）
├─ tools/
│  ├─ make_synthetic.py    合成测试录像 + 逐帧标注
│  ├─ selftest.py          端到端回归
│  ├─ make_clip.py         从长录像顺序解码切片（无 ffmpeg）
│  ├─ label_helper.py      把候选裁成放大联系表，人工判定真假（造真值用）
│  ├─ make_fp_figure.py    生成误报/漏报类型图
│  ├─ test_events.py       【阶段二】事件引擎独立单测（20 用例，不依赖视频）
│  ├─ event_review.py      【阶段二】事件帧复核联系表（人工抽检用）
│  ├─ test_hints.py        【阶段三】提示层独立单测（49 用例，不依赖视频）
│  └─ hints_acceptance.py  【阶段三】ring vs bg 消失事件对比（只读事件 JSON）
├─ config/example.json     配置示例
├─ templates/              可选英雄模板（命名规则见其 README）
├─ data/                   合成测试录像与标注
│  └─ real/                真实录像片段 + 人工标注 labels_*.json
├─ out/accept/             阶段一真实验收报告与失败案例
├─ out/events/             阶段二事件 CSV / 时间线 / 事件截图
├─ out/hints/              阶段三提示报告 / 证据截图
└─ docs/
   ├─ real_acceptance.md     阶段一验收报告（指标 / 失败类型 / 问题清单）
   ├─ dev_report.md          阶段一开发报告（代码改动 / 算法决策 / 踩坑记录）
   ├─ events_acceptance.md   阶段二验收报告（事件引擎指标 / 抽检 / 问题清单）
   ├─ events_dev_report.md   阶段二开发报告（slot 状态机 / 踩坑 / 参数表）
   ├─ hints_acceptance.md    阶段三测试结果（BG 对比 / 准入漏斗 / 合规 / 证据索引）
   ├─ hints_dev_report.md    阶段三开发报告（复用边界 / 设计决策 / 踩坑）
   ├─ evidence/              阶段三实际运行截图与核对图
   └─ fp_taxonomy.png      误报/漏报类型图
```

---

## 9. 已知限制（阶段一）

- **真实录像的图标识别未达标**：精确率 0.50~0.62、召回 0.47~0.78。瓶颈是"英雄图标 vs 地图装饰"
  的语义区分，纯外观规则解决不了，详见 `docs/real_acceptance.md`。
- **白色/浅金描边的英雄判不了队**：这类图标没有队色，只能靠环形区域色相投票兜底。
- **只看得见“可见的敌人”**：战争迷雾里没有图标，就不输出；本阶段不做位置推测，也不读游戏内存。
- **重叠极限**：两个图标中心距 <1.5 倍直径时，NMS 会只保留一个（光学极限）。
- **不是英雄分类器**：默认只分敌我。要英雄名，放模板（`templates/`）或等第二阶段上小分类模型。
- **小地图尺寸直接决定精度**：建议游戏内把小地图调到最大，并避免二次压缩的录像源。
- **720p 以下退化明显**：小地图只剩 ~205px 时图标 r≈7px，已低于可靠识别下限。
- **UI 缩放/分辨率**：`auto` 模式可跟随（实测 720p~1440p 定位 100%），但换分辨率后检出数会有
  ±1~2.5 的波动。

---

## 10. 定位与下一步

**项目当前定位：纯视觉小地图文字提示工具**（不再开发完整 AI 教练）。
提示质量 = 检测质量 × 事件质量 × 准入策略。阶段一~三把检测与提示链路跑通了；
阶段四证明"能连续跑、能按时关窗"，同时暴露出事件质量不达标；**阶段五把测量工具
修好之后，真实数字是 8.0%（原始事件）/ 8.5%（展示提示）**——仍然不达标，
但成因已经换了：

1. **主要矛盾是短时丢检，不是事件逻辑**：39% 的误报是 700ms 内图标就回到原位，
   另有 47.5% 的"空地"其实是 18–36px 的位置偏差。独立 ring 后端在同一帧能看到
   图标，BG 后端看不到——所以下一步应先修后端灵敏度/静态抑制，而不是调事件阈值。
2. **准入层需要按误报成因重设**：现有七道门（置信度/可见帧/移动证据）拦的是
   "弱证据"，而误报主体是"强证据但短时丢检"，维度错配，展示口径没比原始口径更准。
3. **补素材（最高价值）**：需要召唤师峡谷人机录像——有迷雾才有真实"消失"语义，
   也是唯一能同时评精确率与召回率的环境。验收通道已就绪，素材一到即可跑。
4. **再做事件阈值**：等丢检率降下来再谈 700ms→1500ms 的迟滞判定，否则只是把
   误报换成漏报。
5. **不做**：语音播报、LLM 话术、英雄知识库、任何形式的游戏控制——按需求边界永久排除。
5. **准入调参界面**：把 `config.hints.policy` 的 7 个闸门做成运行时热调。
6. **不做**：语音播报、LLM 话术、英雄知识库、任何形式的游戏控制——按需求边界永久排除。
