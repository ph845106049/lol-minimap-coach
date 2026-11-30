# 第二阶段 · 小地图事件引擎 —— 开发报告

> 范围：在既有 detector / tracker 之上增加事件层，产出 `events.csv`
> 约束：不重写第一阶段识别算法、不接入游戏、不做语音/LLM
> 配套文档：[`events_acceptance.md`](./events_acceptance.md)（验收结果）

---

## 1. 架构：在 tracker 之上加一层 slot

```
视频帧 → ROI 定位 → 裁剪 → detector（第一阶段，未改动） → tracker（未改动）
                                                                ↓
                                              ┌─────────────────────────────┐
                                              │  EventEngine（本阶段新增）    │
                                              │  track ──关联──► slot        │
                                              │  slot 状态机 → 事件          │
                                              └─────────────────────────────┘
                                                                ↓
                                                    events.csv / timeline.png
```

### 为什么不能直接用 tracker 的轨迹

`CentroidTracker.max_age = 12`（0.4 s @30fps）——漏检超过 12 帧就删轨迹，下次
出现分配**新的 tid**。如果直接按 tid 分段，一次 0.5 秒的遮挡会变成「消失 + 出现」
两个事件，这正是要过滤的重复事件。

所以加了 slot 层：一个 slot 是一个「英雄存在段」，可以吞掉多个 tid。

```
tid#1 ──┐
tid#7 ──┼──► slot 3（同一英雄，跨 3 次短暂丢失）
tid#12 ─┘
```

slot 的生命周期：

```
pending ──攒够证据──► active ──gap 超阈──► lost ──重连──► active
   │                    │                  │
   └─没攒够就没了─► 丢弃   └──► 发 appear    └──► 发 vanish
```

---

## 2. 关键设计决策

### 2.1 位置字段只写一次

`Slot.x/y` 的唯一写入点是 `_on_visible()`（本帧检测到才写）。`_on_vanish()`
只读不写。

```python
def _on_vanish(self, s, frame_idx, note=""):
    s.state = "lost"            # 只改状态
    ev = self._make(VANISH, s, frame_idx, note=note)   # 位置取 s.x/s.y（最后可见值）
```

配合 `pos_basis` 字段恒为 `"last_seen"`，构成**机器可校验**的迷雾合规承诺。
单测里专门有一条断言：快速右移后消失，vanish 的 x 必须等于最后可见坐标，
且显式排除外推值。

### 2.2 用「入场上限」而不是「单帧过滤」

v1 想法是"过滤掉孤立的单帧检测"。但误报往往连续出现 3~4 帧（静态装饰被反复
检出），单帧过滤没用。

改成**双门槛**：`appear_min_visible_frames=5` 且 `appear_min_duration_ms=300`。
pending 期间没攒够就丢掉，且不产生任何事件（连 vanish 都不发，因为它从未"出现"）。

### 2.3 判静态要用 MAD，不能用包络

第一版用「位置包络 max-min ≤ 7.7px」判静态装饰，实测 66 个 slot 只抓到 2 个。

原因是：`tracker` 偶尔会把两个不同目标串进同一个 slot，一次离群就足以把包络
撑到 30px 以上。看到的是"这个 slot 跨度 34px，肯定在动"，实际上它 99% 的帧都
钉在同一个像素上。

改用**到中位位置的中位距离（MAD 的二维版）**：

```python
def dispersion(self):
    mx = statistics.median([p[0] for p in self.pts])
    my = statistics.median([p[1] for p in self.pts])
    return statistics.median([hypot(x - mx, y - my) for x, y in self.pts])
```

同一批数据：包络判据 2 个，MAD 判据 **9 个**。

最终两条判据并用：

| 寿命 | 判据 | 语义 |
|---|---|---|
| ≥ 2 s | `disp ≤ 2px` 或 `span ≤ 3.8px` | 长时间钉住 = 地图装饰 |
| < 2 s | `disp ≤ 1.5px` 且可见 ≥ 5 帧 | 一两秒内完全不动 = 装饰被连续误检 |

### 2.4 置信度公式推倒重来

第一版：

```
conf = 0.35*visible_ratio + 0.30*det + 0.20*team_stab + 0.15*motion
```

问题：**静态装饰的可见率恒为 1.0**（每帧都被检出），而真实英雄因进出视野
只有 0.5~0.7。这个公式给误报打了最高分，方向完全反了。

第二版：

```
disp = min(1, dispersion / 3px)           # 会动 = 才是英雄
conf = 0.35*det + 0.20*team_stab + 0.20*disp + 0.15*visible_ratio + 0.10*motion
```

可见率降到 0.15（只用来惩罚"大部分时间跟丢"），分散度升到 0.20。

### 2.5 冷却分两级

| 级别 | 目的 | 默认 |
|---|---|---|
| 同 slot 同类型 `cooldown_ms` | 同一个英雄不要连播 | move 1200ms / vanish 4000ms |
| 全局同队同类型 `burst_max` | 防止一段乱码导致事件风暴 | 2 秒窗口内最多 3 条 |

被冷却压掉的事件仍然构建出来（标 `suppressed=True`），只是不进事件流。
`--emit-suppressed` 可以把它们也写进 CSV 供分析。

---

## 3. 踩坑记录

| 坑 | 现象 | 根因与修法 |
|---|---|---|
| **`tid` 是每队独立编号** | 敌我同帧各有一个英雄时，友方 slot 被敌方占用，最终只出现 1 个 appear | `enemy#1` 和 `ally#1` 同时存在。引擎里**两处**按 tid 查找都漏了队伍校验：`_slot_for_track` 的直接匹配、`update` 的 `seen_tids` 去重。两处都补上 `(team, tid)` 复合键 |
| **默认值两处不一致** | 改了 `config.py` 的门槛，单测仍按旧值通过 | `events.py` 有自己的一份 `DEFAULTS`，`EventEngine` 在没有 `cfg["events"]` 时用它。已在两处加注释要求同步，并把单测改成显式的 `TEST_CFG`，避免默认值一动就要改十几个用例的帧数 |
| **时间线图中文乱码** | 标题和图例全变成 `????` | `cv2.putText` 不支持中文。项目没有 PIL（也不该为一个图引入），改为全英文标签；区域名用 `ZONE_EN` 映射成 TOP/MID/BOT |
| **时间线图 X 轴全挤在右边** | 用 `--start 60` 时事件全挤在右侧 1/5 | `t_ms` 是绝对时间（60000~80000），而图按 `[0, total_ms]` 画。改成按事件实际时间范围取轴 |
| **复核工具把聊天框当小地图** | 某格截图显示的是韩文聊天记录 | 复核脚本用 `resolve_roi` 逐帧独立定位，没有 locator 的 IoU 平滑保护。改成和 runner 一致：seek 到目标帧前 30 帧，用 `ROILocator` 连续跑过去 |
| **事件密度 336 → 246 条/分钟** | 语音模块接上去会刷屏 | 不是一次修好的：入场门槛（3→5 帧）、MAD 静态清理、短命不动清理，三步叠加 |
| **CSV 写 move 字段报 KeyError** | `KeyError: 'from_x'` | `_make()` 只给 move 事件加了 `from_x` 等键，非 move 事件缺键。改为所有事件预置空字符串，保证列数恒定 |
| **`_conf` 在 appear 时算不准** | 事件置信度普遍偏低 | appear 发生在第 5 帧，此时 `pts` 只有 5 个点，`dispersion` 接近 0。这是合理行为（刚出现本就不可信），未改 |

---

## 4. 对第一阶段的改动

**只有一处，纯增量**：`tracker.Track` 增加 `conf` 字段，保存最近一次命中时的
检测置信度，供事件置信度加权。

```python
conf: float = 0.0
...
tr.conf = float(getattr(d, "conf", 0.0) or 0.0)
```

不参与任何匹配计算，`to_dict()` 里多一个字段（向后兼容）。
`detector` 一行未动。

---

## 5. 参数表

`config.py` → `events` 段：

| 参数 | 默认 | 作用 |
|---|---|---|
| `appear_min_visible_frames` | 5 | 入场最少可见帧 |
| `appear_min_duration_ms` | 300 | 入场最短持续 |
| `vanish_gap_ms` | 700 | 连续不可见多久算消失（必须 > tracker.max_age 的时长） |
| `reacquire_gap_ms` | 3000 | 消失后多久内重新出现算同一英雄 |
| `reacquire_dist_ratio` | 0.10 | 重连距离门限 / 小地图短边 |
| `move_min_dist_ratio` | 0.055 | 移动事件位移阈值 / 短边 |
| `move_min_duration_ms` | 250 | 移动事件最短持续 |
| `conf_min` | 0.35 | 低于此值标记低置信 |
| `conf_drop_below` | 0.20 | 低于此值直接丢弃 |
| `static_slot_min_life_ms` | 2000 | 长命静态判定的寿命门槛 |
| `static_slot_max_disp_px` | 2.0 | 长命静态的 MAD 上限 |
| `short_static_max_disp_px` | 1.5 | 短命静态的 MAD 上限 |
| `cooldown_ms` | move 1200 / vanish 4000 | 同 slot 同类事件最小间隔 |
| `burst_window_ms` / `burst_max` | 2000 / 3 | 全局爆发抑制 |
| `emit_reappear` | False | 是否输出重连事件（默认关，属重复事件） |

调参有个硬约束：**`vanish_gap_ms` 必须明显大于 `tracker.max_age` 对应的时长**
（12 帧 ≈ 400ms）。否则会把"短暂识别丢失"直接判成消失，整条重连机制就失效了。

---

## 6. 文件清单

```
lolcoach/events.py             事件引擎（slot 状态机 / 事件生成 / 静态清理 / CSV 写出）
lolcoach/events_runner.py      离线回放（串起 detector→tracker→engine，出图出表）
lolcoach/tracker.py            +conf 字段（唯一对第一阶段的改动）
lolcoach/config.py             +events 配置段
main.py                        +events 子命令
tools/test_events.py           独立单测（20 用例，不依赖视频）
tools/event_review.py          事件帧复核联系表（人工抽检用）
out/events/*_events.csv        结构化事件输出
out/events/*_events.json       完整指标 + 自检 + 事件明细
out/events/*_timeline.png      slot 时间线图
out/events/*_snaps/            事件触发帧截图
docs/events_acceptance.md      验收报告
docs/events_dev_report.md      本文件
```

---

## 7. 本轮实测的有效/无效

**有效**：
- slot 层重连机制（`appear_per_slot = 1.00`，20~34 次重连都被正确合并）
- MAD 静态判定（9 个 vs 包络判据的 2 个）
- 入场双门槛（pending 阶段丢弃 15~34 个假目标，零事件成本）
- 事件引擎开销 0.09~0.18 ms/帧

**无效 / 暂时放弃**：
- 单帧孤立检测过滤：误报往往连续 3~4 帧，单帧过滤抓不住
- 位置包络判静态：被 ID 串联的离群点撑爆
- 提高 `conf_drop_below` 过滤：误报的置信度并不低（因为可见率高），这条阈值形同虚设
- 静态位置抑制（第一阶段的 `static_filter.py`）：实测只滤 3~15%，已确认无效
