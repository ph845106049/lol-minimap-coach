# 第四阶段开发报告：连续回放、对局闸门与稳定性

> 目标：让文字提示真正跟着视频时间轴出现与消失，把非对局画面挡在事件链路之外，
> 并在同一条链路上连续跑满 30 分钟拿出资源与稳定性证据。
> 全程仍然只吃像素：不读内存、不注入、不模拟键鼠、不调付费 API、不新增语音/LLM/英雄知识库。

---

## 1. 本阶段改动清单

| 文件 | 类型 | 作用 |
| --- | --- | --- |
| `lolcoach/hints_runner.py` | 改 | 修实时模式漏调 `poll()`；新增 `run_replay_hints()` 完整录像连续回放 |
| `lolcoach/overlay.py` | 改 | 悬浮窗加 `show_count / expire_count / shown_at / hidden_at` 统计 |
| `lolcoach/gamephase.py` | 新增 | `GamePhaseGate`：非对局画面闸门（双状态机 + 迟滞） |
| `lolcoach/sysmon.py` | 新增 | `ProcessMeter` + `ResourceMonitor`：CPU / RSS / GPU 采样 |
| `lolcoach/hints.py` | 改 | 修 `HintPolicy` 跨轮回放时的冷却时间轴回退 bug；加 `reset_stream()` |
| `lolcoach/events_runner.py` | 改 | 接入闸门；退出对局时 `flush` 让 slot 以 `video_end` 收尾 |
| `lolcoach/config.py` | 改 | 新增 `phase_gate` 配置块（10 项） |
| `main.py` | 改 | 新增 `replay` / `test-replay` 子命令；`events`/`hints` 加 `--no-phase-gate` |
| `tools/test_replay.py` | 新增 | 20 个用例（闸门形态 + 过期机制 + 回放节拍） |
| `tools/audit_vanish*.py` / `recall_probe.py` / `verdict_sheet.py` | 新增 | 消失事件的自动审计、召回探针、人工判读表 |
| `tools/plot_resources.py` / `plot_verdicts.py` | 新增 | 资源曲线、误报构成图（OpenCV 绘制，零额外依赖） |

---

## 2. 缺陷一：悬浮窗提示不按时关闭

**现象**：提示卡片 `show()` 之后一直挂着，`duration_ms` 形同虚设。

**根因**：`FloatingHintWindow` 的过期是**惰性**的——`show()` 只写入 `expires_at`，
真正把窗口 `HideWindow` 的是 `poll()`。实时循环只 `show()` 不 `poll()`，
过期判断永远不会被触发。

**修复**：

```python
# hints_runner.py，逐帧必经
win.poll()   # 每帧必 poll：泵消息 + 到期隐藏，否则提示永不关闭
```

回放路径同理，并在每帧做过期审计（可见但已超 `expires_at + 0.25s` 记为违规）：

```python
if win is not None:
    was_visible = win.visible
    win.poll()
    if was_visible and win.visible and time.monotonic() > win.expires_at + 0.25:
        expiry_violations += 1
```

**验收证据**：32.6 分钟长跑中 `show_count=1272`、`expire_count=47`、
`expiry_violations=0`；`tools/test_replay.py` 里保留了一条回归用例，
先断言「不 poll 时窗口保持可见」（复现原 bug），再断言「补一次 poll 立即关闭」。

---

## 3. 缺陷二：回放不按时间轴走

**现象**：把检测跑满全片再逐条打印事件，提示与画面不同步。

**实现**：`run_replay_hints()` 逐帧 `read → detect → engine → policy → show`，
用「本轮回放起点」做时间基准，避免 `t_ms` 与 wall clock 累积漂移：

```python
vt = (idx - idx_pass0) / max(1e-6, fps)
target = t_pass0 + vt / speed
if target - time.perf_counter() > 0:
    while time.perf_counter() < target:
        if win is not None:
            win.poll()                      # 等待期间也要泵消息
        time.sleep(min(0.004, max(0.0005, target - time.perf_counter())))
```

片尾按 `--repeat` 循环重放，每轮重建 tracker/engine 并 `gate.reset_content()` /
`policy.reset_stream()`，否则上一轮的 slot 与冷却会污染下一轮。

**顺带修掉的真 bug**：`HintPolicy` 用 `t_ms - last_emit` 判冷却。循环重放时
`t_ms` 归零，差值为负 → 所有提示被 `filtered_cooldown` 吞掉。第一版 30 分钟
长跑就暴露了这个：300 条提示全挤在首轮 514 秒内。修复后 3 轮循环展示 336 条。

```python
if last is not None and t_ms < last:        # 时间轴回退 = 换了一轮
    self._last_emit_ms.pop(sid, None)
    self._last_move.pop(sid, None)
    last = None
```

---

## 4. 缺陷三：非对局画面被当成小地图

**现象**：选人、加载、结算界面上，ROI 定位器会锁到某个「像小地图的方块」，
于是满屏假事件。

**做法**：不猜语义，只用三条可测的物理量做闸门（`GamePhaseGate`）：

| 判据 | 观测值 | 结论 |
| --- | --- | --- |
| ROI 尺寸稳定性 | 对局 368px 恒定；选人 167~524px 剧烈跳变 | 尺寸标准差 > 8px 判出局 |
| 逐帧 RMS motion 中位数 | 对局 0.29~0.36；大厅/选人 0.00~0.08；加载 0.00 | 中位数 < 0.12 判出局 |
| 定位置信 / 是否 fallback | 非 fallback 且 score ≥ 0.85 | 否则判出局 |

双状态机 + 迟滞：连续 30 帧（1s）满足才进对局，连续 90 帧（3s）不满足才退出，
避免单帧抖动误判，也避免对局内短暂静止被踢出。

**实测（`raw_seg`，790 秒完整流程：选人 → 加载 → 对局）**：

| 录像 | 总帧 | 通过 | 通过率 | fallback | motion | size_unstable | 进/出 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| raw_seg | 23694 | 2454 | **10.4%** | 9900 | 11006 | 334 | 2 / 1 |
| clip_a | 2693 | 2226 | 82.7% | 315 | 152 | 0 | 1 / 0 |
| clip_b | 2700 | 2700 | 100% | 0 | 0 | 0 | 1 / 0 |
| raw_b | 5141 | 5066 | 98.5% | 0 | 35 | 40 | 1 / 0 |

`raw_seg` 只有 10.4% 的帧被放行，且 `entered=2 / exited=1` 正好对应
「选人 → 对局」这一次真实切换；两段纯对局素材则接近 100% 放行。
这就是「非对局画面被误识别」这一条的直接证据。

---

## 5. 新增：连续回放与资源监控

`main.py replay` 参数：

```
--source / --backend / --speed / --repeat / --min-seconds
--no-window / --no-display / --evidence-every / --monitor-interval
--overlay-x/y/width/opacity/font-size/duration-ms
```

`sysmon.ProcessMeter` 用 `ctypes` 调 `GetProcessTimes` + `GetProcessMemoryInfo`
取 CPU 时间与 RSS（注意必须显式声明 `restype/argtypes`，否则 64 位伪句柄被截断成
`int` 会报 `WinError 6`）；GPU 用 `nvidia-smi --query-gpu` + `--query-compute-apps`
取设备利用率与本进程显存。采样线程每 5 秒落一行 JSONL。

---

## 6. 测试

| 套件 | 结果 |
| --- | --- |
| `main.py selftest` | PASS（召回 0.879 / 精确 0.933 / 队伍 1.000 / 定位 1.18px） |
| `main.py test-events` | 20 / 20 |
| `main.py test-hints` | 49 / 49 |
| `tools/test_replay.py` | 20 / 20（含过期机制回归） |

闸门单测用合成帧覆盖四类形态：对局（高 motion + 稳定尺寸）、静止大厅
（零 motion）、尺寸跳变、fallback，验证迟滞进出与各 reject 计数。
