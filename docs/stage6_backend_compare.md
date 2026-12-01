# 阶段六·最终核心算法优化：三后端对比与方案选择

## 1. 背景与目标

结束阶段五后，进入最终核心算法优化。目标：
1. 把双后端融合检测器（`FusionDetector`）接入离线回放与文字浮层管线；
2. 修复重复检测与队色冲突；
3. 用**真实召唤师峡谷录像**对比 Ring / BG / Fusion 三种方案；
4. 验证消失提示的精确率、召回率与延迟；
5. 选择实际效果最好的方案，首版可用后封版。

约束：不新增功能、不重构架构、不重复压力测试、不扩展审计工具；保留现有文字浮层。

## 2. 素材

`C:\Users\Administrator\Downloads\sr_normal_02.mp4` —— 1280×720 @ 30fps，
6500 帧 ≈ 216 秒，全程对局画面（小地图区域 std 稳定 46–50，无 BP/结算切换）。
小地图位于右下角，ROI 自动定位器稳定识别（1121×562，约 152×152，score=1.00）。

## 3. 接入与缺陷修复（已完成）

### 3.1 FusionDetector 接入
- `main.py` 5 处 `--backend` choices 补齐 `fusion`（此前无法从 CLI 传入）。
- 三条管线（`replay` 连续回放 / `hints` 离线 / `live` 实时）统一走 `build_detector`，
  无需改动管线本体。

### 3.2 重复检测与队色冲突修复
`FusionDetector._final_nms` 重写，解决三个问题：

1. **重复检测**：ring 与 bg（或同一后端）对同一英雄报出中心略偏的多个检测。
2. **队色冲突**：同一位置 ring 判 enemy、bg 判 ally，双队重复上报。
3. **unknown 队别归一**：bg 对描边色相不明显的英雄返回 `unknown`，不能作为
   第三个阵营参与下游，否则同一英雄以 enemy + unknown 双身份出现。

修复要点：门限用「实际图标半径」`min(r_i,r_j)` 尺度（与 `bghero._dedup` 的
`dedup_k=1.6` 对齐）；排序按「队别确定性（enemy/ally 优先于 unknown）」再按
置信度降序。真实素材实测：600 帧 dedup 330 次，距离 <8px 的队别冲突/同队重复
**从 15/113 降到 0/0**。

### 3.3 回归测试
`test_fusion.py` 26/26（新增 unknown 让位、同队重复去重用例）。
`test_audit` 89/89、`test_events` 20/20、`test_hints` 49/49、`test_replay` 39/39 全绿。

## 4. 三后端对比（真实峡谷录像，10–120s / 3301 帧）

消失事件自动审计（`audit_vanish_v2.py`，按「消失前后完整时序」判定，
非单帧目测）：

| 后端 | enemy vanish | TP | fp_empty | fp_short | shown 精确率 | 检测延迟(mean/p95) |
|---|---|---|---|---|---|---|
| **ring** | 16 | 5 | 5 | 6 | **33.3%**（2/6） | **1.79 / 2.12 ms** |
| bg | 74 | 1 | 68 | 5 | 3.1%（1/32） | 6.33 / 11.06 ms |
| fusion | 61 | 2 | 52 | 7 | 3.6%（1/28） | 8.01 / 12.87 ms |

原始（raw）精确率：ring 31.2%、bg 1.4%、fusion 3.3%。

## 5. 结论

### 5.1 方案选择：ring 是实际效果最好的方案
- **精确率**：ring 33.3% ≫ fusion 3.6% ≈ bg 3.1%。
- **延迟**：ring 1.79ms 最低，bg/fusion 有 80ms+ 尖峰（背景重建）。
- **召回**：ring 的 vanish 事件最少（16），但 TP 最多（5），误报最少。

### 5.2 关键发现：fp_empty 是精确率的真正杀手
bg 与 fusion 的精确率崩溃，主因是 `fp_empty`（消失起点位置根本没有敌方图标，
present_frames=0），占 bg 误报的 68/73、fusion 的 52/59。这是 **bg 的队别判定
（`ring_team`）在峡谷录像上大量把 ally/unknown/地形判成 enemy** 所致。

ring 虽然也有 fp_empty（5/16），但比例远低于 bg/fusion，且 ring 不依赖背景
差分，对「此刻这一帧有没有图标」更敏感。

### 5.3 85% 精确率目标未达成（诚实结论）
三后端 shown 精确率均远低于 85%。根本原因：
- `fp_empty` 占误报 80% 以上，源于检测层队别/位置判定错误，**无法通过提示层
  门槛（min_confidence / min_visible_frames / vanish_gap_ms）过滤**；
- `fp_short`（图标 100–700ms 内复现的检测抖动）可通过 `vanish_gap_ms`
  700→1500ms 缓解，但只能救回少部分，治不了 fp_empty 这个主体。

在「不新增功能、不重构、不换检测模型」的约束下，85% 目标无法通过后端选择或
提示层调参达成；需要检测层（队别判定/位置回归）的进一步优化，属后续工作。

## 6. 封版状态

- FusionDetector 已实现并接入，缺陷（重复/队色冲突/unknown）已修复并回归通过。
- 实测择优结论：**生产后端保持 ring**（当前默认已是 ring；`main.py hints/replay`
  默认 `bg` 的建议在后续阶段切换，或保留 bg 但明确其队别判定的已知局限）。
- 本轮不新增功能、不重构架构、不重复稳定性测试。

## 7. 数据产物

- 审计汇总：`out/stage6/audit_sr/audit_summary.json`
- 逐事件审计：`out/stage6/audit_sr/{ring,bg,fusion}/audit.json`
- 复核联系表：`out/stage6/review_vanish_{ring,bg,fusion}.png`
- 三后端事件/提示报告：`out/stage6/sr_hints_{ring,bg,fusion}/`
