# 第九阶段 · 数据集完整性检查报告

检查时间：2026-12-01
检查基线：阶段八 commit e5e2cbe（stage9 分支）

## 一、结论摘要

| 项目 | 状态 | 说明 |
|---|---|---|
| tune 视频 sr_normal_02.mp4 | ✅ 存在 | 1280x720@30fps，6500 帧 / 216.7s，可正常解码 |
| eval 视频 clip_b.mp4 | ✅ 存在 | 1920x1080@30fps，2700 帧 / 90.0s，可正常解码 |
| compat 视频 clip_a.mp4 | ✅ 存在 | 1920x1080@30fps，2693 帧 / 89.77s，可正常解码 |
| tune 关键帧 | ✅ 存在 | 44 张（f0000~f6450，步长 150 帧），141~152px 的 ROI 裁剪图 |
| eval 关键帧 | ❌ 缺失 | data/regression/eval/ 仅 video/，无 frames/ |
| compat 关键帧 | ❌ 缺失 | data/regression/compat/ 仅 video/，无 frames/ |
| **人工消失事件 GT 标注** | ❌ **完全缺失** | tune/gt/ 与 eval/gt/ 为空目录，compat/gt/ 不存在 |
| 合成检测基线 | ✅ 存在 | runs/synth_*.json（仅验证算法基础能力，不代表真实对局） |

## 二、逐项检查明细

### 2.1 视频文件（真实存在、可解码）

```
sr_normal_02: opened=True first_frame=True shape=(720,1280,3) frames=6500 fps=30.0
clip_b:       opened=True first_frame=True shape=(1080,1920,3) frames=2700 fps=30.0
clip_a:       opened=True first_frame=True shape=(1080,1920,3) frames=2693 fps=30.0
```

三场均为不同对局：tune=训练/人机局，eval=排位局，compat=人机局。

### 2.2 关键帧（tune 有，eval/compat 无）

- `tune/frames/` 44 张 PNG（每 150 帧 ≈ 5s 一张），是阶段八已裁好的**小地图 ROI 区域**裁剪图（141~152px）。
- 注意：帧号与文件名的对应关系为 `f0000 = 第 0 帧`，`f6450 = 第 6450 帧`。
- eval/compat 尚无关键帧，本阶段标注工具会按需生成（标注工具直接读原始视频帧 + 实时 ROI 定位，不依赖预裁帧）。

### 2.3 人工 GT 标注（缺失，本阶段核心待补）

- `data/regression/tune/gt/` 存在但为空。
- `data/regression/eval/gt/` 存在但为空。
- `data/regression/compat/gt/` 不存在。

阶段八报告声称「tune/gt/ 独立消失事件标注（红色像素存在性判据）」，但实际目录为空 ——
阶段八使用的「红色像素存在性判据」是**脚本即时计算**的近似判据，并未落盘成结构化 GT 文件。
本阶段须用**人工标注工具**产出真正的、可追溯的消失事件 GT。

### 2.4 历史遗留标注（不可直接复用）

`data/real/` 下存在 `labels_a.json` / `labels_b.json` / `lab_a.json` 等文件，
这些是阶段六/七遗留的**英雄检测清点**标注（每帧「gt/ok/bad/missed」），
标注对象是「某帧某位置是否有英雄」，**不是**「某英雄何时真正消失」的消失事件标注，
语义不同，不能直接作为消失事件 GT 使用。

## 三、结论

数据集视频部分完整可用，但**人工消失事件 GT 完全缺失**。
第九阶段的首要工作是通过独立标注工具补齐 GT（tune 用于调优分析，eval 用于独立验收），
并在运行算法之前固定标注规则与事件匹配规则。
