# 第九阶段 · GT 数据格式与标注规范

版本：1.0（2026-12-01）
适用：data/regression/{tune,eval,compat}/gt/

## 一、目的与红线

建立「长期可复用、可信」的消失事件 GT 数据集。以下为不可违背的红线：

1. **GT 与算法输出严格隔离**：GT 由独立视觉手段（人工目视 / AI 独立视觉预标注）产生，
   禁止使用 Ring/BG/Fusion 检测器、Tracker、EventEngine 的输出作为 GT。
2. **固定口径**：标注规则与事件匹配规则在运行算法前定稿，一次定稿后**不得**因算法
   预测结果而修改 GT。
3. **不确定即 unknown**：无法可靠判断的样本标记 `unknown`，单独统计，不得强行算对或算错。
4. **AI 预标注 ≠ 人工标注**：AI 自动预标注与人工确认结果分开存储、分开统计。
   未经人工确认的 GT 不得称为「人工真实标注」。

## 二、目录与文件约定

```
data/regression/<role>/gt/
├── vanish_gt.json          # 消失事件 GT（人工确认版，权威）
├── ai_pretag.json          # AI 独立预标注草稿（未确认，仅参考）
├── review_list.json        # 疑难样本 + 随机抽样复核清单
└── evidence/               # 证据截图
    ├── ev<event_id>_last_seen_f<frame>.png
    ├── ev<event_id>_vanish_f<frame>.png
    └── ev<event_id>_before_f<frame>.png
```

- `role ∈ {tune, eval, compat}`。
- tune 用于调优分析；eval 完全独立，仅在最终验收时使用一次；compat 用于兼容回归。

## 三、GT JSON Schema（vanish_gt.json）

```json
{
  "schema_version": "1.0",
  "meta": {
    "source": "data/regression/eval/video/clip_b.mp4",
    "source_name": "clip_b.mp4",
    "role": "eval",
    "fps": 30.0,
    "width": 1920,
    "height": 1080,
    "roi": {"x": 1605, "y": 763, "w": 308, "h": 308},
    "annotator": "human",            // human | ai_pretag
    "annotated_at": "2026-12-01T18:00:00+08:00",
    "ruleset": "1.0"
  },
  "vanish_events": [
    {
      "event_id": 1,
      "team": "enemy",                 // 只标注敌方（提示层 enemy_only）
      "last_seen_frame": 1234,         // 英雄头像最后能清晰辨认的帧
      "last_seen_t_ms": 41133,
      "vanish_frame": 1240,            // 确定已消失（离开视野/进迷雾）的帧
      "vanish_t_ms": 41333,
      "x_norm": 0.62,                  // 最后可见位置（归一化 0~1，相对 ROI）
      "y_norm": 0.41,
      "dropped_frames": [1237],        // 短时丢检帧（可选）
      "classification": "true_vanish", // true_vanish | short_dropout | unknown
      "confidence": 0.9,               // 人工确认置信度
      "uncertain": false,              // true 时 classification 应为 unknown
      "note": "下路敌方打野进草消失",
      "evidence": ["evidence/ev001_last_seen_f1234.png"]
    }
  ],
  "disturbances": [                    // 野怪/地形等干扰（独立记录）
    {
      "disturbance_id": 1,
      "frame": 2000,
      "t_ms": 66666,
      "kind": "jungle_or_terrain",
      "x_norm": 0.30,
      "y_norm": 0.70,
      "note": "红buff 野怪，固定不动"
    }
  ]
}
```

### 字段说明

| 字段 | 必填 | 说明 |
|---|---|---|
| event_id | 是 | 事件唯一编号 |
| team | 是 | 固定 `enemy`（提示层只报敌方） |
| last_seen_frame | 是 | 最后可见帧（英雄头像最后可辨认的帧） |
| vanish_frame | 是 | 真正消失帧（确定离开/进迷雾） |
| x_norm / y_norm | 是 | 最后可见位置，归一化到 ROI（0~1） |
| dropped_frames | 否 | 短时丢检帧列表 |
| classification | 是 | `true_vanish` 真消失 / `short_dropout` 短时丢检后重现 / `unknown` 无法判断 |
| confidence | 是 | 0~1 标注置信度 |
| uncertain | 是 | 是否不确定（true ⇒ classification 必须为 unknown） |
| evidence | 是 | 证据截图路径（至少 last_seen + vanish 两张） |

## 四、标注规则（固定口径）

### 4.1 什么是「敌方英雄消失」

敌方英雄头像在**此前可见**（连续 ≥8 帧且持续 ≥800ms，与提示层 min_visible_frames/
min_duration_ms 语义一致），随后**从画面上不可见**，且这种不可见**持续足够久**
（≥ vanish_gap，与 events.vanish_gap_ms=2000 对应，即 ≥60 帧 @30fps），判定为一次
「真正消失」。

### 4.2 分类判定

| classification | 判据 |
|---|---|
| true_vanish | 英雄头像可见段之后持续不可见 ≥ vanish_gap，且非片尾/画面切换导致 |
| short_dropout | 英雄短暂不可见（< vanish_gap）后在同一位置附近重现 |
| unknown | 无法可靠区分「英雄」与「小兵/野怪/塔」，或图标太小/被遮挡无法辨认 |

### 4.3 干扰结构（disturbances）

野怪（红buff 等）、防御塔（盾形带数字）、小兵群、地形装饰等红色结构，
即使视觉上与英雄相似，也**不是**英雄消失事件，记入 disturbances 而非 vanish_events。

### 4.4 排除项

- 片尾（录像结束）导致的不可见：不是英雄消失。
- 画面切换（加载/结算/商店）导致的不可见：不是英雄消失。
- 英雄仍在小地图但图标被短暂遮挡：属于 short_dropout，不是 true_vanish。

## 五、事件匹配规则（固定口径）

评测时，算法产出的 vanish 事件与 GT 的 vanish_event 做匹配：

1. **时间匹配**：算法事件 `last_seen_t_ms` 与 GT `last_seen_t_ms` 的绝对差 ≤ 1500ms；
2. **位置匹配**：算法事件 `(x_norm, y_norm)` 与 GT 的欧氏距离 ≤ 0.08（归一化）。
3. 同时满足 1 与 2 记 TP；GT 未被任何算法事件匹配记 FN；算法事件未匹配任何 GT 记 FP。
4. **unknown 样本**：GT 中 classification=unknown 的事件，不进入 TP/FP/FN 统计，
   单独计数报告。
5. **一对多 / 多对一**：用贪心最近邻（先按时间差排序），每个 GT 至多匹配一个算法事件。

## 六、AI 预标注与人工确认的分开统计

- `ai_pretag.json`：AI 独立视觉预标注草稿，`annotator="ai_pretag"`。
- `vanish_gt.json`：人工确认后的权威 GT，`annotator="human"`。
- 评测报告必须**分别**给出：
  - 基于 AI 预标注的指标（标注为「AI 预标注口径」）；
  - 基于人工确认 GT 的指标（标注为「人工 GT 口径」）。
- 两者不得混为一谈；最终验收以人工 GT 口径为准。

## 七、已知困难（如实记录）

- tune（sr_normal_02，720p/152px ROI）英雄图标 9~13px，红色干扰结构密集，
  目视辨认困难，标注可靠性低。
- eval（clip_b，1080p/308px ROI）图标 12~17px，视觉模型目视可辨认英雄头像，
  是可信 GT 的主要来源。
- 纯像素级判据（红色 + 移动性）无法区分英雄与小兵（都会移动），已实证不可行
  （见 docs/stage9_pretag_feasibility.md）。
