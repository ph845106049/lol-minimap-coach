"""配置加载与默认参数。

所有阈值都集中在这里，方便用 JSON 覆盖而不改代码。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict


DEFAULTS: Dict[str, Any] = {
    "roi": {
        # auto: 自动定位小地图面板；fixed: 使用 x/y/w/h
        "mode": "auto",
        "x": 0,
        "y": 0,
        "w": 0,
        "h": 0,
        "corners": ["br", "bl"],    # 小地图可在右下/左下（游戏内设置），两个都搜
        "locate_height": 540,       # 定位时缩放高度（越小越快，540 足够分辨 1px 边框）
        "search_min_ratio": 0.16,   # 候选边长下限（相对帧高）
        "search_max_ratio": 0.45,   # 候选边长上限
        "min_score": 0.45,          # 低于此分数认为定位失败，回退默认角落
        "fallback_ratio": 0.27,     # 回退尺寸（相对帧高）
        "fallback_margin": 8,       # 回退时距右下角边距（px）
        "relocate_every": 45,       # 自动定位的重定位间隔（帧）
        "relocate_min_iou": 0.55,   # 新框与此前框的 IoU 低于此值时不接受（防跳变）
    },
    "detector": {
        "backend": "ring",           # 真实客户端推荐：ring（阶段六实测精确率最高）| bg | color（合成素材）| yolo | fusion
        # bg 后端：开局自校准静态背景，差分找动态覆盖物，再用线性判别器剔除非英雄
        "bg": {
            "model": "models/bg_lr.json",
            "warmup_frames": 60,     # 采样多少帧取中位背景（每 sample_every 帧取一张）
            "sample_every": 2,
            "diff_thr": 42.0,
            "std_k": 2.2,            # 自适应阈值 = max(thr, std_k*时域标准差)，抑制河道/视野噪动
            "min_area": 110,
            "hough_k": 0.065,
            "r_typ_rel": 0.030,      # 英雄图标半径 / 小地图短边
            "score_min": 0.20,       # 判别器阈值：按候选级 5 折 CV 取 F1 最优点（R=0.956 / P=0.890）
            "nms": 1.35, "dedup_k": 1.6,   # 去重尺度：圆心距 < k*min(r_i,r_j) 判为同一图标
            "refine": True,          # 对“一坨遮罩里只有一个检出”的团块做局部补充提名（救重叠英雄）
            "template_memory": True, # 近期高置信英雄的局部模板记忆，补回短暂静止/遮挡
            "memory_seed": 0.72,     # 只有高置信直接检测才建立/刷新模板
            "memory_ncc": 0.50,      # 局部模板匹配阈值（头像动画会让 NCC 掉到 0.54 左右）
            "memory_ring": 0.10,     # 恢复位置必须有队色描边证据，避免在水面/装饰上误恢复
            "memory_conf_min": 0.55, # 恢复结果的输出置信度下限（错位恢复只有 0.2 上下）
            "static_scan": True,     # 在两端出生点角落补检「从校准起就没动过」的英雄
            "static_judge": 0.90,
            "static_ring": 0.60,
            "static_frames": 3,
            "static_conf": 0.62,
            "memory_max_miss": 90,   # 最多记忆多少帧，避免英雄离场后留下幽灵
            "persist_veto": True,   # 否决长期原地不动的低置信检测（被拆塔等地图状态变化）
            "persist_conf_max": 0.72,
            "persist_min": 80,
            "persist_window": 120,
            "birth_min": 12,         # 新生否决：低置信候选近N帧无检测历史则否决
            "snap": False,           # 圆心吸附实测反而降低判别准确率（吸附会引入新的假候选），默认关
            "temporal": True,        # 要求候选在上一帧的差分遮罩里也出现过
            "strong_min": 0.78,      # 上一帧没出现时，需要多高的分数才放行
            "slow_alpha": 0.035,     # 背景对安静像素的跟随速度
            "force_after": 300,      # 连续多少帧被判为目标后并入背景（吸收地图状态变化）
            "resid_thr": 0.0,        # 残差绝对值门槛；0=按校准基线自适应
            "age_thr_scale": 0.55,   # 老化判据用宽松阈值（吸收阈值附近的闪烁）
        },
        "sat_min": 150,
        "val_min": 90,
        "morph_close": 2,
        "morph_open": 1,
        "min_area_ratio": 0.0012,    # 图标面积 / ROI 面积
        "max_area_ratio": 0.0200,
        "min_fill": 0.28,            # 轮廓面积 / 外接框面积
        "min_circularity": 0.22,
        "max_aspect": 2.2,
        "min_r_ratio": 0.017,        # 最小内切半径 / ROI 短边（过滤菱形基地等假峰）
        "nms_ratio": 0.60,           # 跨队去重距离系数
        # 队色：BGR 用于绘制，hsv 用于分割（OpenCV 色相 0-180）
        "teams": {
            "enemy": {
                "enabled": True,
                "color": [60, 60, 255],
                "hsv": [[[0, 150, 90], [8, 255, 255]], [[172, 150, 90], [180, 255, 255]]],
            },
            "ally": {
                "enabled": True,
                "color": [255, 170, 70],
                "hsv": [[[98, 150, 90], [128, 255, 255]]],
            },
        },
        "ring": {
            # 真实客户端的队色与合成数据的纯色不同：红环偏暗、蓝环偏青，
            # 所以 ring 后端单独一套 HSV（S/V 下限更低），互不影响。
            "teams": {
                "enemy": {
                    "enabled": True,
                    "hsv": [[[0, 95, 55], [16, 255, 255]], [[158, 95, 55], [180, 255, 255]]],
                    "sat_min": 95, "val_min": 55,
                },
                "ally": {
                    "enabled": True,
                    "hsv": [[[82, 85, 50], [136, 255, 255]]],
                    "sat_min": 85, "val_min": 50,
                },
            },
            # 图标半径 / 小地图短边：实测 1080p 小地图 307px 时英雄半径 9-13px、
            # 374px 时 12-17px，因此取 0.024-0.062（旧值 0.030-0.080 会在
            # 大尺度上把地形/河流误当图标）
            "r_min_ratio": 0.024,
            "r_max_ratio": 0.062,
            "hough_k": 0.065,         # 霍夫累加器阈值 = k * 短边（跨分辨率自适应）
            "hough_dp": 1.2,
            "thickness_ratio": 0.26,  # 描边厚度 / 半径（真实图标 2-4px）
            "sector_num": 8,          # 环带分几个扇区
            "sector_min": 0.40,       # 单个扇区算“闭合”所需覆盖率
            "sector_need": 6,         # 至少多少个扇区闭合（排除弧形河流/盾形塔图标）
            "cover_min": 0.42,        # 8 个扇区覆盖率中位数下限
            "radial_min": 0.55,       # 径向梯度一致性下限（圆形描边）
            "radial_samples": 24,
            "rim_lo": 0.80,           # 环带采样半径容差（相对霍夫半径）
            "rim_hi": 1.16,
            "rim_steps": 6,
            "recenter_radius": 1.5,   # 质心重定位邻域半径（相对霍夫半径），修正霍夫圆心偏移
            "recenter_min_px": 6,     # 邻域内主导队色像素下限，低于此值不重定位
            "nms_dist_ratio": 0.95,   # 同图标去重（按较大半径归一）
        },
        # 双后端融合（阶段六）：逐帧 ring + bg 并集 + 一致性复核 + 加权去重。
        "fusion": {
            "merge_ratio": 1.15,       # 两后端对同一英雄的中心距 < merge_ratio*r_typ 判为同一枚
            "ring_only_conf": 0.60,    # ring 单独报（bg 未报）的最低置信度
            "bg_only_conf": 0.55,      # bg 单独报（ring 未报）的最低置信度
            "match_conf_floor": 0.55,  # 两后端都报时的最终置信度下限
            "team_mismatch_keep_stronger": True,  # 队别不一致时保留置信度更高方
            "final_nms_ratio": 1.6,    # 融合输出前去重/跨队冲突门限（相对较小图标半径 min(r_i,r_j)）
        },
        "yolo": {            "weights": "",           # 自定义 .pt 路径（需自行训练）
            "device": "auto",        # auto | cpu | 0
            "conf": 0.35,
            "imgsz": 320,
        },
        # 静态目标抑制：过滤“位置固定不变”的地图装饰（塔徽章/基地/野区花纹）。
        # 这类目标单帧外观与英雄图标一样是“圆形 + 队色描边”，只能靠时序区分。
        "static_filter": {
            # 实测收益有限（只去掉 3~15% 的检出，而误报主要是“位置会跳”的
            # 装饰花纹），默认关闭，留作可选手段 / 消融实验。
            "enabled": False,
            "cell": 16,             # 位置量化网格（px）
            "static_frames": 75,    # 连续多少帧位置不变判为静态（≈2.5 秒 @30fps）
            "jitter": 8.0,          # 连续期内允许的位置跨度（px）
            "gap_reset": 15,        # 漏检超过多少帧就重新计时
        },
    },
    "tracker": {
        "gate_scale": 3.2,           # 关联门限 = gate_scale * 图标半径
        "max_age": 45,               # 最多容忍丢失帧数，用于维持 ID
        # 阶段七：12→45。ring 后端在真实录像上对同一图标有单帧丢检抖动
        # （描边瞬时断裂），max_age 太小会频繁碎轨迹、触发 vanish 误报。
        "smooth": 0.55,              # 位置平滑系数
    },
    # ---------------------------------------------------------------- 第二阶段
    # 事件引擎：把逐帧 track 聚合成 appear / move / vanish 事件。
    # 默认值即验收报告里跑出的配置，改之前先读 docs/events_dev_report.md。
    "events": {
        # 出现判定：累计可见帧 + 持续时间双门槛，用来滤单帧/双帧误报
        # 5 帧 / 300ms：误报只要连续闪 3~4 帧就能凑成事件，门槛太松会刷屏。
        # 代价是漏掉不到 0.3 秒的「露头」，对语音教练场景可以接受。
        "appear_min_visible_frames": 5,
        "appear_min_duration_ms": 300,
        # 消失判定：连续不可见超过此值才算消失。
        # 必须明显大于 tracker.max_age 对应的时长（45 帧 ≈ 1500ms），
        # 否则会把「短暂识别丢失」误报成消失。
        # 阶段七实测（峡谷录像 sr_normal_02）：700→2000 后 shown 精确率
        # 33%→62.5%，fp_short 从 8 降到 2；再高会牺牲真实消失召回。
        "vanish_gap_ms": 2000,
        # 重连：消失后此时间内、此距离内重新出现，视为同一英雄，不再发 appear。
        # 这是「过滤重复事件」的核心机制。
        "reacquire_gap_ms": 3000,
        "reacquire_dist_ratio": 0.10,   # 相对小地图短边
        # 移动事件：位移达阈值 + 持续够久才发，避免原地抖动刷屏
        "move_min_dist_ratio": 0.055,
        "move_min_duration_ms": 250,
        # 置信度
        "conf_min": 0.35,               # 低于此值标记为低置信
        "conf_drop_below": 0.20,        # 低于此值直接丢弃（几乎肯定是误报）
        # 冷却与爆发抑制（供语音模块直接用，避免播报刷屏）
        "cooldown_ms": {"appear": 0, "move": 1200, "vanish": 0},
        "burst_window_ms": 2000,
        "burst_max": 3,
        # 同一 slot 重连后是否再发 reappear 事件。默认关：它本质是重复事件，
        # 重连信息已记录在 vanish 的 episodes 字段里。
        "emit_reappear": False,
    },
    # ---------------------------------------------------------------- 文字提示工具
    # 只消费 events，不修改 detector / tracker / EventEngine。
    # 实时对局合规闸门：默认拒绝。启用前须自行确认游戏规则允许，
    # 并与 CLI --live --confirm-rules-reviewed 三者同时满足（见 compliance.py）。
    "compliance": {
        "allow_live_after_rules_check": False,
    },
    "hints": {
        "policy": {
            "enemy_only": True,
            "min_confidence": 0.55,
            "min_visible_frames": 8,
            "min_duration_ms": 800,
            "require_motion": True,
            "cooldown_ms": 6000,
            "pos_cooldown_ms": 8000,
            "pos_cooldown_dist": 0.10,
            "skip_video_end": True,
            "direction_zone_step": 0.18,
        },
        "overlay": {
            "position": "top-right",
            "x": 40,
            "y": 40,
            "margin": 28,
            "width": 560,
            "opacity": 0.88,
            "font_size": 22,
            "duration_ms": 5000,
            "font_family": "Microsoft YaHei UI",
        },
    },
    # ---------------------------------------------------------------- 对局画面闸门
    # 区分「真的在对局里」与「选人/大厅/加载/结算画面」。判据与实测依据
    # 见 gamephase.py 顶部注释；关闭后回退到只靠 ROI 定位分数的旧行为。
    "phase_gate": {
        "enabled": True,
        "min_score": 0.85,
        "min_size": 140,
        "max_size": 560,
        "motion_win": 30,
        "motion_median_min": 0.12,
        "size_win": 45,
        "size_std_max": 8.0,
        "enter_frames": 30,
        "exit_frames": 90,
    },
    "map": {
        "world_size": 15000.0,       # 召唤师峡谷近似边长（游戏单位）
        "flip_y": True,              # 小地图 y 向下，世界坐标 y 向上
    },
    "output": {
        "dir": "out",
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | None = None) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"配置文件不存在: {path}")
        _deep_merge(cfg, json.loads(p.read_text(encoding="utf-8")))
    return cfg


def save_config(cfg: Dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return p
