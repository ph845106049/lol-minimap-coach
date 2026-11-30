"""生成带 ground truth 的合成小地图测试录像。

为什么要合成数据：
  公开的 LoL 录像不能附带逐帧标注，无法量化“识别准确性”。
  这里按真实小地图的视觉特征（圆形队色描边图标、地形纹理、HUD 面板）
  渲染一段可控录像，并同步输出每帧真实坐标，用于评估 precision/recall/定位误差。

它只用于验证管线正确性与性能，不代表真实对局精度；换成真实录像时
用 --roi 标定即可复用同一套评估流程（需要你自备标注，或用第二阶段模型）。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

TEAM_BGR = {"enemy": (52, 52, 240), "ally": (240, 150, 60)}
TEAM_INNER = {"enemy": (70, 70, 150), "ally": (150, 110, 70)}


@dataclass
class Champ:
    cid: str
    team: str
    x: float
    y: float
    speed: float
    rng: np.random.Generator
    tx: float = 0.0
    ty: float = 0.0
    hidden_until: int = -1
    hide_from: int = -1

    def __post_init__(self):
        self._pick()

    def _pick(self, size: int = 300) -> None:
        self.tx = float(self.rng.integers(22, size - 22))
        self.ty = float(self.rng.integers(22, size - 22))

    def step(self, size: int = 300) -> None:
        dx, dy = self.tx - self.x, self.ty - self.y
        d = math.hypot(dx, dy)
        if d < 3.0:
            self._pick(size)
            return
        self.x += dx / d * self.speed
        self.y += dy / d * self.speed
        self.x = float(np.clip(self.x, 16, size - 16))
        self.y = float(np.clip(self.y, 16, size - 16))

    @property
    def facing(self) -> float:
        return math.atan2(self.ty - self.y, self.tx - self.x)


def build_map(size: int = 300, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bg = np.zeros((size, size, 3), np.float32)
    # 地形底色（上深下浅的暗绿褐）
    yy = np.linspace(0, 1, size, dtype=np.float32)[:, None]
    bg[:, :, 0] = 26 + 10 * (1 - yy)
    bg[:, :, 1] = 36 + 14 * (1 - yy)
    bg[:, :, 2] = 30 + 10 * (1 - yy)
    bg += rng.normal(0, 3.0, bg.shape[:2])[:, :, None]

    img = np.clip(bg, 0, 255).astype(np.uint8)

    # 丛林色块
    for _ in range(26):
        cx, cy = int(rng.integers(10, size - 10)), int(rng.integers(10, size - 10))
        r = int(rng.integers(8, 24))
        col = (int(18 + rng.integers(0, 10)), int(30 + rng.integers(0, 16)), int(22 + rng.integers(0, 8)))
        cv2.circle(img, (cx, cy), r, col, -1, cv2.LINE_AA)

    # 河道（斜向）
    cv2.line(img, (26, size - 24), (size - 24, 26), (96, 74, 48), 26, cv2.LINE_AA)
    cv2.line(img, (26, size - 24), (size - 24, 26), (120, 96, 62), 14, cv2.LINE_AA)

    # 三条兵线
    lane_col = (76, 92, 96)
    top = [(14, size - 40), (16, 34), (36, 16), (size - 36, 16), (size - 16, 34)]
    bot = [(40, size - 14), (size - 34, size - 16), (size - 16, size - 36), (size - 16, 36)]
    cv2.polylines(img, [np.array(top, np.int32)], False, lane_col, 7, cv2.LINE_AA)
    cv2.polylines(img, [np.array(bot, np.int32)], False, lane_col, 7, cv2.LINE_AA)
    cv2.line(img, (28, size - 28), (size - 28, 28), lane_col, 7, cv2.LINE_AA)

    # 双方基地 + 防御塔
    cv2.fillPoly(img, [np.array([(26, size - 26), (34, size - 34), (26, size - 42), (18, size - 34)], np.int32)],
                 (150, 110, 60), cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([(size - 26, 26), (size - 34, 34), (size - 26, 42), (size - 18, 34)], np.int32)],
                 (70, 70, 160), cv2.LINE_AA)
    for (tx, ty) in [(60, size - 60), (size - 60, 60), (90, 90), (size - 90, size - 90)]:
        cv2.rectangle(img, (tx - 2, ty - 2), (tx + 2, ty + 2), (60, 170, 220), -1)

    # 中立野怪（橙色，用于检查误检）
    for (mx, my) in [(size // 3, size // 3), (size // 3 + 12, size // 3 + 6)]:
        cv2.circle(img, (mx, my), 7, (20, 120, 235), -1, cv2.LINE_AA)
        cv2.circle(img, (mx, my), 7, (10, 60, 120), 1, cv2.LINE_AA)

    # 轻微暗角
    xs = np.linspace(-1, 1, size, dtype=np.float32)
    vig = 1.0 - 0.22 * (xs[None, :] ** 2 + xs[:, None] ** 2)
    return np.clip(img.astype(np.float32) * vig[:, :, None], 0, 255).astype(np.uint8)


def draw_champ(img: np.ndarray, ch: Champ, r: int = 11) -> None:
    c = (int(round(ch.x)), int(round(ch.y)))
    ring = TEAM_BGR[ch.team]
    cv2.circle(img, c, r, (16, 17, 18), -1, cv2.LINE_AA)
    cv2.circle(img, c, r - 4, TEAM_INNER[ch.team], -1, cv2.LINE_AA)
    cv2.circle(img, c, r, ring, 3, cv2.LINE_AA)
    # 朝向箭头
    ang = ch.facing
    ax, ay = int(c[0] + math.cos(ang) * (r + 5)), int(c[1] + math.sin(ang) * (r + 5))
    perp = ang + math.pi / 2
    p1 = (int(ax + math.cos(perp) * 3), int(ay + math.sin(perp) * 3))
    p2 = (int(ax - math.cos(perp) * 3), int(ay - math.sin(perp) * 3))
    tip = (int(ax + math.cos(ang) * 5), int(ay + math.sin(ang) * 5))
    cv2.fillPoly(img, [np.array([p1, p2, tip], np.int32)], ring, cv2.LINE_AA)


def _game_scene(w: int, h: int) -> np.ndarray:
    """粗糙的对局画面底图（低饱和），用于让 ROI 定位面对真实干扰。"""
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    scene = np.zeros((h, w, 3), np.float32)
    scene[:, :, 0] = 30 + 26 * yy
    scene[:, :, 1] = 34 + 22 * yy
    scene[:, :, 2] = 28 + 18 * yy
    img = np.clip(scene, 0, 255).astype(np.uint8)
    for i in range(6):
        cv2.ellipse(img, (int(w * (0.15 + 0.14 * i)), int(h * 0.62)), (int(w * 0.16), int(h * 0.1)),
                    0, 0, 360, (46, 52, 44), -1, cv2.LINE_AA)
    # 顶部信息条
    cv2.rectangle(img, (0, 0), (w, 40), (16, 18, 22), -1)
    for i in range(3):
        cv2.rectangle(img, (40 + i * 120, 12), (140 + i * 120, 28), (52, 56, 62), -1)
    # 技能栏
    bar_w, bar_h = 420, 56
    bx, by = (w - bar_w) // 2, h - bar_h - 8
    cv2.rectangle(img, (bx - 6, by - 6), (bx + bar_w + 6, by + bar_h + 6), (14, 16, 19), -1)
    for i in range(4):
        cv2.rectangle(img, (bx + i * 54, by), (bx + i * 54 + 46, by + 46), (60, 62, 68), -1)
        cv2.rectangle(img, (bx + i * 54, by), (bx + i * 54 + 46, by + 46), (34, 36, 40), 1)
    # 血条
    cv2.rectangle(img, (bx + 230, by + 4), (bx + 400, by + 18), (30, 34, 40), -1)
    cv2.rectangle(img, (bx + 230, by + 4), (bx + 360, by + 18), (60, 160, 70), -1)
    # 聊天框
    cv2.rectangle(img, (12, h - 190), (330, h - 40), (12, 14, 17), -1)
    for i in range(7):
        cv2.rectangle(img, (22, h - 178 + i * 18), (22 + int(np.random.default_rng(i).integers(90, 280)), h - 172 + i * 18),
                      (58, 62, 66), -1)
    return img


def make_synthetic(out_video: str, out_gt: str, frames: int = 450, fps: int = 30,
                   size: Tuple[int, int] = (1920, 1080), map_size: int = 300,
                   seed: int = 7, n_enemy: int = 5, n_ally: int = 5) -> dict:
    W, H = size
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    map_bg = build_map(map_size, seed)
    scene = _game_scene(W, H)

    margin = 14
    mx, my = W - map_size - margin, H - map_size - margin

    icon_r = max(6, int(round(map_size * 0.037)))  # 图标半径随小地图尺寸缩放
    champs: List[Champ] = []
    for i in range(n_enemy):
        champs.append(Champ(f"E{i + 1}", "enemy", float(rng.integers(30, map_size - 30)),
                            float(rng.integers(30, map_size - 30)), 0.75, rng))
    for i in range(n_ally):
        champs.append(Champ(f"A{i + 1}", "ally", float(rng.integers(30, map_size - 30)),
                            float(rng.integers(30, map_size - 30)), 0.95, rng))
    for ch in champs:
        ch._pick(map_size)

    # 敌人视野丢失窗口（模拟战争迷雾），同时检验误检与轨迹续接
    for ch in champs:
        if ch.team == "enemy" and rng.random() < 0.7:
            start = int(rng.integers(60, max(80, frames - 80)))
            ch.hide_from = start
            ch.hidden_until = start + int(rng.integers(18, 42))

    Path(out_video).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video, fourcc, fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError("无法创建输出视频（缺少 mp4v 编码器？可尝试改用 .avi + MJPG）")

    gt_frames = []
    for fi in range(frames):
        frame_img = scene.copy()

        # 小地图面板（金色描边 + 黑色底 + 地图）
        cv2.rectangle(frame_img, (mx - 3, my - 3), (mx + map_size + 2, my + map_size + 2), (40, 150, 210), 2)
        frame_img[my:my + map_size, mx:mx + map_size] = map_bg.copy()
        mini = frame_img[my:my + map_size, mx:mx + map_size]

        champs_gt = []
        for ch in champs:
            ch.step(map_size)
            hidden = ch.hide_from >= 0 and ch.hide_from <= fi < ch.hidden_until
            if hidden:
                continue
            draw_champ(mini, ch, icon_r)
            champs_gt.append({"id": ch.cid, "team": ch.team,
                              "x": round(mx + ch.x, 2), "y": round(my + ch.y, 2)})

        frame_img[my:my + map_size, mx:mx + map_size] = mini

        # 传感器噪声 + 亮度闪烁（模拟录像压缩前的真实观感）
        noise = rng.normal(0, 3.2, (H, W, 1))
        flick = 1.0 + float(rng.normal(0, 0.012))
        frame_img = np.clip(frame_img.astype(np.float32) * flick + noise, 0, 255).astype(np.uint8)

        writer.write(frame_img)
        gt_frames.append({"i": fi, "champions": champs_gt})

    writer.release()

    gt = {
        "generator": "synthetic-minimap-v1",
        "video": Path(out_video).name,
        "fps": fps,
        "frame_size": [W, H],
        "map_rect": [mx, my, map_size, map_size],
        "map_size": map_size,
        "world_size": 15000,
        "champions": {ch.cid: {"team": ch.team} for ch in champs},
        "frames_data": gt_frames,
    }
    Path(out_gt).parent.mkdir(parents=True, exist_ok=True)
    Path(out_gt).write_text(json.dumps(gt, ensure_ascii=False), encoding="utf-8")
    return {"video": out_video, "gt": out_gt, "frames": frames, "fps": fps,
            "size": [W, H], "map_rect": [mx, my, map_size, map_size]}
