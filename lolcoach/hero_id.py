"""可选：基于图标模板的英雄身份识别。

本阶段不做分类模型训练，只用“你自己截的图标”做模板匹配：
  templates/enemy/zed.png, templates/enemy/ahri.png, ...
  templates/ally/yasuo.png, ...
没有模板文件时自动跳过（hero 字段为 None），不影响主流程。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .detector import Detection

_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


class HeroMatcher:
    def __init__(self, root: str | Path, size: int = 28, thresh: float = 0.60):
        self.size = int(size)
        self.thresh = float(thresh)
        self.templates: Dict[str, List[Tuple[str, np.ndarray]]] = {}
        root = Path(root)
        if not root.is_dir():
            return
        for team_dir in root.iterdir():
            if not team_dir.is_dir():
                continue
            items: List[Tuple[str, np.ndarray]] = []
            for f in sorted(team_dir.iterdir()):
                if f.suffix.lower() not in _EXTS:
                    continue
                img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                items.append((f.stem, cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)))
            if items:
                self.templates[team_dir.name] = items

    @property
    def ready(self) -> bool:
        return bool(self.templates)

    def identify(self, roi_bgr: np.ndarray, det: Detection) -> Tuple[Optional[str], float]:
        if not self.ready:
            return None, 0.0
        items = self.templates.get(det.team)
        if not items:
            return None, 0.0
        h, w = roi_bgr.shape[:2]
        pad = max(1, int(det.r * 0.25))
        x0, y0 = max(0, int(det.x - det.r) - pad), max(0, int(det.y - det.r) - pad)
        x1, y1 = min(w, int(det.x + det.r) + pad + 1), min(h, int(det.y + det.r) + pad + 1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None, 0.0
        patch = cv2.cvtColor(roi_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        patch = cv2.resize(patch, (self.size, self.size), interpolation=cv2.INTER_AREA)
        best_name, best_score = None, -1.0
        for name, tpl in items:
            score = float(cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED)[0, 0])
            if score > best_score:
                best_name, best_score = name, score
        if best_score < self.thresh:
            return None, max(0.0, best_score)
        return best_name, best_score
