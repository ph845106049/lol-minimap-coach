"""兼容层：特征实现已移到 lolcoach/herofeat.py（生产代码要用）。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lolcoach.herofeat import (candidate_features, patch, to_vector,   # noqa: F401,E402
                              FEATURES)
