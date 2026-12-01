"""本地视频标注工具：人工标记敌方英雄消失事件（纯视觉，不展示算法预测）。

设计目标（第九阶段）：
1. 逐帧播放、暂停、快进、回退；
2. 小地图 ROI 放大显示；
3. 标记「英雄最后可见帧」与「真正消失帧」；
4. 标记短时丢检、野怪/地形等干扰；
5. 保存人工标注 JSON，支持中途保存与继续标注；
6. **不运行、不展示任何检测算法结果**，避免标注者被模型输出干扰；
7. 记录视频来源、时间戳、帧号、标注状态与证据截图。

用法：
    python tools/annotate.py --source data/regression/tune/video/sr_normal_02.mp4 \
        --out data/regression/tune/gt/vanish_gt.json --role tune

键盘：
    空格        播放 / 暂停
    ← / →       上一帧 / 下一帧
    [ / ]       快退 / 快进 30 帧
    { / }       快退 / 快进 150 帧（约 5s）
    a           新增一个消失事件（以当前帧为「最后可见帧」锚点）
    v           把当前帧标记为当前事件的「真正消失帧」
    f           在当前事件上标记「短时丢检」（记一帧）
    j           标记一处野怪/地形干扰（独立记录，不绑定事件）
    u           撤销最后一个动作
    s           保存标注（中途可反复保存）
    q           保存并退出
    h           显示帮助

标注原则（固定口径，写死在本文件，不随算法结果改变）：
- 「最后可见帧」= 该英雄头像在画面上最后能清晰辨认的帧；
- 「真正消失帧」= 该英雄确定已离开视野/进入迷雾的帧（通常紧邻最后可见帧之后，
  或相隔一段短时丢检后彻底消失）；
- 若「最后可见」与「真正消失」之间只隔 1~2 帧，last_seen 与 vanish 可指向相邻帧；
- 不确定的样本标记 uncertain=true，单独统计，不强行判对错。

本工具**只读像素**，不导入 lolcoach 的 detector/tracker/events/hints，
从机制上保证标注与算法输出隔离。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 只导入 ROI 定位（纯视觉定位小地图面板），不导入任何检测/跟踪/事件/提示模块。
from lolcoach.capture import VideoSource, resolve_roi          # noqa: E402
from lolcoach.config import load_config                        # noqa: E402

GT_SCHEMA_VERSION = "1.0"

# 证据截图保存目录名
EVIDENCE_DIR = "evidence"

# 键盘帮助文本
HELP = """
==================== 标注工具 ====================
 空格        播放 / 暂停
 <- / ->     上一帧 / 下一帧
 [ / ]       快退 / 快进 30 帧
 { / }       快退 / 快进 150 帧 (约5s)
 a           新增消失事件(当前帧=最后可见锚点)
 v           标记当前帧=当前事件的真正消失帧
 f           当前事件记一次短时丢检
 j           记一处野怪/地形干扰
 u           撤销最后一个动作
 s           保存标注
 q           保存并退出
 h           显示帮助
==================================================
"""


def fmt_ts(frame: int, fps: float) -> str:
    return f"{frame} 帧 / {frame / fps:.2f}s"


class AnnotationSession:
    """标注会话状态，负责 JSON 的装载、增删、撤销与落盘。"""

    def __init__(self, source: str, role: str, fps: float,
                 width: int, height: int, frames: int):
        self.meta = {
            "schema_version": GT_SCHEMA_VERSION,
            "source": source,          # 视频来源（绝对/相对路径）
            "source_name": Path(source).name,
            "role": role,              # tune / eval / compat
            "fps": round(float(fps), 2),
            "width": int(width),
            "height": int(height),
            "total_frames": int(frames),
            "annotator": "manual",
            "note": "纯视觉人工标注，未使用任何检测算法输出",
        }
        # vanish_events: 每项是一个消失事件
        # disturbance: 野怪/地形干扰（独立记录）
        self.vanish_events: list = []
        self.disturbances: list = []
        self._undo_stack: list = []   # (kind, payload)

    # ---- 数据操作 ----
    def current_event(self):
        """返回「最后一个未完成（无 vanish 帧）」的事件，用于 v/f 键操作。"""
        for e in reversed(self.vanish_events):
            if e.get("vanish_frame") is None:
                return e
        return None

    def add_event(self, frame: int) -> dict:
        e = {
            "event_id": len(self.vanish_events) + 1,
            "team": "enemy",                 # 只标注敌方（提示层 enemy_only）
            "last_seen_frame": int(frame),
            "last_seen_t_ms": int(round(frame * 1000.0 / self.meta["fps"])),
            "vanish_frame": None,            # 待 v 键确认
            "vanish_t_ms": None,
            "dropped_frames": [],            # 短时丢检帧列表
            "uncertain": False,
            "note": "",
            "evidence": [],                  # 证据截图路径
        }
        self.vanish_events.append(e)
        self._undo_stack.append(("add_event", e["event_id"]))
        return e

    def set_vanish(self, frame: int) -> dict | None:
        e = self.current_event()
        if e is None:
            return None
        e["vanish_frame"] = int(frame)
        e["vanish_t_ms"] = int(round(frame * 1000.0 / self.meta["fps"]))
        self._undo_stack.append(("set_vanish", e["event_id"]))
        return e

    def add_drop(self, frame: int) -> dict | None:
        e = self.current_event()
        if e is None:
            return None
        f = int(frame)
        if f not in e["dropped_frames"]:
            e["dropped_frames"].append(f)
        self._undo_stack.append(("add_drop", e["event_id"]))
        return e

    def add_disturbance(self, frame: int, x_norm: float | None,
                        y_norm: float | None) -> dict:
        d = {
            "disturbance_id": len(self.disturbances) + 1,
            "frame": int(frame),
            "t_ms": int(round(frame * 1000.0 / self.meta["fps"])),
            "kind": "jungle_or_terrain",   # 野怪/地形干扰
            "x_norm": round(x_norm, 4) if x_norm is not None else None,
            "y_norm": round(y_norm, 4) if y_norm is not None else None,
            "note": "",
        }
        self.disturbances.append(d)
        self._undo_stack.append(("add_disturbance", d["disturbance_id"]))
        return d

    def undo(self):
        if not self._undo_stack:
            return None
        kind, key = self._undo_stack.pop()
        if kind == "add_event":
            self.vanish_events = [e for e in self.vanish_events
                                  if e["event_id"] != key]
        elif kind == "set_vanish":
            for e in self.vanish_events:
                if e["event_id"] == key:
                    e["vanish_frame"] = None
                    e["vanish_t_ms"] = None
        elif kind == "add_drop":
            # 只回滚最后一次 add_drop 的帧，简单实现：清掉该事件最后一个丢检帧
            for e in self.vanish_events:
                if e["event_id"] == key and e["dropped_frames"]:
                    e["dropped_frames"].pop()
        elif kind == "add_disturbance":
            self.disturbances = [d for d in self.disturbances
                                 if d["disturbance_id"] != key]
        return kind

    def to_dict(self) -> dict:
        return {
            "meta": self.meta,
            "vanish_events": self.vanish_events,
            "disturbances": self.disturbances,
        }

    def load(self, data: dict) -> None:
        self.meta = data.get("meta", self.meta)
        self.vanish_events = data.get("vanish_events", [])
        self.disturbances = data.get("disturbances", [])
        self._undo_stack = []   # 续标后不支持撤销历史，仅撤销本次会话动作


def load_or_init(path: Path, session_kwargs: dict) -> AnnotationSession:
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        sess = AnnotationSession(**session_kwargs)
        sess.load(data)
        print(f"[续标] 已加载 {len(sess.vanish_events)} 个消失事件、"
              f"{len(sess.disturbances)} 处干扰")
        return sess
    return AnnotationSession(**session_kwargs)


def save(sess: AnnotationSession, path: Path, evidence_dir: Path) -> None:
    data = sess.to_dict()
    data["meta"]["evidence_dir"] = str(evidence_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    print(f"[保存] {path}  （{len(sess.vanish_events)} 事件 / "
          f"{len(sess.disturbances)} 干扰）")


def draw_roi_canvas(crop: np.ndarray, sess: AnnotationSession,
                    cur_frame: int) -> np.ndarray:
    """把 ROI 放大显示，叠加已标注事件锚点。"""
    h, w = crop.shape[:2]
    scale = max(1, 720 // max(h, w))
    canvas = cv2.resize(crop, (w * scale, h * scale),
                        interpolation=cv2.INTER_NEAREST)
    # 画已标注事件的 last_seen（黄色实心）与 vanish（红色叉）
    for e in sess.vanish_events:
        # 事件坐标：标注的是帧号，位置需从事件 evidence 里取；这里仅标帧号信息
        pass
    # 左上角状态栏
    txt = f"frame {cur_frame} | events={len(sess.vanish_events)} " \
          f"dist={len(sess.disturbances)}"
    cv2.putText(canvas, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 255), 1, cv2.LINE_AA)
    return canvas


def save_evidence(crop: np.ndarray, sess: AnnotationSession, eid: int,
                  kind: str, frame: int, evidence_dir: Path) -> str:
    """为事件保存证据截图（ROI 裁剪 + 放大）。"""
    evidence_dir.mkdir(parents=True, exist_ok=True)
    h, w = crop.shape[:2]
    scale = max(1, 720 // max(h, w))
    big = cv2.resize(crop, (w * scale, h * scale),
                     interpolation=cv2.INTER_NEAREST)
    fname = f"ev{eid:03d}_{kind}_f{frame:06d}.png"
    p = evidence_dir / fname
    cv2.imwrite(str(p), big)
    return str(p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="本地视频消失事件人工标注工具")
    ap.add_argument("--source", required=True, help="录像文件路径")
    ap.add_argument("--out", required=True, help="标注 JSON 输出路径")
    ap.add_argument("--role", default="tune", choices=["tune", "eval", "compat"])
    ap.add_argument("--roi", default=None, help="固定 ROI x,y,w,h（不给则自动定位）")
    ap.add_argument("--start", type=float, default=0.0, help="起始秒")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)

    src = VideoSource(args.source)
    fps = src.fps
    out_path = Path(args.out)
    evidence_dir = out_path.parent / EVIDENCE_DIR

    sess = load_or_init(out_path, dict(
        source=str(args.source), role=args.role, fps=fps,
        width=src.width, height=src.height, frames=src.total))

    cfg = load_config(args.config)
    if args.roi:
        cfg["roi"]["mode"] = "fixed"

    # 定位到起始帧
    idx = int(args.start * fps)
    src.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    frame, _ = src.read()
    if frame is None:
        print("无法读取起始帧")
        return 1

    roi = resolve_roi(frame, cfg, None, args.roi)
    print(f"[ROI] ({roi.x},{roi.y}) {roi.w}x{roi.h} score={roi.score:.2f}")

    paused = True
    crop = roi.crop(frame)
    cur_event = sess.current_event()
    print(HELP)

    while True:
        canvas = draw_roi_canvas(crop, sess, idx)
        # 当前活动事件提示
        if cur_event is not None:
            tip = f"编辑事件#{cur_event['event_id']} last_seen=" \
                  f"{cur_event['last_seen_frame']} vanish=" \
                  f"{cur_event.get('vanish_frame')}"
            cv2.putText(canvas, tip, (8, 52), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(canvas, tip, (8, 52), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 200, 200), 1, cv2.LINE_AA)
        cv2.imshow("annotation (ROI zoomed)", canvas)
        key = cv2.waitKey(0 if paused else 1) & 0xFF

        if key == ord(" "):
            paused = not paused
        elif key in (ord("h"), ord("H")):
            print(HELP)
        elif key == 81:  # 左箭头
            paused = True
            idx = max(0, idx - 1)
        elif key == 83:  # 右箭头
            paused = True
            idx += 1
        elif key == ord("["):
            paused = True
            idx = max(0, idx - 30)
        elif key == ord("]"):
            paused = True
            idx += 30
        elif key == ord("{"):
            paused = True
            idx = max(0, idx - 150)
        elif key == ord("}"):
            paused = True
            idx += 150
        elif key == ord("a"):
            e = sess.add_event(idx)
            cur_event = e
            p = save_evidence(crop, sess, e["event_id"], "last_seen", idx,
                              evidence_dir)
            e["evidence"].append(p)
            print(f"[事件] 新增 #{e['event_id']} last_seen={fmt_ts(idx, fps)}")
        elif key == ord("v"):
            e = sess.set_vanish(idx)
            if e is not None:
                p = save_evidence(crop, sess, e["event_id"], "vanish", idx,
                                  evidence_dir)
                e["evidence"].append(p)
                print(f"[事件] #{e['event_id']} vanish={fmt_ts(idx, fps)}")
            else:
                print("[提示] 无活动事件，请先按 a 新增")
        elif key == ord("f"):
            e = sess.add_drop(idx)
            if e is not None:
                print(f"[事件] #{e['event_id']} 记短时丢检 @{fmt_ts(idx, fps)}")
            else:
                print("[提示] 无活动事件")
        elif key == ord("j"):
            d = sess.add_disturbance(idx, None, None)
            print(f"[干扰] #{d['disturbance_id']} @{fmt_ts(idx, fps)}")
        elif key == ord("u"):
            kind = sess.undo()
            print(f"[撤销] {kind}" if kind else "[提示] 无可撤销")
        elif key == ord("s"):
            save(sess, out_path, evidence_dir)
        elif key in (ord("q"), 27):
            save(sess, out_path, evidence_dir)
            break

        # 推进帧
        if not paused:
            nxt, _ = src.read()
            if nxt is None:
                paused = True
                print("[片尾] 已到视频末尾")
            else:
                frame = nxt
                idx += 1
        else:
            src.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            nxt, _ = src.read()
            if nxt is not None:
                frame = nxt
        roi = resolve_roi(frame, cfg, None, args.roi)
        crop = roi.crop(frame)
        cur_event = sess.current_event()

    src.release()
    cv2.destroyAllWindows()
    print(f"\n完成。事件 {len(sess.vanish_events)} 个，干扰 {len(sess.disturbances)} 处")
    print(f"标注文件：{out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
