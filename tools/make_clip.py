"""从长录像里顺序解码切出可 seek 的短片段（用于验收 / 标注）。

为什么要切：B 站等来源的 DASH 片段是 AV1/H.264 分片 mp4，尾部截断后
无法按 POS_MSEC 随机 seek，逐帧跑验收会直接失败。顺序解码切一小段出来，
后续所有工具都能正常 seek，且片段小、跑得快。

用法:
  python tools/make_clip.py --source data/real/raw_seg.mp4 --start 700 --end 780 --out data/real/clip_a.mp4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def make_clip(source: str, start_s: float, end_s: float, out: str, fps: float | None = None) -> dict:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开 {source}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    fps = float(fps or src_fps)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fourcc = getattr(cv2, "VideoWriter_fourcc", cv2.VideoWriter.fourcc)
    writer = cv2.VideoWriter(str(out), fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("无法创建输出视频")

    i = 0
    written = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / src_fps
        if t >= end_s:
            break
        if t >= start_s:
            writer.write(frame)
            written += 1
        i += 1
    writer.release()
    cap.release()
    return {"out": out, "frames": written, "size": (w, h), "fps": round(fps, 2),
            "start_s": start_s, "end_s": end_s}


def main() -> int:
    p = argparse.ArgumentParser(description="切出可 seek 的视频片段")
    p.add_argument("--source", required=True)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=float, default=None)
    a = p.parse_args()
    info = make_clip(a.source, a.start, a.end, a.out, a.fps)
    print(f"已写出 {info['out']}  {info['frames']} 帧  {info['size'][0]}x{info['size'][1]} "
          f"@ {info['fps']}fps  源区间 {info['start_s']}~{info['end_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
