"""LoL 纯视觉小地图文字提示工具 — 命令行入口。

用法:
  python main.py gen-test
  python main.py run --source data/bench.mp4 --gt data/bench_gt.json
  python main.py run --source data/bench.mp4 --gt data/bench_gt.json --no-display --save out/preview.mp4
  python main.py calibrate --source D:/replays/match.mp4
  python main.py hints --source data/real/clip_a.mp4 --backend bg --start 13 --end 33
  python main.py doctor

边界：只读像素；不读内存、不注入、不模拟键鼠、不控制游戏；
不做语音 / LLM / 完整英雄知识库；实时对局启用前须确认游戏规则允许。
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

# Windows 控制台编码兜底，避免中文/符号导致 UnicodeEncodeError
try:
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


# --------------------------------------------------------------------------- 子命令
def cmd_gen(args) -> int:
    from tools.make_synthetic import make_synthetic
    w, h = [int(v) for v in args.size.lower().split("x")]
    info = make_synthetic(args.out, args.gt, frames=args.frames, fps=args.fps,
                          size=(w, h), map_size=args.map, seed=args.seed)
    print("已生成测试录像与标注：")
    print(f"  视频  {info['video']}")
    print(f"  标注  {info['gt']}")
    print(f"  帧数  {info['frames']}  尺寸 {info['size'][0]}x{info['size'][1]}  "
          f"小地图 {info['map_rect']}")
    print("\n下一步：python main.py run --source %s --gt %s" % (info["video"], info["gt"]))
    return 0


def cmd_run(args) -> int:
    from lolcoach.pipeline import run_pipeline
    rep = run_pipeline(args)
    _print_report(rep)
    return 0


def cmd_calibrate(args) -> int:
    """交互标定小地图 ROI：拖选框 -> 回车确认，结果写入 JSON。"""
    from lolcoach.capture import VideoSource, auto_locate_roi, ROI
    from lolcoach.config import load_config
    from lolcoach.visualize import draw_roi_box
    import cv2

    cfg = load_config(args.config)
    src = VideoSource(args.source)
    frame, _ = src.read()
    if frame is None:
        print("无法读取视频首帧")
        return 1

    auto = auto_locate_roi(frame, cfg, debug=True)
    preview = draw_roi_box(frame, auto)
    cv2.putText(preview, "ENTER=accept auto box, drag=new box, c=cancel", (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow("calibrate", preview)
    print("提示: 先看自动框；要手工框选直接按住左键拖动画框，回车确认，c 取消。")
    box = cv2.selectROI("calibrate", frame, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()
    src.release()

    roi = auto if (box[2] <= 0 or box[3] <= 0) else ROI(int(box[0]), int(box[1]), int(box[2]), int(box[3]), 1.0, "manual")
    crop = roi.crop(frame)
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(roi.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    cv2.imwrite(str(outp.with_suffix(".png")), crop)
    print(f"ROI 已保存: {outp}  ({roi.x},{roi.y}) {roi.w}x{roi.h}  预览: {outp.with_suffix('.png')}")
    print(f"运行: python main.py run --source {args.source} --roi-json {outp}")
    return 0


def cmd_doctor(args) -> int:
    import time
    import numpy as np
    import cv2

    print("=" * 60)
    print(f"Python      {sys.version.split()[0]}  ({platform.platform()})")
    print(f"OpenCV      {cv2.__version__}")
    build = cv2.getBuildInformation()
    cuda_line = [ln.strip() for ln in build.splitlines() if "CUDA" in ln][:3]
    print("OpenCV CUDA " + ("; ".join(cuda_line) if cuda_line else "not reported"))

    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=8)
        gpu = out.stdout.strip() or "未检测到 NVIDIA GPU"
    except Exception as exc:
        gpu = f"nvidia-smi 不可用 ({exc})"
    print(f"GPU         {gpu}")

    try:
        import torch
        avail = torch.cuda.is_available()
        name = torch.cuda.get_device_name(0) if avail else "-"
        print(f"PyTorch     {torch.__version__}  cuda={avail}  device={name}")
    except Exception:
        print("PyTorch     未安装（默认 color 后端不需要；YOLO 后端需要）")
    try:
        import ultralytics
        print(f"Ultralytics {ultralytics.__version__}")
    except Exception:
        print("Ultralytics 未安装（可选）")

    # 轻量吞吐自测
    from lolcoach.config import load_config
    from lolcoach.detector import ColorBlobDetector

    cfg = load_config(None)
    det = ColorBlobDetector(cfg)
    img = np.full((300, 300, 3), (26, 32, 30), np.uint8)
    for i in range(10):
        c = (30 + i * 26, 60 + (i % 5) * 40)
        cv2.circle(img, c, 11, (16, 17, 18), -1, cv2.LINE_AA)
        cv2.circle(img, c, 11, (52, 52, 240) if i % 2 else (240, 150, 60), 3, cv2.LINE_AA)
    det.detect(img)
    n = 200
    t0 = time.perf_counter()
    for _ in range(n):
        d = det.detect(img, keep_masks=False)
    dt = (time.perf_counter() - t0) / n * 1000
    print(f"自测        300x300 ROI 检测 {dt:.2f} ms/帧 (≈{1000 / dt:.0f} FPS CPU)，命中 {len(d)} 个图标")
    print("=" * 60)
    return 0


def cmd_accept(args) -> int:
    from lolcoach.accept import run_accept
    rep = run_accept(args)
    d, t, a = rep["detect"], rep["tracking"], rep["anomaly"]
    roi = rep["roi"]
    print("=" * 64)
    print(f" 真实录像验收 · {Path(rep['video']['path']).name}  {rep['frames']} 帧")
    print("=" * 64)
    print(f" 小地图    {roi['size_mean']}px  ±{roi['size_std']}   角落 {roi['corners']}")
    print(f" 检出      均值 {d['per_frame_mean']}（{d['per_frame_min']}~{d['per_frame_max']}）"
          f"  敌 {d['enemy_mean']} / 我 {d['ally_mean']}")
    print(f" 轨迹      {t['tracks']} 条  寿命 {t['life_mean']} 帧  "
          f"单帧轨迹 {t['single_frame_ratio']:.1%}  跳动p95 {t['jump_norm_p95']}")
    print(f" 异常帧    {a['frames_flagged']}（{a['flag_ratio']:.1%}）  案例 {len(a['cases'])}")
    if rep["scale_sweep"]:
        print(" 分辨率    " + "  ".join(f"{s['height']}p:Δ{s['mean_abs_count_diff']}"
                                    f"/auto{s['roi_auto_rate']:.0%}" for s in rep["scale_sweep"]))
    print(f" 报告      {rep['_md_path']}")
    print("=" * 64)
    return 0


def cmd_events(args) -> int:
    from lolcoach.events_runner import run_events
    rep = run_events(args)
    eng, sc, roi = rep["engine"], rep["selfcheck"], rep["roi"]
    lat = rep["latency_ms"]
    print("=" * 66)
    print(f" 第二阶段 · 小地图事件引擎  {Path(rep['video']['path']).name}"
          f"  {rep['frames_processed']} 帧 / {sc.get('dur_s', 0)}s")
    print("=" * 66)
    print(f" 小地图    {roi['size_mean']}px（{roi['size_min']}~{roi['size_max']}，"
          f"波动 {roi['variation_pct']}%）")
    print(f" 延迟      检测 {lat['detect']['mean']:.2f}ms | 跟踪+事件 "
          f"{lat['track_events']['mean']:.2f}ms | 整帧 {lat['frame']['mean']:.2f}ms")
    print(f" 存在段    {eng.get('slots_created', 0)} 个 slot，重连 "
          f"{eng.get('reacquired', 0)} 次，过滤短命误报 {eng.get('filtered_short', 0)} 个")
    by = eng.get("by_type", {})
    print(f" 事件      共 {eng.get('events', 0)} 条  "
          f"出现 {by.get('appear', 0)} / 移动 {by.get('move', 0)} / 消失 {by.get('vanish', 0)}")
    print(f" 密度      {sc.get('events_per_minute', 0)} 条/分钟  "
          f"（移动占 {sc.get('move_share', 0):.0%}）")
    print(f" 置信度    均值 {eng.get('conf_mean', 0):.3f}  最低 {eng.get('conf_min', 0):.3f}"
          f"  低置信 {eng.get('low_conf_events', 0)} 条")
    print(f" 抑制      冷却 {eng.get('suppressed_cooldown', 0)} 次 / 爆发 "
          f"{eng.get('suppressed_burst', 0)} 次")
    print("-" * 66)
    print(f" 自检      迷雾合规 {'PASS' if sc.get('fog_compliant') else 'FAIL'}"
          f"（越界 {sc.get('pos_basis_violations', 0)}）  重复出现 slot "
          f"{sc.get('slots_with_multiple_appear', 0)} 个  "
          f"消失时刻在阈值带内 {sc.get('vanish_age_within_band')}")
    print(f" 输出      {rep['_csv_path']}")
    print(f" 时间线    {rep.get('timeline')}")
    print("=" * 66)
    return 0


def cmd_selftest(args) -> int:
    from tools.selftest import run_selftest
    return run_selftest(frames=args.frames)


def cmd_test_events(args) -> int:
    """事件引擎独立单测（不依赖视频，秒级）。"""
    from tools.test_events import main as run_tests
    return run_tests()


def cmd_hints(args) -> int:
    from lolcoach.compliance import ComplianceError
    from lolcoach.hints_runner import print_hints_report, run_hints, run_live_hints
    try:
        rep = run_live_hints(args) if getattr(args, "live", False) \
            else run_hints(args)
    except ComplianceError as exc:
        print("=" * 66)
        print(" 已拒绝启动实时对局模式")
        print("=" * 66)
        print(str(exc))
        print("说明：本工具只读像素（录像文件或 GDI 屏幕位图复制），")
        print("不读游戏内存、不注入、不模拟键鼠、不控制游戏。")
        print("即便如此，实时对局使用前仍须由你确认游戏规则允许。")
        print("=" * 66)
        return 2
    print_hints_report(rep)
    return 0


def cmd_test_hints(args) -> int:
    """提示层独立单测（不依赖视频，秒级）。"""
    from tools.test_hints import main as run_tests
    return run_tests()


def cmd_replay(args) -> int:
    """第四阶段：完整录像连续回放（提示随视频时间轴实时显示/消失）。"""
    from lolcoach.hints_runner import print_hints_report, run_replay_hints
    rep = run_replay_hints(args)
    print_hints_report(rep)
    return 0


def cmd_accept_vanish(args) -> int:
    """第五阶段：消失事件离线验收（支持召唤师峡谷 / 极地大乱斗）。"""
    from tools.vanish_acceptance import main as run_accept
    argv = [sys.argv[0]]
    for key in ("source", "map", "out", "events_json", "config", "backend",
                "roi", "roi_json", "start", "end", "max_frames"):
        val = getattr(args, key, None)
        if val not in (None, "", 0.0, 0):
            argv += ["--" + key.replace("_", "-"), str(val)]
    for flag in ("no_static", "no_phase_gate", "check"):
        if getattr(args, flag, False):
            argv.append("--" + flag.replace("_", "-"))
    old = sys.argv
    try:
        sys.argv = argv
        return run_accept()
    finally:
        sys.argv = old


def cmd_test_audit(args) -> int:
    from tools.test_audit import main as run_tests
    return run_tests()


def _print_report(rep: dict) -> None:
    roi = rep["roi"]
    lat = rep["latency_ms"]
    print("=" * 64)
    print(" LoL 小地图视觉识别 · 阶段一 运行报告")
    print("=" * 64)
    v = rep["video"]
    print(f" 视频      {Path(v['path']).name}  {v['width']}x{v['height']} @ {v['fps']}fps")
    print(f" 处理帧数  {rep['frames_processed']}   墙钟 {rep['wall_seconds']}s")
    print(f" 小地图    ({roi['x']},{roi['y']}) {roi['w']}x{roi['h']}  来源={roi['source']}"
          f"  置信={roi['score']}")
    print(f" 吞吐      core {rep['fps_core']} FPS   wall {rep['fps_wall']} FPS")
    print(f" 延迟(ms)  解码 {lat['decode']['mean']:.2f} | 检测 {lat['detect']['mean']:.2f}"
          f" (p95 {lat['detect']['p95']:.2f}) | 跟踪 {lat['post']['mean']:.2f}"
          f" | 整帧 {lat['frame_total']['mean']:.2f}")
    print(f" 轨迹      {rep['tracks_total']} 条 ID（后端 {rep['backend']}）")
    acc = rep.get("accuracy")
    if acc:
        print("-" * 64)
        print(f" 准确率    precision {acc['precision']:.3f}  recall {acc['recall']:.3f}"
              f"  F1 {acc['f1']:.3f}  队伍判定 {acc['team_accuracy']:.3f}")
        print(f" 定位误差  均值 {acc['mean_pos_err_px']} px  p95 {acc['p95_pos_err_px']} px"
              f"  (归一化 {acc['mean_pos_err_norm']})")
        print(f" 匹配      TP {acc['tp']}  FP {acc['fp']}  FN {acc['fn']}"
              f"   ID 切换率 {acc['id_switch_rate']:.3f}"
              f"   各队召回 {acc['per_team_recall']}")
    print(f" 指标文件  {rep.get('_metrics_path')}")
    print("=" * 64)


# --------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="LoL 纯视觉 AI 教练 · 阶段一：小地图识别（只读像素，不接触游戏进程）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen-test", help="生成带标注的合成测试录像")
    g.add_argument("--out", default="data/bench.mp4")
    g.add_argument("--gt", default="data/bench_gt.json")
    g.add_argument("--frames", type=int, default=450)
    g.add_argument("--fps", type=int, default=30)
    g.add_argument("--size", default="1920x1080")
    g.add_argument("--map", type=int, default=300, help="小地图边长(px)")
    g.add_argument("--seed", type=int, default=7)
    g.set_defaults(func=cmd_gen)

    r = sub.add_parser("run", help="跑识别管线 / 打开预览窗口")
    r.add_argument("--source", required=True, help="录像文件路径")
    r.add_argument("--config", default=None, help="JSON 配置覆盖")
    r.add_argument("--roi", default=None, help="固定小地图区域 x,y,w,h")
    r.add_argument("--roi-json", default=None, help="标定文件（python main.py calibrate 生成）")
    r.add_argument("--gt", default=None, help="ground truth JSON（给了就计算准确率）")
    r.add_argument("--save", default=None, help="把带 HUD 的结果写成视频")
    r.add_argument("--save-pred", action="store_true", help="保存逐帧识别结果为 JSON")
    r.add_argument("--csv", default=None, help="导出带 ID 的逐帧坐标 CSV")
    r.add_argument("--snapshot-every", type=int, default=0, help="每 N 帧存一张 PNG")
    r.add_argument("--max-frames", type=int, default=0)
    r.add_argument("--templates", default=None, help="英雄图标模板目录（可选）")
    r.add_argument("--match-px", type=float, default=12.0, help="准确率评估的匹配半径(px)")
    r.add_argument("--backend", choices=["ring", "color", "bg", "yolo", "fusion"], default=None)
    r.add_argument("--no-static", action="store_true", help="关闭静态图标抑制")
    r.add_argument("--device", default=None, help="auto|cpu|0（YOLO 后端）")
    r.add_argument("--show-full", action="store_true", help="同时显示整帧与 ROI 框")
    r.add_argument("--display", action=argparse.BooleanOptionalAction, default=True,
                   help="是否打开预览窗口")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("calibrate", help="交互标定小地图区域")
    c.add_argument("--source", required=True)
    c.add_argument("--config", default=None)
    c.add_argument("--out", default="config/roi.json")
    c.set_defaults(func=cmd_calibrate)

    a = sub.add_parser("accept", help="真实录像验收（稳定性/失败案例/多分辨率/复核表）")
    a.add_argument("--source", required=True)
    a.add_argument("--config", default=None)
    a.add_argument("--roi", default=None, help="固定小地图区域 x,y,w,h（不给则自动定位）")
    a.add_argument("--roi-json", default=None)
    a.add_argument("--backend", choices=["ring", "color", "bg", "yolo", "fusion"], default=None)
    a.add_argument("--stride", type=int, default=1, help="抽帧步长（跟踪评估建议 1）")
    a.add_argument("--start", type=float, default=0.0, help="起始秒（跳过客户端/BP 画面）")
    a.add_argument("--end", type=float, default=0.0, help="结束秒（0=到片尾）")
    a.add_argument("--max-frames", type=int, default=0)
    a.add_argument("--scales", default="720,900,1080,1440", help="多分辨率扫描的目标高度，逗号分隔")
    a.add_argument("--cases", type=int, default=12, help="导出失败案例数")
    a.add_argument("--review", type=int, default=0, help="导出 N 张均匀抽样的编号复核图")
    a.add_argument("--review-frames", default="", help="在指定帧号导出复核图，逗号分隔")
    a.add_argument("--dump-frames", action="store_true", help="落盘逐帧检出 JSON")
    a.add_argument("--labels", default=None, help="人工标注 JSON（配合 --review 使用）")
    a.add_argument("--no-static", action="store_true",
                   help="关闭静态图标抑制（用于对比实验）")
    a.add_argument("--out", default=None, help="输出目录（默认 out/accept）")
    a.set_defaults(func=cmd_accept)

    e = sub.add_parser("events", help="第二阶段：事件引擎离线回放，产出 events.csv")
    e.add_argument("--source", required=True, help="录像文件路径")
    e.add_argument("--config", default=None, help="JSON 配置覆盖")
    e.add_argument("--roi", default=None, help="固定小地图区域 x,y,w,h")
    e.add_argument("--roi-json", default=None, help="标定文件")
    e.add_argument("--backend", choices=["ring", "color", "bg", "yolo", "fusion"], default=None)
    e.add_argument("--start", type=float, default=0.0, help="起始秒（跳过非对局画面）")
    e.add_argument("--end", type=float, default=0.0, help="结束秒（0=到片尾）")
    e.add_argument("--max-frames", type=int, default=0)
    e.add_argument("--stride", type=int, default=1,
                   help="抽帧步长；>1 会拉长真实时间容差，事件评估建议保持 1")
    e.add_argument("--snap-events", type=int, default=0,
                   help="每种事件最多导出 N 张触发帧截图（验收用）")
    e.add_argument("--no-static", action="store_true", help="关闭静态图标抑制")
    e.add_argument("--no-phase-gate", action="store_true",
                   help="关闭「非对局画面对局闸门」（对比实验用）")
    e.add_argument("--emit-suppressed", action="store_true",
                   help="把被冷却压掉的事件也写进 CSV（默认不写，供分析用）")
    e.add_argument("--out", default=None, help="输出目录（默认 out/events）")
    e.set_defaults(func=cmd_events)

    h = sub.add_parser("hints", help="第三阶段：文字提示层（事件 → 保守准入 → 悬浮窗）")
    h.add_argument("--source", required=True, help="录像文件路径（--live 时忽略）")
    h.add_argument("--config", default=None, help="JSON 配置覆盖")
    h.add_argument("--roi", default=None)
    h.add_argument("--roi-json", default=None)
    h.add_argument("--backend", choices=["ring", "color", "bg", "yolo", "fusion"], default="ring",
                   help="默认 ring（阶段六实测精确率最高）")
    h.add_argument("--start", type=float, default=0.0)
    h.add_argument("--end", type=float, default=0.0)
    h.add_argument("--max-frames", type=int, default=0)
    h.add_argument("--stride", type=int, default=1)
    h.add_argument("--snap-events", type=int, default=0)
    h.add_argument("--no-static", action="store_true")
    h.add_argument("--no-phase-gate", action="store_true",
                   help="关闭「非对局画面对局闸门」（对比实验用）")
    h.add_argument("--emit-suppressed", action="store_true")
    h.add_argument("--out", default=None, help="输出目录（默认 out/hints/<视频名>）")
    h.add_argument("--no-window", action="store_true",
                   help="不弹真实悬浮窗，只产出证据图")
    h.add_argument("--max-hints", type=int, default=0, help="最多展示 N 条（0=全部）")
    h.add_argument("--evidence-dir", default=None, help="证据图目录（默认 <out>/evidence）")
    h.add_argument("--overlay-position", default=None,
                   choices=[None, "top-left", "top-right", "bottom-left",
                            "bottom-right", "custom"])
    h.add_argument("--overlay-opacity", type=float, default=None)
    h.add_argument("--overlay-font-size", type=int, default=None)
    h.add_argument("--overlay-duration-ms", type=int, default=None)
    h.add_argument("--live", action="store_true",
                   help="实时屏幕模式（默认关闭）。启用前必须确认游戏规则允许")
    h.add_argument("--confirm-rules-reviewed", action="store_true",
                   help="声明：我已确认当前游戏规则允许使用纯视觉辅助工具")
    h.add_argument("--live-fps", type=float, default=10.0)
    h.add_argument("--live-seconds", type=float, default=0.0, help="0=一直跑到 Ctrl+C")
    h.set_defaults(func=cmd_hints)

    th = sub.add_parser("test-hints", help="第三阶段：提示层独立单测")
    th.set_defaults(func=cmd_test_hints)

    tr = sub.add_parser("test-replay", help="第四阶段：对局闸门 / 悬浮窗过期单测")
    tr.set_defaults(func=lambda a: __import__(
        "tools.test_replay", fromlist=["main"]).main())

    rp = sub.add_parser("replay",
                        help="第四阶段：完整录像连续回放（提示随视频时间轴实时显示）")
    rp.add_argument("--source", required=True, help="录像文件路径")
    rp.add_argument("--config", default=None)
    rp.add_argument("--roi", default=None)
    rp.add_argument("--roi-json", default=None)
    rp.add_argument("--backend", choices=["ring", "color", "bg", "yolo", "fusion"], default="ring")
    rp.add_argument("--start", type=float, default=0.0, help="起始秒")
    rp.add_argument("--end", type=float, default=0.0, help="结束秒（0=到片尾）")
    rp.add_argument("--max-frames", type=int, default=0)
    rp.add_argument("--stride", type=int, default=1)
    rp.add_argument("--speed", type=float, default=1.0,
                    help="播放倍速（1.0=按视频时间轴实时；越大越快）")
    rp.add_argument("--repeat", type=int, default=1, help="循环播放次数（稳定性长跑用）")
    rp.add_argument("--min-seconds", type=float, default=0.0,
                    help="至少运行 N 秒（不足则自动重放，0=关闭）")
    rp.add_argument("--no-window", action="store_true", help="不弹悬浮窗（无头压测）")
    rp.add_argument("--no-display", action="store_true", help="不打开视频预览窗")
    rp.add_argument("--max-hints", type=int, default=0)
    rp.add_argument("--evidence-dir", default=None)
    rp.add_argument("--overlay-position", default=None,
                    choices=[None, "top-left", "top-right", "bottom-left",
                             "bottom-right", "custom"])
    rp.add_argument("--overlay-opacity", type=float, default=None)
    rp.add_argument("--overlay-font-size", type=int, default=None)
    rp.add_argument("--overlay-duration-ms", type=int, default=None)
    rp.add_argument("--monitor-interval", type=float, default=5.0,
                    help="资源采样间隔（秒）")
    rp.add_argument("--evidence-every", type=float, default=0.0,
                    help="每 N 秒截一张悬浮窗实景（长跑取证，0=关闭）")
    rp.add_argument("--out", default=None, help="输出目录（默认 out/replay/<视频名>）")
    rp.set_defaults(func=cmd_replay)

    d = sub.add_parser("doctor", help="检查环境 / GPU / 检测吞吐")
    d.set_defaults(func=cmd_doctor)

    s = sub.add_parser("selftest", help="端到端自检（生成小样本并校验指标）")
    s.add_argument("--frames", type=int, default=120)
    s.set_defaults(func=cmd_selftest)

    t = sub.add_parser("test-events", help="阶段二：事件引擎独立单测（20 用例）")
    t.set_defaults(func=cmd_test_events)

    av = sub.add_parser(
        "accept-vanish",
        help="阶段五：消失事件离线验收（召唤师峡谷 / 极地大乱斗）")
    av.add_argument("--source", default=None, help="录像路径")
    av.add_argument("--map", default="aram",
                    help="地图类型：sr（召唤师峡谷）/ aram（极地大乱斗）")
    av.add_argument("--out", default=None, help="输出目录")
    av.add_argument("--events-json", default=None, help="复用已有事件报告")
    av.add_argument("--config", default=None)
    av.add_argument("--backend", default=None)
    av.add_argument("--roi", default=None)
    av.add_argument("--roi-json", default=None)
    av.add_argument("--start", type=float, default=0.0)
    av.add_argument("--end", type=float, default=0.0)
    av.add_argument("--max-frames", type=int, default=0)
    av.add_argument("--no-static", action="store_true")
    av.add_argument("--no-phase-gate", action="store_true")
    av.add_argument("--check", action="store_true", help="只做就绪自检，不跑视频")
    av.set_defaults(func=cmd_accept_vanish)

    ta = sub.add_parser("test-audit", help="阶段五：消失事件审计脚本回归测试")
    ta.set_defaults(func=cmd_test_audit)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
