"""消失事件审计脚本的回归测试（阶段五）。

设计原则：
1. 核心缺陷用**纯函数**锁死——采样键命名空间、判定门槛、帧号折算，
   全部不碰视频，毫秒级跑完，失败时能定位到具体规则。
2. 第一条用例刻意复现旧实现的键冲突（``p:3`` 与 ``s:3`` 压成同一个键），
   保证「修好了」这件事本身有回归保护：有人把键改回裸整数，这里立刻红。
3. 末尾一条端到端用例用合成录像跑真链路（检测 → 事件 → 审计），只断言
   「起点带必有图标」这一条——它正是键冲突的必然结果（present 读到扫描带
   的未来帧，图标早已消失，于是每条事件都被判成空地误检）。

跑法：``python tools/test_audit.py``（退出码 0 = 全过）
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.audit_vanish_v2 import (  # noqa: E402
    EMIT_MS, KIND_PRESENT, KIND_SCAN, SCAN_STEP_MS, SUSTAIN_MS,
    TOL_RATIO, frame_of, merge_summaries, needed_frames, sample_offsets,
    summarise, verdict_of, wilson,
)

_fail = 0
_total = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global _fail, _total
    _total += 1
    if cond:
        print(f"  PASS  {name}")
    else:
        _fail += 1
        print(f"  FAIL  {name}  {detail}")


def eq(name: str, got, want, detail: str = "") -> None:
    check(name, got == want, f"got={got!r} want={want!r} {detail}")


# ---------------------------------------------------------------- 键冲突

def test_key_collision():
    """旧实现把 present/scan 的采样序号压成同一个整数键，互相覆盖。"""
    print("\n[1] 采样键冲突（本次修复的核心缺陷）")

    # 旧写法：int(tag.split(":")[1])
    old = {}
    old[(0, int("p:3".split(":")[1]))] = True     # present 第 3 点在图标上
    old[(0, int("s:3".split(":")[1]))] = False    # 扫描第 3 点图标已消失，覆盖
    eq("旧写法：p:3 与 s:3 落在同一个键", old[(0, 3)], False,
       "这正是 bug：present 被扫描带静默覆盖")

    # 新写法：按 (event, kind, k) 分命名空间
    new = {}
    new[(0, "p", 3)] = True
    new[(0, "s", 3)] = False
    check("新写法：两个键互不影响",
          new[(0, "p", 3)] is True and new[(0, "s", 3)] is False)

    # 语义后果：图标在起点可见、2.5 秒后才回来 → 应判 tp
    present = [True] * 9
    scan = [True] + [False] * 24 + [True] + [False] * 6   # 第 25 点（2500ms）回来
    v, pc, reappear = verdict_of(present, scan)
    eq("起点可见 + 2.5s 复现 → tp", v, "tp")
    eq("present 计数正确", pc, 9)
    eq("复现时刻正确", reappear, 25 * SCAN_STEP_MS)

    # 旧写法按键覆盖的**真实后果**：present 的 p:0..p:8 全都落在 last_seen 之前，
    # 而 s:0..s:8 落在之后，后写的 scan 值把 present 整段顶掉。于是
    # 「起点带有没有图标」实际变成「消失后 0~800ms 有没有图标」。
    def old_pack(p_hits, s_hits):
        h = {}
        for k in range(len(p_hits)):
            h[k] = p_hits[k]          # 先写 present（帧号更早）
        for k in range(len(s_hits)):
            h[k] = s_hits[k]          # 后写 scan（帧号更晚）→ 覆盖同号键
        return h

    old = old_pack(present, scan)
    eq("旧写法：present 被扫描带顶掉，只剩 last_seen 那 1 帧",
       sum(1 for k in range(9) if old[k]), 1)
    eq("新写法：present 完整保留 9 帧", sum(1 for v in present if v), 9)

    # 误判路径：图标在 -200~-100ms 还看得见（真实最后可见），但 last_seen 那一帧
    # 检测漏了（正是 vanish 事件最常见的成因）。新写法知道「刚还在」，判 tp；
    # 旧写法只看未来帧，全 0 → 把真消失判成空地误检。
    p_edge = [True] * 9
    s_gone = [False] * 31
    old2 = old_pack(p_edge, s_gone)
    old_present = sum(1 for k in range(9) if old2[k])
    eq("旧写法读出的 present 为 0", old_present, 0)
    eq("旧写法把真消失判成空地误检",
       verdict_of([bool(old_present)] * 9, s_gone)[0], "fp_empty")
    eq("新写法对同一数据判 tp", verdict_of(p_edge, s_gone)[0], "tp")


def test_sample_layout():
    print("\n[2] 采样布局与帧号折算")
    offs = sample_offsets()
    kinds = [k for k, _, _ in offs]
    eq("present 采样数", kinds.count(KIND_PRESENT), 9)
    eq("scan 采样数", kinds.count(KIND_SCAN), 31)
    eq("采样键全局唯一", len({(k, i) for k, i, _ in offs}), len(offs))
    eq("present 起点偏移", offs[0][2], -200.0)
    eq("present 末点偏移", offs[8][2], 100.0)
    eq("scan 首点即 last_seen", offs[9][2], 0.0)
    eq("scan 末点覆盖 3s", offs[-1][2], 3000.0)

    nf = needed_frames(1000.0, 30.0)
    eq("p:0 帧号（-200ms）", nf[(KIND_PRESENT, 0)], 24)
    eq("s:0 帧号（last_seen 本身）", nf[(KIND_SCAN, 0)], 30)
    check("p:3 与 s:3 不再是同一帧",
          nf[(KIND_PRESENT, 3)] != nf[(KIND_SCAN, 3)],
          f"{nf[(KIND_PRESENT, 3)]} vs {nf[(KIND_SCAN, 3)]}")
    eq("负偏移不出界", frame_of(100.0, -200.0, 30.0), 0)


def test_verdict_thresholds():
    print("\n[3] 判定门槛")
    ok = [True] * 9
    # scan[0] 是 last_seen 本身，为 True 不代表「回来」
    eq("last_seen 本身有图标不算复现",
       verdict_of(ok, [True] + [False] * 30)[0], "tp")
    eq("400ms 复现 → fp_short",
       verdict_of(ok, [True] + [False] * 3 + [True] + [False] * 26)[0], "fp_short")
    eq("700ms 边界 → fp_short（含等号）",
       verdict_of(ok, [True] + [False] * 6 + [True] + [False] * 23)[0], "fp_short")
    eq("800ms 复现 → fp_flicker",
       verdict_of(ok, [True] + [False] * 7 + [True] + [False] * 22)[0], "fp_flicker")
    eq("2000ms 边界 → fp_flicker（含等号）",
       verdict_of(ok, [True] + [False] * 19 + [True] + [False] * 10)[0], "fp_flicker")
    eq("2100ms 复现 → tp",
       verdict_of(ok, [True] + [False] * 20 + [True] + [False] * 9)[0], "tp")
    eq("3s 内不再出现 → tp", verdict_of(ok, [False] * 31)[0], "tp")
    eq("起点整带无图标 → fp_empty",
       verdict_of([False] * 9, [True] * 31)[0], "fp_empty")
    eq("起点只有 1/9 命中仍算有图标",
       verdict_of([False] * 8 + [True], [False] * 31)[0], "tp")
    eq("EMIT 与 SUSTAIN 配置未漂移", (EMIT_MS, SUSTAIN_MS), (700.0, 2000.0))


def test_missing_video_samples():
    print("\n[3b] 缺帧/截断：未知不等于没有图标")
    ok = [True] * 9
    eq("完整 3 秒缺席仍是 TP", verdict_of(ok, [False] * 31)[0], "tp")
    truncated = [True] + [False] * 5 + [None] + [False] * 24
    eq("扫描带缺帧不得判 TP", verdict_of(ok, truncated)[0], "invalid_video")
    tail_unknown = [True] + [False] * 20 + [None] * 10
    eq("尾部截断不得判 TP", verdict_of(ok, tail_unknown)[0], "invalid_video")
    unknown_present = [None] + [False] * 8
    eq("起点带缺帧不得判空地", verdict_of(unknown_present, [False] * 31)[0],
       "invalid_video")
    one_known_present = [None] + [False] * 7 + [True]
    eq("起点带已明确命中时允许继续审计",
       verdict_of(one_known_present, [False] * 31)[0], "tp")
    early_return = [True, False, True] + [None] * 28
    eq("已完整看到 100ms 复现，尾部缺失仍是 FP",
       verdict_of(ok, early_return)[0], "fp_short")
    unknown_before_return = [True, None, False, True] + [False] * 27
    eq("复现前有未知帧，不能声称首次复现时刻",
       verdict_of(ok, unknown_before_return)[0], "invalid_video")
    v, _, reappear = verdict_of(ok, tail_unknown)
    eq("不可判定条目不保留伪复现时刻", (v, reappear), ("invalid_video", None))


def test_stats():
    print("\n[4] 汇总与置信区间")
    rows = [{"event_id": i, "verdict": "tp"} for i in range(30)] + \
           [{"event_id": 30 + i, "verdict": "fp_empty"} for i in range(70)]
    s = summarise(rows)
    eq("样本量", s["n"], 100)
    eq("精确率", s["precision"], 0.3)
    lo, hi = s["ci95"]
    check("Wilson 区间包住点估计", lo < 0.3 < hi, f"[{lo},{hi}]")
    lo2, hi2 = wilson(0, 0)
    eq("空样本不除零", (lo2, hi2), (0.0, 0.0))
    sub = summarise(rows, {0})
    eq("按展示集合过滤", sub["n"], 1)

    with_invalid = rows + [{"event_id": 100, "verdict": "invalid_video"}]
    si = summarise(with_invalid)
    eq("缺帧条目保留在审计总数", si["total"], 101)
    eq("缺帧条目不进入精确率分母", si["n"], 100)
    eq("缺帧不计 TP", si["tp"], 30)
    eq("缺帧不稀释精确率", si["precision"], 0.3)

    # 两段录像都从 event_id=1 开始编号。旧合计把 ID 做全集后再过滤拼接行，
    # 会把另一段同号但未展示的事件也纳进来（258/221 的错误来源）。
    a = [{"event_id": 1, "verdict": "tp"},
         {"event_id": 2, "verdict": "fp_empty"}]
    b = [{"event_id": 1, "verdict": "fp_empty"},
         {"event_id": 2, "verdict": "tp"}]
    sa, sb = summarise(a, {1}), summarise(b, {2})
    merged = merge_summaries([sa, sb])
    eq("跨录像同号 ID 合计展示样本", merged["n"], 2)
    eq("跨录像同号 ID 合计 TP", merged["tp"], 2)
    old_global = summarise(a + b, {1, 2})
    eq("复现旧合计会错误纳入 4 条", old_global["n"], 4)
    check("新合计不按全局 ID 过滤", merged["n"] != old_global["n"])
    raw_merged = merge_summaries([summarise(a), summarise(b)])
    eq("原始事件合计同样按分段求和", raw_merged["total"], 4)
    eq("原始 TP 合计", raw_merged["tp"], 2)


# ---------------------------------------------------------------- 端到端

def test_end_to_end():
    """合成录像 + 构造事件，跑真实的采样/归一化/检测链。

    旧实现因为键冲突，present 永远读到「扫描带前 9 帧」——那是 last_seen
    之后 0~800ms，图标早已消失，于是每条事件都被判 fp_empty。这里挑一个
    **确实检出敌方图标**的帧构造事件，断言 present_frames > 0，正是该缺陷
    的直接反证。同时用该帧的 ROI 尺寸换算坐标，覆盖归一化修复。
    """
    print("\n[5] 端到端（合成录像 → 采样 → 检测 → 判定）")
    import cv2
    from tools.make_synthetic import make_synthetic
    from lolcoach.capture import resolve_roi
    from lolcoach.config import load_config
    from lolcoach.detector import build_detector
    from tools.audit_vanish_v2 import audit

    tmp = Path(tempfile.mkdtemp(prefix="audittest_"))
    vid = tmp / "syn.mp4"
    gt = tmp / "syn_gt.json"
    make_synthetic(str(vid), str(gt), frames=120, fps=30, size=(1280, 720),
                   map_size=250, seed=11, n_enemy=4, n_ally=2)

    cfg = load_config(None)
    cfg["detector"]["backend"] = "ring"
    det = build_detector(cfg)

    # 逐帧找一个「连续 9 帧都能查到同一敌方图标」的帧：起点带才可能全命中
    cap = cv2.VideoCapture(str(vid))
    series = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        roi = resolve_roi(fr, cfg, None, None)
        en = [(d.x, d.y) for d in det.detect(roi.crop(fr)) if d.team == "enemy"]
        series.append((roi.w, roi.h, en))
    cap.release()

    probe = None
    for f in range(10, len(series) - 40):
        w, h, en = series[f]
        if not en:
            continue
        x, y = en[0]
        stable = all(
            any(((px - x) ** 2 + (py - y) ** 2) ** 0.5 <= 0.03 * max(1, series[k][0])
                for px, py in series[k][2])
            for k in range(f - 6, f + 4)
        )
        if stable:
            probe = (f, w, h, x, y)
            break

    check("找到稳定的敌方图标帧", probe is not None, f"frames={len(series)}")
    if probe is None:
        return
    f, w, h, x, y = probe

    ej = tmp / "events.json"
    ev = {
        "event_id": 1, "type": "vanish", "team": "enemy", "slot_id": 1,
        "frame": f + 21, "t_ms": (f + 21) * 1000.0 / 30.0,
        "t_start_ms": 0.0, "t_end_ms": (f + 21) * 1000.0 / 30.0,
        "duration_ms": 1000.0, "pos_basis": "last_seen",
        "x": round(x, 1), "y": round(y, 1), "x_norm": round(x / w, 4),
        "y_norm": round(y / h, 4), "world_x": None, "world_y": None,
        "zone": "中路", "last_seen_t_ms": f * 1000.0 / 30.0,
        "age_since_last_seen_ms": 700.0, "confidence": 0.9,
        "visible_frames": 30, "visible_ratio": 1.0, "gap_max_ms": 700.0,
        "episodes": 1, "track_ids": "[1]", "suppressed": False, "note": "",
    }
    ej.write_text(json.dumps({"events": [ev]}, ensure_ascii=False), encoding="utf-8")

    r = audit(ej, str(vid))
    row = r["rows"][0]
    check("起点带命中（键冲突会使之为 0）", row["present_frames"] > 0,
          f"present={row['present_frames']} verdict={row['verdict']}")
    eq("参考 ROI 取自事件帧", tuple(row["ref_roi"]), (int(w), int(h)))
    check("判定不是空地误检", row["verdict"] != "fp_empty", str(row))
    check("容差在合理区间", 0.02 <= TOL_RATIO <= 0.10, f"{TOL_RATIO:.4f}")

    # 同一事件、同一位置，只把录像裁到 last_seen 帧为止（之后一帧都不剩）。
    # 旧实现把之后所有读不到的帧写成 False，于是得到 TP；新实现必须明确剔除。
    # 注意不能裁到 last_seen+3 帧：那条事件的图标其实没动，+100ms 采样仍可读，
    # 按规则会得到「完整观察到 100ms 复现」的 fp_short——那是合法判定，测不到
    # 截断路径。
    trunc = tmp / "truncated.mp4"
    src = cv2.VideoCapture(str(vid))
    width = int(src.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(src.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(trunc), cv2.VideoWriter_fourcc(*"mp4v"),
                             30.0, (width, height))
    for _ in range(f + 1):
        okf, frame = src.read()
        if not okf:
            break
        writer.write(frame)
    writer.release()
    src.release()
    rt = audit(ej, str(trunc))
    tr = rt["rows"][0]
    eq("截断录像不能判为正确消失", tr["verdict"], "invalid_video")
    check("截断条目有缺失采样证据", tr["missing_samples"] > 0, str(tr))
    st = summarise(rt["rows"])
    eq("截断条目从精确率分母剔除", st["n"], 0)
    eq("截断条目仍保留在审计总数", st["total"], 1)
    eq("截断不再贡献 TP", st["tp"], 0)
    eq("记录实际解码帧数", rt["video_audit"]["decoded_frames"], f + 1)


def test_note_suppression():
    """退出对局/片尾的收尾事件必须进旁表，且 note 不重复拼接。"""
    print("\n[6] 收尾事件的抑制语义")
    from lolcoach.events import EventEngine

    class T:
        __slots__ = ("tid", "team", "x", "y", "conf")

        def __init__(self, tid, team, x, y):
            self.tid, self.team, self.x, self.y, self.conf = tid, team, x, y, 0.9

    eng = EventEngine({"events": {"appear_min_visible_frames": 3,
                                  "appear_min_duration_ms": 100,
                                  "cooldown_ms": {"vanish": 0, "move": 0, "appear": 0},
                                  "burst_max": 99}}, 320, 320, 30.0)
    for i in range(10):
        eng.update([T(1, "enemy", 100.0, 100.0)], i)
    n = len(eng.events())
    held = eng.flush(note="video_end", suppress=True)
    eq("收尾事件不进事件流", len(eng.events()), n)
    eq("收尾事件不返回给调用方", held, [])
    sup = [e for e in eng._suppressed if e["type"] == "vanish"]
    eq("收尾事件收进旁表", len(sup), 1)
    eq("note 不重复拼接", sup[0]["note"], "video_end", repr(sup[0]["note"]))
    eq("统计计数", eng.summary()["suppressed_video_end"], 1)

    # 观察窗撤销：窗口内的 vanish 应被撤出事件流
    eng2 = EventEngine({"events": {"appear_min_visible_frames": 3,
                                   "appear_min_duration_ms": 100,
                                   "cooldown_ms": {"vanish": 0, "move": 0, "appear": 0},
                                   "burst_max": 99,
                                   "vanish_gap_ms": 100}}, 320, 320, 30.0)
    for i in range(10):
        eng2.update([T(1, "enemy", 100.0, 100.0)], i)
    eng2.begin_phase_exit(9 * 1000.0 / 30.0)
    for i in range(10, 30):          # 检测中断 → 700ms 后判消失
        eng2.update([], i)
    n_vanish = sum(1 for e in eng2.events() if e["type"] == "vanish")
    eq("观察窗内照常产生 vanish", n_vanish, 1)
    retracted = eng2.retract_phase_exit()
    eq("确认退出后撤销 1 条", retracted, 1)
    eq("事件流里不再有伪消失",
       sum(1 for e in eng2.events() if e["type"] == "vanish"), 0)
    eq("撤销计数", eng2.summary()["retracted_phase_exit"], 1)
    held2 = [e for e in eng2._suppressed if "phase_exit" in str(e["note"])]
    eq("撤销的事件进旁表并标 phase_exit", len(held2), 1)

    # 误判恢复：cancel 之后事件应保留
    eng3 = EventEngine({"events": {"appear_min_visible_frames": 3,
                                   "appear_min_duration_ms": 100,
                                   "cooldown_ms": {"vanish": 0, "move": 0, "appear": 0},
                                   "burst_max": 99,
                                   "vanish_gap_ms": 100}}, 320, 320, 30.0)
    for i in range(10):
        eng3.update([T(1, "enemy", 100.0, 100.0)], i)
    eng3.begin_phase_exit(9 * 1000.0 / 30.0)
    for i in range(10, 30):
        eng3.update([], i)
    eng3.cancel_phase_exit()
    eq("闸门恢复后事件保留",
       sum(1 for e in eng3.events() if e["type"] == "vanish"), 1)
    eq("未撤销时计数为 0", eng3.retract_phase_exit(), 0)


def test_sr_channel():
    """SR 离线验收通道端到端：合成素材代替缺失的峡谷录像，验证整条链路。

    这条用例的意义不是「SR 精度如何」，而是「SR 素材一到就能直接跑」：
    profile 解析、事件回放、审计、分区统计、报告落盘全部走通。
    """
    print("\n[7] 召唤师峡谷验收通道（合成素材代跑）")
    from tools.make_synthetic import make_synthetic
    import tools.vanish_acceptance as va

    tmp = Path(tempfile.mkdtemp(prefix="srtest_"))
    vid = tmp / "syn_sr.mp4"
    # 450 帧（15s）才够攒出中途消失：更短的合成片段只有片尾收尾事件
    make_synthetic(str(vid), str(tmp / "gt.json"), frames=450, fps=30,
                   size=(1280, 720), map_size=250, seed=7)

    out = tmp / "acc"
    argv = ["vanish_acceptance.py", "--source", str(vid), "--map", "sr",
            "--out", str(out), "--no-phase-gate", "--max-frames", "450"]
    old = sys.argv
    try:
        sys.argv = argv
        code = va.main()
    finally:
        sys.argv = old
    eq("退出码", code, 0)

    rj = out / "report.json"
    check("报告已落盘", rj.exists())
    if not rj.exists():
        return
    rep = json.loads(rj.read_text(encoding="utf-8"))
    eq("地图 profile", rep["map"]["key"], "sr")
    check("SR 标记为有迷雾", rep["map"]["has_fog"] is True)
    check("分区统计非空", len(rep["zones"]) > 0, f"{list(rep['zones'])}")
    eq("原始/展示两套口径都在", set(rep["summary"]), {"raw", "shown"})
    check("产生了敌方消失事件", rep["vanish_total"] > 0, f"{rep['vanish_total']}")
    check("审计总数与事件数一致",
          rep["summary"]["raw"]["total"] == rep["vanish_total"],
          f"{rep['summary']['raw']['total']} vs {rep['vanish_total']}")
    check("可判定数 + 缺帧剔除数 = 审计总数",
          rep["summary"]["raw"]["n"] + rep["summary"]["raw"]["invalid_video"]
          == rep["summary"]["raw"]["total"])
    check("片尾收尾事件已被抑制（不进事件流）",
          (rep["engine"].get("suppressed_video_end") or 0) > 0,
          f"{rep['engine']}")
    check("Markdown 报告已生成", (out / "report.md").exists())

    # 未知地图必须报错，不能静默按默认参数跑
    from lolcoach.maps import profile
    try:
        profile("nope")
        check("未知地图被拒绝", False)
    except ValueError:
        check("未知地图被拒绝", True)


def main() -> int:
    test_key_collision()
    test_sample_layout()
    test_verdict_thresholds()
    test_missing_video_samples()
    test_stats()
    if "--no-e2e" not in sys.argv:
        test_end_to_end()
    test_note_suppression()
    if "--no-e2e" not in sys.argv:
        test_sr_channel()
    print("\n" + "=" * 60)
    print(f" 审计回归：{_total - _fail}/{_total} 通过")
    print("=" * 60)
    return 0 if _fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
