"""双后端融合检测器（FusionDetector）的回归测试（阶段六）。

设计原则：
1. 融合的合并/加权/去重/队别规则全部在纯函数层面锁死（不碰视频），
   失败时能定位到具体规则，而不是「融合效果变差了」这种无法定位的结论。
2. 用合成素材做端到端冒烟：断言 fusion 的召回不低于任一单后端，
   且 fusion 输出结构与单后端一致（对下游 tracker 透明）。

跑法：``python tools/test_fusion.py``（退出码 0 = 全过）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lolcoach.detector import Detection, FusionDetector          # noqa: E402

PASS = FAIL = 0
FAILED: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok  {name}")
    else:
        FAIL += 1
        FAILED.append(name)
        print(f"  FAIL {name}  {detail}")


def _d(x, y, team="enemy", conf=0.9, r=10.0):
    return Detection(float(x), float(y), float(r), team, float(conf))


def _make_det():
    """构造一个只用于测 _fuse 纯逻辑的 FusionDetector（不真正实例化 ring/bg）。"""
    det = object.__new__(FusionDetector)
    det.merge_ratio = 1.15
    det.ring_only_conf = 0.60
    det.bg_only_conf = 0.55
    det.match_conf_floor = 0.55
    det.team_mismatch_keep_stronger = True
    det.final_nms_ratio = 0.95
    det.stats = {"frames": 0, "ring": 0, "bg": 0, "merged": 0,
                 "ring_only": 0, "bg_only": 0, "team_mismatch": 0, "dedup": 0}
    return det


def test_merge_and_weighting():
    print("\n[1] 并集合并 + 置信度加权中心")
    det = _make_det()
    roi = np.zeros((300, 300, 3), np.uint8)
    # 同一英雄：ring 报 (100,100) conf 0.8，bg 报 (103,102) conf 0.6 → 合并
    ring = [_d(100, 100, conf=0.8), _d(200, 200, conf=0.9)]
    bg = [_d(103, 102, conf=0.6)]
    out = det._fuse(ring, bg, roi)
    check("两后端对同一英雄合并为 1 条", len(out) == 2, f"got {len(out)}")
    # 加权中心应偏向 ring（conf 更高）：x ≈ (0.8*100+0.6*103)/1.4 = 101.29
    merged = [d for d in out if abs(d.x - 101) < 2 and abs(d.y - 101) < 2]
    check("合并中心按置信度加权", len(merged) == 1,
          f"merged center x={merged[0].x:.2f} y={merged[0].y:.2f}" if merged else "none")
    check("合并置信度不低于下限", all(d.conf >= 0.55 for d in out))
    check("合并计入 stats.merged", det.stats["merged"] == 1)


def test_ring_only_backfill():
    print("\n[2] BG 短时丢检由 ring 补回")
    det = _make_det()
    roi = np.zeros((300, 300, 3), np.uint8)
    # ring 报 3 个（含 1 个高置信、1 个低置信），bg 只报 1 个（丢检 2 个）
    ring = [_d(100, 100, conf=0.95), _d(150, 150, conf=0.90), _d(250, 250, conf=0.40)]
    bg = [_d(100, 100, conf=0.90)]
    out = det._fuse(ring, bg, roi)
    ids = [(round(d.x), round(d.y)) for d in out]
    check("高置信 ring 单独报被保留（补回丢检）", (150, 150) in ids, f"{ids}")
    check("低置信 ring 单独报被挡掉", (250, 250) not in ids, f"{ids}")
    check("合并去重后总数正确", len(out) == 2, f"got {len(out)}")


def test_bg_only_keep():
    print("\n[3] BG 单独报（抗静态装饰）")
    det = _make_det()
    roi = np.zeros((300, 300, 3), np.uint8)
    ring = [_d(100, 100, conf=0.95)]
    bg = [_d(100, 100, conf=0.90), _d(220, 220, conf=0.70)]
    out = det._fuse(ring, bg, roi)
    ids = [(round(d.x), round(d.y)) for d in out]
    check("bg 高置信单独报被保留", (220, 220) in ids, f"{ids}")
    check("总条数正确", len(out) == 2)


def test_team_mismatch():
    print("\n[4] 队色冲突时保留置信度更高方（不双队重复上报）")
    det = _make_det()
    roi = np.zeros((300, 300, 3), np.uint8)
    # ring 说是 enemy（conf 0.9），bg 说是 ally（conf 0.7），同一位置。
    # 修复后：不合并，但最终 NMS 只保留置信度更高的 enemy，杜绝双队重复。
    ring = [_d(100, 100, team="enemy", conf=0.9)]
    bg = [_d(100, 100, team="ally", conf=0.7)]
    out = det._fuse(ring, bg, roi)
    check("队色冲突合并为 1 条", len(out) == 1, f"got {len(out)}")
    check("保留置信度更高的 enemy", out[0].team == "enemy",
          f"team={out[0].team} conf={out[0].conf:.2f}")
    check("去重计数正确", det.stats["dedup"] == 1, f"dedup={det.stats['dedup']}")
    # 反向：bg 更强则保留 bg 的队别
    det2 = _make_det()
    ring2 = [_d(100, 100, team="enemy", conf=0.5)]
    bg2 = [_d(100, 100, team="ally", conf=0.9)]
    out2 = det2._fuse(ring2, bg2, roi)
    check("冲突时保留更强方（bg=ally）",
          len(out2) == 1 and out2[0].team == "ally",
          f"out2={[(d.team, d.conf) for d in out2]}")


def test_duplicate_dedup():
    print("\n[5] 三路合并后的重复检测与队色冲突消除")
    det = _make_det()
    roi = np.zeros((300, 300, 3), np.uint8)
    # r_typ = 0.03 * 300 = 9；merge gate = 1.15*9 = 10.35；final gate = 0.95*9 = 8.55
    # 队色冲突场景：同一位置 ring 判 enemy、bg 判 ally，主匹配因队别不一致跳过
    # 合并，残留两枚中心贴近（距 6 < final gate）但队别不同的检测 → 最终 NMS
    # 应只保留置信度更高方，且不产生双队重复。
    ring = [_d(100, 100, team="enemy", conf=0.80, r=9.0)]
    bg = [_d(106, 100, team="ally", conf=0.70, r=9.0)]
    out = det._fuse(ring, bg, roi)
    check("队色冲突的贴近两条去重为 1 条", len(out) == 1,
          f"got {len(out)} {[(round(d.x),round(d.y),d.team,d.conf) for d in out]}")
    check("去重后保留置信度更高的 enemy", out[0].team == "enemy" and out[0].conf == 0.80,
          f"team={out[0].team} conf={out[0].conf}")
    check("去重计数正确", det.stats["dedup"] == 1, f"dedup={det.stats['dedup']}")
    # 两个不同英雄中心距 20 > final gate 8.55，不应被误删
    det3 = _make_det()
    ring3 = [_d(100, 100, conf=0.80, r=9.0), _d(120, 100, conf=0.75, r=9.0)]
    bg3 = []
    out3 = det3._fuse(ring3, bg3, roi)
    check("两个真英雄不被误合并", len(out3) == 2, f"got {len(out3)}")


def test_backend_registration():
    print("\n[6] backend 注册与默认值")
    from lolcoach.config import load_config
    from lolcoach.detector import build_detector
    cfg = load_config(None)
    cfg["detector"]["backend"] = "fusion"
    det = build_detector(cfg)
    check("build_detector 返回 FusionDetector", isinstance(det, FusionDetector))
    check("fusion 配置段存在且有默认值",
          cfg["detector"]["fusion"]["merge_ratio"] == 1.15)
    check("final_nms_ratio 默认值存在",
          cfg["detector"]["fusion"]["final_nms_ratio"] == 0.95)
    check("summary 带 backend 标记", det.summary()["backend"] == "fusion")


def test_end_to_end_recall():
    print("\n[7] 端到端：合成素材上 fusion 召回不低于任一单后端")
    try:
        import cv2
        from tools.make_synthetic import make_synthetic
        from lolcoach.config import load_config
        from lolcoach.capture import resolve_roi
        from lolcoach.detector import build_detector
    except Exception as exc:
        print(f"  skip  {exc}")
        return

    import tempfile, json
    tmp = Path(tempfile.mkdtemp(prefix="fusion_"))
    vid = tmp / "syn.mp4"
    gt = tmp / "gt.json"
    make_synthetic(str(vid), str(gt), frames=450, fps=30, size=(1280, 720),
                   map_size=250, seed=7, n_enemy=4, n_ally=2)

    from lolcoach.metrics import evaluate
    cfg = load_config(None)
    cap = cv2.VideoCapture(str(vid))
    ok, fr = cap.read()
    roi = resolve_roi(fr, cfg, None, None)

    dets = {}
    for b in ["ring", "bg", "fusion"]:
        c = load_config(None)
        c["detector"]["backend"] = b
        dets[b] = build_detector(c)

    gt_data = json.loads(gt.read_text(encoding="utf-8"))
    preds = {b: {} for b in dets}
    cap = cv2.VideoCapture(str(vid))
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        crop = roi.crop(fr)
        for b, d in dets.items():
            dd = d.detect(crop)
            preds[b][idx] = [{**x.to_dict(), "x": round(roi.x + x.x, 2),
                              "y": round(roi.y + x.y, 2)} for x in dd]
        idx += 1
    cap.release()

    results = {b: evaluate(gt_data, p, 20, gt_data.get("map_size"))
               for b, p in preds.items()}
    for b, r in results.items():
        print(f"    {b:7s} recall={r['recall']:.3f} precision={r['precision']:.3f}")
    fr_ = results["fusion"]["recall"]
    check("fusion 召回 >= ring", fr_ >= results["ring"]["recall"],
          f"fusion={fr_} ring={results['ring']['recall']}")
    check("fusion 召回 >= bg", fr_ >= results["bg"]["recall"],
          f"fusion={fr_} bg={results['bg']['recall']}")


def main() -> int:
    print("=" * 62)
    print(" 双后端融合检测器回归（阶段六）")
    print("=" * 62)
    test_merge_and_weighting()
    test_ring_only_backfill()
    test_bg_only_keep()
    test_team_mismatch()
    test_duplicate_dedup()
    test_backend_registration()
    test_end_to_end_recall()
    print("-" * 62)
    print(f" 通过 {PASS} / {PASS + FAIL}")
    if FAILED:
        print(" 失败用例: " + ", ".join(FAILED))
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
