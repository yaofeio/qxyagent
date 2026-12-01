# -*- coding: utf-8 -*-
"""发情鉴定与配种窗口
=========================================================

母羊发情时活动量显著上升，项圈活动量曲线是低成本、可规模化的判断依据。

判定逻辑
--------
1. 基线：取活动量序列的中位数（对突增不敏感，比均值稳健）
2. 抬升：连续 ≥2 个采样点超过基线 1.8 倍，且峰值 ≥2.5 倍 → 判定发情
3. 持续时长：抬升段时长落在 6~36 小时为典型发情
4. 概率：由峰值倍数与持续时长加权，0~1
5. 配种窗口：以抬升起点为发情开始，建议 12~24 小时后配种（排卵前后）
"""
from __future__ import annotations

import statistics
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from src import livestock_store as LS

PEAK_RATIO = 2.5
RISE_RATIO = 1.8
MIN_SPIKE_POINTS = 2


def _parse_ts(s: str) -> Optional[datetime]:
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(s)[:19], fmt)
        except ValueError:
            continue
    return None


def detect(series: List[Dict]) -> Dict:
    """基于活动量序列判定是否发情。series: [{"ts","value"}, ...] 升序。"""
    vals = [float(x["value"]) for x in series if x.get("value") is not None]
    if len(vals) < 6:
        return {"ok": False, "message": "活动量序列不足 6 个点，无法判定"}

    base = statistics.median(vals)
    if base <= 0:
        return {"ok": False, "message": "活动量基线异常"}

    peak = max(vals)
    peak_ratio = peak / base
    idx = vals.index(peak)

    # 从峰值向两侧扩展抬升段
    lo = idx
    while lo > 0 and vals[lo - 1] >= base * RISE_RATIO:
        lo -= 1
    hi = idx
    while hi < len(vals) - 1 and vals[hi + 1] >= base * RISE_RATIO:
        hi += 1
    spike_points = hi - lo + 1

    is_estrus = peak_ratio >= PEAK_RATIO and spike_points >= MIN_SPIKE_POINTS
    prob = 0.0
    if is_estrus:
        prob = min(0.95, 0.45 + 0.15 * (peak_ratio - PEAK_RATIO) + 0.03 * spike_points)

    result = {
        "ok": True, "is_estrus": bool(is_estrus), "probability": round(prob, 2),
        "baseline": round(base, 1), "peak": round(peak, 1),
        "peak_ratio": round(peak_ratio, 2), "spike_points": spike_points,
        "message": "判定为发情" if is_estrus else "未检测到发情特征",
    }
    if is_estrus:
        onset_raw = series[lo].get("ts")
        onset = _parse_ts(onset_raw)
        if onset:
            result["onset"] = onset.strftime("%Y-%m-%d %H:%M")
            result["breeding_window"] = {
                "start": (onset + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M"),
                "best": (onset + timedelta(hours=12)).strftime("%Y-%m-%d %H:%M"),
                "end": (onset + timedelta(hours=24)).strftime("%Y-%m-%d %H:%M"),
            }
            result["advice"] = ("建议在最佳时段配种，间隔 8~12 小时复配一次；"
                                "配种后 18~25 天用试情公羊或B超做妊娠检查。")
    return result


def assess(animal_id: str, hours: int = 72) -> Dict:
    """从库中读取最近活动量并判定发情。"""
    series = LS.series(animal_id, "activity", limit=hours)
    if not series:
        return {"ok": False, "message": f"个体 {animal_id} 无活动量记录"}
    res = detect(series)
    res["animal_id"] = animal_id
    res["points"] = len(series)
    return res
