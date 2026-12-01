# -*- coding: utf-8 -*-
"""草场检测：传感器数据清洗 + 气象融合评估

流程
----
1. 硬件接口上报原始数据（土壤含水率、地温、草层高度、植被盖度等）；
2. 清洗：单位换算、范围校验、突变抑制、时间规范化，并保留清洗说明；
3. 融合：与气象模块实时数据共同评估墒情、盖度、草层与气象适宜度；
4. 输出综合评分、状态、处置建议与建议利用率，可一键带入载畜量核算模型。
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

PERCENT_FIELDS = {"soil_moisture", "coverage", "humidity"}
FIELD_ALIASES = {
    "soil_moisture": ("soil_moisture", "soilmoisture", "moisture", "土壤湿度", "土壤含水率", "墒情"),
    "soil_temp": ("soil_temp", "soiltemp", "土壤温度", "地温"),
    "pasture_height": ("pasture_height", "grassheight", "height", "草层高度", "牧草高度"),
    "coverage": ("coverage", "vegetationcoverage", "植被盖度", "盖度"),
    "air_temp": ("air_temp", "airtemp", "temp", "气温"),
    "humidity": ("humidity", "airhumidity", "空气湿度", "相对湿度"),
    "battery": ("battery", "batterypct", "电量"),
}
RANGES = {
    "soil_moisture": (0.0, 100.0), "soil_temp": (-30.0, 60.0),
    "pasture_height": (0.0, 100.0), "coverage": (0.0, 100.0),
    "air_temp": (-50.0, 60.0), "humidity": (0.0, 100.0), "battery": (0.0, 100.0),
}
LABELS = {
    "soil_moisture": ("土壤含水率", "%"), "soil_temp": ("土壤温度", "℃"),
    "pasture_height": ("草层高度", "cm"), "coverage": ("植被盖度", "%"),
    "air_temp": ("气温", "℃"), "humidity": ("空气湿度", "%"),
}
CORE = ("soil_moisture", "coverage", "pasture_height")


def _norm(key) -> str:
    s = str(key or "").strip()
    s = re.sub(r"[（(].*?[)）]", "", s)
    s = s.replace("*", "").replace(" ", "").replace("\n", "").replace("\r", "")
    return s.lower() if s.isascii() else s


def _num(value) -> Optional[float]:
    s = str(value).strip().replace(",", "").replace("%", "").replace("％", "")
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def clean_record(record: Dict, prev: Optional[Dict] = None) -> Dict:
    """清洗单条传感器记录，返回清洗后的字段与问题说明。"""
    norm = {}
    for k, v in (record or {}).items():
        key = _norm(k)
        if key and key not in ("deviceid", "token", "plot", "地块", "设备编号"):
            norm[key] = v

    issues: List[str] = []
    out: Dict = {}
    for field, aliases in FIELD_ALIASES.items():
        raw = next((norm[a] for a in aliases if a in norm and str(norm[a]).strip() != ""), None)
        if raw is None:
            continue
        val = _num(raw)
        if val is None:
            issues.append(f"{LABELS.get(field, (field, ''))[0]}非数值，已剔除")
            continue
        if field in PERCENT_FIELDS and 0 <= val <= 1:
            val = val * 100
            issues.append(f"{LABELS[field][0]}按比例换算为 {round(val, 1)}%")
        lo, hi = RANGES[field]
        if not (lo <= val <= hi):
            issues.append(f"{LABELS.get(field, (field, ''))[0]} {val} 超出 [{lo}, {hi}]，已剔除")
            continue
        if prev and field in ("soil_moisture", "coverage", "pasture_height"):
            last = prev.get(field)
            if last is not None:
                jump = 40 if field in ("soil_moisture", "coverage") else 30
                if abs(float(val) - float(last)) > jump:
                    issues.append(f"{LABELS[field][0]}突变 {last}→{val}，已采用上次值")
                    val = float(last)
        out[field] = round(float(val), 1)

    ts = str(record.get("ts") or record.get("观测时间") or record.get("时间") or "").strip()
    if not ts:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    else:
        ts = ts.replace("/", "-")
        if len(ts) == 10:
            ts += " 00:00:00"
        if not re.match(r"^\d{4}-\d{2}-\d{2}", ts):
            issues.append("时间格式异常，已使用服务器时间")
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out["ts"] = ts
    out["device_id"] = str(record.get("device_id") or record.get("设备编号") or "SENSOR").strip()[:64]
    out["plot"] = str(record.get("plot") or record.get("地块") or record.get("草场") or "").strip()[:64]

    if not any(out.get(f) is not None for f in CORE):
        return {"ok": False, "error": "缺少有效核心数据（土壤含水率 / 植被盖度 / 草层高度）",
                "issues": issues, "record": out}
    return {"ok": True, "record": out, "issues": issues}


def _moisture(v: float) -> Tuple[float, str, str]:
    if v < 10:
        return 20, "干旱", "土壤含水率极低，建议休牧 30 天并补饲"
    if v < 15:
        return 40, "偏干", "墒情偏差，缩短放牧时间并延长休牧"
    if v < 25:
        return 75, "适宜偏干", "墒情尚可，控制放牧强度"
    if v <= 35:
        return 100, "适宜", "墒情良好，按计划轮牧"
    if v <= 45:
        return 80, "偏湿", "土壤偏湿，避免牲畜践踏造成板结"
    return 55, "过湿", "土壤过湿，暂缓放牧并排查积水"


def _coverage(v: float) -> Tuple[float, str, str]:
    if v >= 60:
        return 100, "良好", "植被盖度良好"
    if v >= 45:
        return 82, "一般", "盖度一般，保持轮牧"
    if v >= 30:
        return 60, "偏低", "盖度偏低，建议延长休牧"
    if v >= 15:
        return 35, "低", "盖度低，减少放牧强度并考虑补播"
    return 15, "极低", "盖度极低，停止放牧并安排生态修复"


def _height(v: float) -> Tuple[float, str, str]:
    if v >= 20:
        return 100, "充足", "草层高度充足"
    if v >= 15:
        return 85, "适中", "草层高度适中"
    if v >= 10:
        return 65, "偏矮", "草层偏矮，控制放牧强度"
    if v >= 5:
        return 40, "过牧", "草层过矮，立即降低放牧强度"
    return 20, "严重过牧", "草层极矮，停止放牧并休牧恢复"


def _soil_temp(v: float) -> Tuple[float, str, str]:
    if 10 <= v <= 25:
        return 100, "适宜", "地温适宜牧草生长"
    if 0 <= v < 10:
        return 70, "偏低", "地温偏低，牧草生长缓慢"
    if 25 < v <= 30:
        return 75, "偏高", "地温偏高，注意水分蒸发"
    if v < 0:
        return 50, "冻结", "土壤冻结，停止放牧"
    return 55, "偏高", "地温过高，关注干旱"


def weather_summary(weather: Optional[Dict]) -> Dict:
    """从气象模块结果提取草场相关要素。"""
    if not weather or not weather.get("ok"):
        return {"available": False, "score": None, "flags": [], "text": "气象数据不可用"}
    now = weather.get("now") or {}
    daily = weather.get("daily") or []
    today = daily[0] if daily else {}
    text = now.get("condition_text") or now.get("text") or today.get("text") or ""
    temp = now.get("temp")
    hum = now.get("humidity")
    wind = now.get("wind_speed")
    precip = now.get("precip")
    if precip is None:
        precip = today.get("precip")
    wet = ("雨" in text) or ("雪" in text) or (precip is not None and float(precip) > 0)

    score, flags = 90.0, []
    if hum is not None:
        if hum < 30:
            score -= 35
            flags.append("空气干燥")
        elif hum < 45:
            score -= 15
            flags.append("湿度偏低")
        elif hum > 90:
            score -= 10
            flags.append("湿度过高")
    if wind is not None:
        if wind >= 8:
            score -= 25
            flags.append("风力较大")
        elif wind >= 5:
            score -= 10
            flags.append("风力偏大")
    if temp is not None:
        if temp >= 30:
            score -= 25
            flags.append("高温")
        elif temp <= 0:
            score -= 15
            flags.append("低温")
    if wet:
        score = min(100, score + 10)
        flags.append("有降水")
    score = max(0, min(100, round(score)))
    label = "适宜" if score >= 80 else ("关注" if score >= 60 else "不利")
    return {
        "available": True, "score": score, "label": label, "flags": flags,
        "text": text, "temp": temp, "humidity": hum, "wind_speed": wind,
        "precip": precip, "obs_time": now.get("obs_time") or weather.get("fetched_at"),
        "provider": weather.get("provider"),
        "forecast": [{"date": d.get("date"), "text": d.get("text"),
                      "temp_min": d.get("temp_min"), "temp_max": d.get("temp_max")}
                     for d in daily[:3]],
    }


def detect(sensor: Optional[Dict], weather: Optional[Dict]) -> Dict:
    """融合传感器与气象数据，输出草场检测结果。"""
    w = weather_summary(weather)
    indicators: List[Dict] = []
    parts: List[Tuple[float, float]] = []
    has_sensor = bool(sensor) and any(sensor.get(f) is not None for f in CORE)

    if has_sensor:
        checks = [
            ("soil_moisture", _moisture, 0.40),
            ("coverage", _coverage, 0.25),
            ("pasture_height", _height, 0.20),
            ("soil_temp", _soil_temp, 0.10),
        ]
        for field, fn, weight in checks:
            v = sensor.get(field)
            if v is None:
                continue
            score, level, tip = fn(float(v))
            indicators.append({"key": field, "label": LABELS[field][0],
                               "value": v, "unit": LABELS[field][1],
                               "level": level, "score": score, "advice": tip})
            parts.append((score, weight))

    if w.get("available") and w.get("score") is not None:
        parts.append((float(w["score"]), 0.15))

    if not has_sensor:
        advice = ["尚无草场传感器数据。请通过硬件接口上报，或检查设备在线状态。"]
        if w.get("flags"):
            advice.append("气象侧提示：" + "、".join(w["flags"]) + "。")
        return {"ok": True, "score": None, "status": "缺少传感器数据",
                "suggested_utilization": None, "indicators": [],
                "weather": w, "sensor": None, "advice": advice, "issues": []}
    if not parts:
        return {"ok": True, "score": None, "status": "缺少传感器数据",
                "suggested_utilization": None, "indicators": [],
                "weather": w, "sensor": sensor,
                "advice": ["传感器字段不足，无法评估草场状态。"],
                "issues": []}

    total_w = sum(p[1] for p in parts)
    score = round(sum(s * wt for s, wt in parts) / total_w)
    if score >= 80:
        status, util = "良好", 0.50
    elif score >= 60:
        status, util = "关注", 0.45
    elif score >= 40:
        status, util = "预警", 0.40
    else:
        status, util = "退化风险", 0.30

    advice: List[str] = []
    for ind in indicators:
        if ind["score"] < 70:
            advice.append(ind["advice"])
    if w.get("flags"):
        if any(f in ("空气干燥", "高温", "风力偏大", "风力较大") for f in w["flags"]):
            advice.append("气象条件偏干，蒸发较强，建议关注土壤墒情并适当延长休牧。")
        if "有降水" in w["flags"]:
            advice.append("近期有降水，可利用降水后恢复期安排轮牧。")
    if not advice:
        advice.append("草场状态良好，按计划轮牧即可。")
    advice.append(f"建议放牧利用率不高于 {int(util * 100)}%，可将该值带入载畜量核算。")

    return {"ok": True, "score": score, "status": status,
            "suggested_utilization": util, "indicators": indicators,
            "weather": w, "sensor": sensor, "advice": advice}
