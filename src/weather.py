# -*- coding: utf-8 -*-
"""牧场气象服务（实时气象 + 自建站交叉校验）
=========================================================

两个数据通道并行，互为印证：

    ① 墨迹天气实时数据（默认）：每小时读取一次祁连县实时观测与逐日预报
    ② 自建气象站（预留）：由场站通过 HTTP/MQTT 上报实测，精度更高、代表微气候

统一字段口径参照墨迹天气 APP 的展示项（气温、体感、湿度、风向风力、降水、
气压、能见度、云量、露点、紫外线、空气质量），便于直接与 APP 读数比对。

墨迹天气读取
------------
`fetch_moji()` 读取祁连县天气页并解析实时观测（气温、天气现象、湿度、风向风力、
空气质量指数）与逐日预报，模块内缓存 1 小时；服务端每小时自动刷新一次。
交叉校验以实时气象为基准，与自建站数据按同一套容差规则输出
"一致 / 偏差 / 缺测"结论。

坐标默认：青海省祁连县（38.176°N, 100.244°E）
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import date, datetime
from typing import Dict, List, Optional

# ---------------- 数据源配置 ----------------
QWEATHER_BASE = os.environ.get("QWEATHER_BASE", "https://devapi.qweather.com")
QWEATHER_KEY = os.environ.get("QWEATHER_KEY", "").strip()

# 墨迹天气页面（默认祁连县；可通过环境变量覆盖城市页）
MOJI_URL = os.environ.get(
    "MOJI_WEATHER_URL",
    "https://tianqi.moji.com/weather/china/qinghai/qilian-county")
MOJI_CACHE_TTL = 3600          # 实时气象缓存时长：1 小时
_moji_cache: Dict = {"ts": 0.0, "data": None}

LOCATION = {
    "name": "青海省海北藏族自治州祁连县",
    "lat": 38.176,
    "lon": 100.244,
    "elevation_m": 2787,
}

LEVEL_ORDER = {"info": 1, "warning": 2, "critical": 3}

# ---------------- 四色预警信号（对齐《气象灾害预警信号发布与传播办法》） ----------------
# 蓝（Ⅳ级/一般）、黄（Ⅲ级/较重）、橙（Ⅱ级/严重）、红（Ⅰ级/特别严重）
SIGNALS: Dict[str, Dict] = {
    "blue":   {"name": "蓝色", "grade": "Ⅳ级", "severity": 1, "level": "info"},
    "yellow": {"name": "黄色", "grade": "Ⅲ级", "severity": 2, "level": "warning"},
    "orange": {"name": "橙色", "grade": "Ⅱ级", "severity": 3, "level": "critical"},
    "red":    {"name": "红色", "grade": "Ⅰ级", "severity": 4, "level": "critical"},
}

SIGNAL_ORDER = {k: v["severity"] for k, v in SIGNALS.items()}

# ---------------- 统一字段口径（对齐墨迹天气展示项） ----------------
# tol 为交叉校验容差；None 表示仅展示不判定（如风向）
FIELDS: Dict[str, Dict] = {
    "temp":       {"label": "气温", "unit": "℃", "tol": 1.5},
    "feels_like": {"label": "体感温度", "unit": "℃", "tol": 2.0},
    "humidity":   {"label": "相对湿度", "unit": "%", "tol": 10.0},
    "wind_dir":   {"label": "风向", "unit": "", "tol": None},
    "wind_scale": {"label": "风力", "unit": "级", "tol": 1.0},
    "wind_speed": {"label": "风速", "unit": "m/s", "tol": 2.0},
    "precip":     {"label": "降水量", "unit": "mm", "tol": 1.0},
    "pressure":   {"label": "气压", "unit": "hPa", "tol": 3.0},
    "visibility": {"label": "能见度", "unit": "km", "tol": 5.0},
    "cloud":      {"label": "云量", "unit": "%", "tol": 30.0},
    "dew_point":  {"label": "露点", "unit": "℃", "tol": 2.0},
    "uv_index":   {"label": "紫外线指数", "unit": "", "tol": 2.0},
    "aqi":        {"label": "空气质量指数", "unit": "", "tol": 30.0},
    "pm25":       {"label": "PM2.5", "unit": "μg/m³", "tol": 20.0},
}

# 外部数据源的字段别名 → 统一字段
_ALIASES = {
    "temp": ["temp", "temp_c", "temperature", "气温"],
    "feels_like": ["feels_like", "feelsLike", "apparent_temperature", "体感", "体感温度"],
    "humidity": ["humidity", "humi", "rh", "相对湿度", "湿度"],
    "wind_dir": ["wind_dir", "windDir", "wind_direction", "风向"],
    "wind_scale": ["wind_scale", "windScale", "风力", "风力等级"],
    "wind_speed": ["wind_speed", "windSpeed", "风速"],
    "precip": ["precip", "precipitation", "rain", "降水", "降水量"],
    "pressure": ["pressure", "pres", "气压"],
    "visibility": ["visibility", "vis", "能见度"],
    "cloud": ["cloud", "cloud_cover", "云量"],
    "dew_point": ["dew_point", "dew", "露点"],
    "uv_index": ["uv_index", "uvIndex", "紫外线", "紫外线指数"],
    "aqi": ["aqi", "AQI", "空气质量指数"],
    "pm25": ["pm25", "pm2p5", "PM2.5"],
    "snow_depth_cm": ["snow_depth_cm", "snowDepth", "snow_depth", "积雪深度", "雪深"],
}

# 规则阈值（可按牧场海拔与羊群结构校准）
# 结构参考：中国气象局《气象灾害预警信号发布与传播办法》（蓝/黄/橙/红四级）
#          + 绵羊热应激 THI 分级（Marai et al., 2007）
#          + 美国 NWS 家畜冷应激/风寒指数（CANL）思路
RULES = {
    "cold_wave": {
        "name": "寒潮",
        "standard": "寒潮蓝：48h降温≥8℃且最低≤4℃、平均风力5级；黄：24h≥10℃且≤4℃、6级；"
                    "橙：24h≥12℃且≤0℃、6级；红：24h≥16℃且≤0℃、6级；"
                    "高寒牧区另设绝对低温阈值（-10/-15/-20℃）。",
        "drop_48h_c": 8.0, "drop_24h_yellow_c": 10.0,
        "drop_24h_orange_c": 12.0, "drop_24h_red_c": 16.0,
        "min_temp_c": 4.0, "min_temp_c_severe": 0.0,
        "wind_scale_blue": 5, "wind_scale": 6,
        "abs_yellow_c": -10.0, "abs_orange_c": -15.0, "abs_red_c": -20.0,
        "valid_hours": 24,
        "defense": [
            "羔羊转入暖棚、加厚垫草，成羊就近避风，暂停远距离放牧",
            "日粮能量浓度提高 10%~20%，提供 5~10℃ 温水，补矿物质舔砖",
            "检查饮水管线、发电机与棚顶，防止冻裂和积雪压塌",
            "夜间增加巡栏频次，重点观察弱羔、待产母羊与病羊",
        ],
    },
    "snowstorm": {
        "name": "暴雪/积雪",
        "standard": "暴雪蓝：12h降雪≥4mm；黄：12h≥6mm；橙：6h≥10mm；红：6h≥15mm。"
                    "牧区补充积雪深度阈值（10/15/20cm）。",
        "p12_blue": 4.0, "p12_yellow": 6.0,
        "p6_orange": 10.0, "p6_red": 15.0,
        "p24_blue": 5.0, "p24_yellow": 10.0, "p24_orange": 20.0,
        "snow_temp_c": 2.0,
        "depth_yellow_cm": 10.0, "depth_orange_cm": 15.0, "depth_red_cm": 20.0,
        "valid_hours": 12,
        "defense": [
            "停止远距离放牧，转为舍饲并备足 3~5 天饲草料",
            "及时清理棚顶与饲喂通道积雪，加固棚架和草垛",
            "放牧区设置避雪点，防止羊群走失和雪埋",
            "羔羊舍保持干燥，堵塞贼风，防止潮湿与冻伤",
        ],
    },
    "gale": {
        "name": "大风",
        "standard": "大风蓝：平均风力6级（10.8m/s）；黄：8级（17.2m/s）；"
                    "橙：10级（24.5m/s）；红：12级（32.7m/s）。",
        "blue_ms": 10.8, "yellow_ms": 17.2, "orange_ms": 24.5, "red_ms": 32.7,
        "valid_hours": 12,
        "defense": [
            "畜群就近避风，暂停转场与放牧",
            "加固棚圈、围栏、草垛及临时搭建物",
            "关闭迎风面门窗，保留背风通风口，防止贼风直吹",
            "草原火险同步升高，严禁野外用火与焚烧秸秆",
        ],
    },
    "cold_stress": {
        "name": "冷应激",
        "standard": "按风寒温度（WCT）分级：≤-5℃蓝、≤-10℃黄、≤-20℃橙、≤-28℃红；"
                    "羔羊阈值上移 5℃，降水天气再上调一级（参考 NWS CANL）。",
        "blue_c": -5.0, "yellow_c": -10.0, "orange_c": -20.0, "red_c": -28.0,
        "lamb_shift_c": 5.0,
        "valid_hours": 12,
        "defense": [
            "提高日粮能量比例，补充矿物质与维生素，提供温水",
            "羔羊单独组群保温，必要时启用保温灯，垫草保持干燥",
            "缩短放牧时间，避免逆风驱赶与夜间惊群",
            "检查棚舍防风保温，重点照护初生羔羊与剪毛后羊只",
        ],
    },
    "heat": {
        "name": "热应激",
        "standard": "绵羊温湿指数 THI=0.81T+0.01RH(0.99T-14.3)："
                    "≥22.2蓝、≥23.3黄、≥25.6橙、≥28红；无湿度时按气温 30/35/37/40℃ 分级。",
        "thi_blue": 22.2, "thi_yellow": 23.3, "thi_orange": 25.6, "thi_red": 28.0,
        "temp_blue_c": 30.0, "temp_yellow_c": 35.0,
        "temp_orange_c": 37.0, "temp_red_c": 40.0,
        "valid_hours": 24,
        "defense": [
            "避开 11:00–16:00 放牧，保证清洁饮水与遮阴",
            "加强通风，减少驱赶与拥挤，防止热射病",
            "日粮适当提高蛋白与矿物质，补充电解多维",
            "观察呼吸频率与采食量，异常个体及时隔离降温",
        ],
    },
    "convection": {
        "name": "强对流",
        "standard": "天气现象含雷暴/冰雹/暴雨时发布；冰雹、暴雨为橙色，雷暴为黄色。",
        "keywords": ["雷", "冰雹", "暴雨"],
        "orange_keywords": ["冰雹", "暴雨"],
        "valid_hours": 6,
        "defense": [
            "停止放牧，畜群撤回圈舍，人员撤离空旷高地",
            "远离大树、金属围栏与临时搭建物",
            "检查排水沟与低洼圈舍，防止积水倒灌",
            "冰雹后巡查受伤羊只，及时处理外伤",
        ],
    },
    "fire_risk": {
        "name": "草原/圈舍火险",
        "standard": "综合火险指数 = 0.55×干燥度 + 0.25×风力 + 0.20×温度，"
                    "≥30蓝、≥45黄、≥60橙、≥75红（需相对湿度与降水数据）。",
        "blue": 30, "yellow": 45, "orange": 60, "red": 75,
        "valid_hours": 24,
        "defense": [
            "严禁野外用火、焚烧秸秆，进入草原火险管控状态",
            "清理圈舍周边 10m 内干草、塑料与易燃物",
            "检查电气线路、饲料加工设备与草垛温度",
            "备好灭火器、水桶与应急水源，保持通道畅通",
        ],
    },
}


# =========================================================
# 1) 通用工具
# =========================================================
def _num(v, default=None):
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def wind_chill_c(temp_c: float, wind_ms: float) -> float:
    """风寒温度（°C）：WCT = 13.12 + 0.6215T − 11.37V^0.16 + 0.3965T·V^0.16。"""
    v_kmh = max(wind_ms, 0.0) * 3.6
    if v_kmh < 4.8:
        return temp_c
    return (13.12 + 0.6215 * temp_c - 11.37 * v_kmh ** 0.16
            + 0.3965 * temp_c * v_kmh ** 0.16)


def _beaufort(wind_ms: float) -> float:
    """蒲福风级近似换算。"""
    bounds = [0.3, 1.6, 3.4, 5.5, 8.0, 10.8, 13.9, 17.2, 20.8, 24.5, 28.5, 32.7]
    for i, b in enumerate(bounds):
        if wind_ms < b:
            return float(i)
    return 12.0


def thi_sheep(temp_c: float, humidity: float) -> float:
    """绵羊温湿指数 THI = 0.81T + 0.01RH(0.99T − 14.3)。

    分级（Marai et al., 2007）：≤22.2 无热应激，22.2~23.3 轻度，
    23.3~25.6 中度，>25.6 重度；本系统将 ≥28 定为红色（极端）。
    """
    return round(0.81 * temp_c + 0.01 * humidity * (0.99 * temp_c - 14.3), 1)


def _kmh_to_ms(v) -> float:
    """和风天气风速单位为 km/h，统一换算为 m/s。"""
    return round(float(v) / 3.6, 2)


def _make_risk(rule_id: str, signal: str, detail: str, population: str = "全群") -> Dict:
    """按四色信号构造一条风险记录（兼容原有 level / advice 字段）。"""
    meta = SIGNALS[signal]
    rule = RULES[rule_id]
    defense = rule.get("defense", [])
    return {
        "rule_id": rule_id,
        "rule_name": rule.get("name", rule_id),
        "category": "weather",
        "signal": signal,
        "signal_text": meta["name"],
        "grade_text": meta["grade"],
        "severity": meta["severity"],
        "level": meta["level"],
        "level_text": {1: "提示", 2: "警告", 3: "严重", 4: "特别严重"}[meta["severity"]],
        "title": rule.get("name", rule_id) + "预警",
        "detail": detail,
        "advice": "；".join(defense),
        "defense": defense,
        "standard": rule.get("standard", ""),
        "valid_hours": rule.get("valid_hours", 24),
        "population": population,
    }


def _sig_max(*sigs) -> Optional[str]:
    """取最严重的信号；无有效信号返回 None。"""
    valid = [s for s in sigs if s in SIGNAL_ORDER]
    return max(valid, key=lambda s: SIGNAL_ORDER[s]) if valid else None


def _escalate(sig: Optional[str], steps: int = 1) -> Optional[str]:
    """信号升级（用于羔羊/降水等易感因素加权）。"""
    if sig not in SIGNALS:
        return sig
    order = ["blue", "yellow", "orange", "red"]
    return order[min(order.index(sig) + steps, len(order) - 1)]


def normalize_payload(raw: Dict) -> Dict:
    """把任意来源（自建站/人工录入/API）的原始字段映射为统一口径。

    字段名大小写不敏感（Temp/TEMP/temp 均识别），兼容常见设备上报命名。
    """
    out: Dict = {}
    lower_keys = {str(k).strip().lower(): k for k in raw.keys()}
    for key, aliases in _ALIASES.items():
        for a in aliases:
            rk = lower_keys.get(a.lower())
            if rk is None or raw[rk] in (None, ""):
                continue
            val = raw[rk]
            out[key] = val if key == "wind_dir" else _num(val, None)
            break
    return {k: v for k, v in out.items() if v is not None}


# =========================================================
# 2) 数据源①：公开 API（和风天气，网格预报）
# =========================================================
def fetch_weather(lat: Optional[float] = None, lon: Optional[float] = None,
                  api_key: str = "", timeout: int = 10) -> Dict:
    """拉取公开 API 气象（祁连县默认），返回统一口径结构。

    返回
    ----
    dict: ok / configured / source="api" / now（统一字段）/ daily / hourly / air
    未配置密钥：{"ok": False, "configured": False, "message": ...}
    """
    lat = LOCATION["lat"] if lat is None else float(lat)
    lon = LOCATION["lon"] if lon is None else float(lon)
    key = (api_key or QWEATHER_KEY).strip()
    if not key:
        return {
            "ok": False, "configured": False, "source": "api",
            "message": "未配置气象 API 密钥。请设置环境变量 QWEATHER_KEY；"
                       "也可使用自建气象站上报或手动录入进行风险评估。",
        }

    loc = f"{lon:.4f},{lat:.4f}"
    payloads: Dict[str, Dict] = {}
    for path, name in (("/v7/weather/now", "now"),
                       ("/v7/weather/3d", "daily"),
                       ("/v7/weather/24h", "hourly")):
        qs = urllib.parse.urlencode({"location": loc, "key": key})
        try:
            with urllib.request.urlopen(f"{QWEATHER_BASE}{path}?{qs}",
                                        timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception as e:  # 网络异常统一返回，不抛出
            return {"ok": False, "configured": True, "source": "api",
                    "error": f"气象接口请求失败：{e}"}
        if str(data.get("code")) != "200":
            return {"ok": False, "configured": True, "source": "api",
                    "error": f"气象接口返回异常码 {data.get('code')}"}
        payloads[name] = data

    now_raw = payloads["now"].get("now", {})
    daily_raw = payloads["daily"].get("daily", [])
    today = daily_raw[0] if daily_raw else {}

    now = normalize_payload(now_raw)
    # 和风天气风速单位为 km/h，统一换算 m/s（否则大风/风寒指数会被高估约 3.6 倍）
    if now_raw.get("windSpeed") not in (None, ""):
        now["wind_speed"] = _kmh_to_ms(now_raw["windSpeed"])
    now["uv_index"] = _num(today.get("uvIndex"))
    now["condition_text"] = now_raw.get("text") or today.get("textDay") or ""
    now["icon"] = now_raw.get("icon")
    now["obs_time"] = now_raw.get("obsTime")

    # 空气质量为增值项，失败不影响主体
    air: Dict = {}
    try:
        qs = urllib.parse.urlencode({"location": loc, "key": key})
        with urllib.request.urlopen(f"{QWEATHER_BASE}/v7/air/now?{qs}",
                                    timeout=timeout) as r:
            ad = json.loads(r.read().decode("utf-8"))
        if str(ad.get("code")) == "200":
            a = ad.get("now", {})
            air = {"aqi": _num(a.get("aqi")), "category": a.get("category"),
                   "pm25": _num(a.get("pm2p5")), "pub_time": a.get("pubTime")}
            if air.get("aqi") is not None:
                now.setdefault("aqi", air["aqi"])
            if air.get("pm25") is not None:
                now.setdefault("pm25", air["pm25"])
    except Exception:  # noqa: BLE001 空气质量失败可忽略
        air = {}

    daily = [{
        "date": d.get("fxDate"), "temp_max": _num(d.get("tempMax")),
        "temp_min": _num(d.get("tempMin")), "text": d.get("textDay"),
        "precip": _num(d.get("precip"), 0.0),
        "wind_speed": _kmh_to_ms(d.get("windSpeedDay") or 0.0),
        "sunrise": d.get("sunrise"), "sunset": d.get("sunset"),
        "uv_index": _num(d.get("uvIndex")),
    } for d in daily_raw]

    hourly = [{
        "time": h.get("fxTime"), "temp": _num(h.get("temp")),
        "precip": _num(h.get("precip"), 0.0),
        "wind_speed": _kmh_to_ms(h.get("windSpeed") or 0.0),
        "humidity": _num(h.get("humidity")),
        "text": h.get("text"),
    } for h in payloads["hourly"].get("hourly", [])]

    return {
        "ok": True, "configured": True, "source": "api", "provider": "QWeather（网格预报）",
        "location": {"name": LOCATION["name"], "lat": lat, "lon": lon},
        "now": now, "daily": daily, "hourly": hourly, "air": air,
    }


# =========================================================
# 3) 数据源②：墨迹天气实时数据（每小时读取）
# =========================================================
# 蒲福风级 → 风速中间值（m/s），避免只拿到风力等级时风速缺测
_WIND_SCALE_MS = {
    0: 0.1, 1: 1.0, 2: 2.45, 3: 4.45, 4: 6.7, 5: 9.35, 6: 12.3,
    7: 15.5, 8: 18.95, 9: 22.6, 10: 26.45, 11: 30.55, 12: 34.8,
}


def _scale_to_ms(scale: Optional[float]) -> Optional[float]:
    if scale is None:
        return None
    return _WIND_SCALE_MS.get(int(round(scale)), 34.8)


def _resolve_day(today: date, day: int) -> date:
    """把页面中的“日”映射到最近的合法日期（处理跨月）。"""
    best: Optional[date] = None
    for shift in (-1, 0, 1):
        year, month = today.year, today.month + shift
        if month < 1:
            year, month = year - 1, 12
        elif month > 12:
            year, month = year + 1, 1
        try:
            cand = date(year, month, day)
        except ValueError:
            continue
        if best is None or abs((cand - today).days) < abs((best - today).days):
            best = cand
    return best or today


def _parse_moji(html: str) -> Dict:
    """解析墨迹天气城市页：实时观测 + 逐日预报。"""
    if "p404" in html or 'class="wea_weather' not in html:
        return {"ok": False, "configured": True, "source": "moji",
                "error": "墨迹天气页面不可用或结构已变更"}

    block = re.search(r'<div class="wea_weather clearfix">([\s\S]*?)</div>', html)
    if not block:
        return {"ok": False, "configured": True, "source": "moji",
                "error": "墨迹天气实时观测解析失败"}
    body = block.group(1)

    temp_m = re.search(r'<em>\s*(-?\d+(?:\.\d+)?)\s*</em>', body)
    cond_m = re.search(r'<b>([^<]+)</b>', body)
    uptime_m = re.search(r'class="info_uptime">\s*今天\s*(\d{1,2}:\d{2})\s*更新', html)
    about_m = re.search(r'<div class="wea_about clearfix">([\s\S]*?)</div>', html)
    about = about_m.group(1) if about_m else ""
    humi_m = re.search(r'湿度\s*(\d+)\s*%', about)
    wind_m = re.search(r'([东南西北]+风|无持续风向)\s*(\d+)\s*级', about)

    if not temp_m:
        return {"ok": False, "configured": True, "source": "moji",
                "error": "墨迹天气实时气温解析失败"}

    wind_scale = float(wind_m.group(2)) if wind_m else None
    obs_time = datetime.now().strftime("%Y-%m-%d %H:%M")
    if uptime_m:
        obs_time = f"{date.today().isoformat()} {uptime_m.group(1)}"

    now: Dict = {
        "temp": float(temp_m.group(1)),
        "condition_text": (cond_m.group(1).strip() if cond_m else ""),
        "obs_time": obs_time,
    }
    if humi_m:
        now["humidity"] = float(humi_m.group(1))
    if wind_m:
        now["wind_dir"] = wind_m.group(1)
        now["wind_scale"] = wind_scale
        now["wind_speed"] = _scale_to_ms(wind_scale)

    # 今日最高/最低温（首个 days 列表）
    first_days = re.search(r'<ul class="days clearfix">([\s\S]*?)</ul>', html)
    today = date.today()
    if first_days:
        rng = re.search(r'<li>\s*(-?\d+(?:\.\d+)?)°\s*/\s*(-?\d+(?:\.\d+)?)°\s*</li>',
                        first_days.group(1))
        if rng:
            now["temp_min"] = float(rng.group(1))
            now["temp_max"] = float(rng.group(2))

    # 空气质量指数（如 “36 优”）
    aqi_m = re.search(r'<strong class="level_\d+">\s*(\d+)\s*([^<]*)</strong>', html)
    if aqi_m:
        now["aqi"] = float(aqi_m.group(1))
        cat = aqi_m.group(2).strip()
        if cat:
            now["aqi_category"] = cat

    # 逐日预报：<li class="item"><em>15</em>…<p>-11/3°</p><p>东南风 1级</p>
    daily: List[Dict] = []
    item_re = re.compile(
        r'<li class="item[^"]*">\s*<em>\s*(\d{1,2})\s*</em>[\s\S]*?'
        r'alt="([^"]*)"[\s\S]*?'
        r'<p>\s*(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)\s*°\s*</p>\s*'
        r'<p>\s*([^<]*?)\s*(\d+)\s*级\s*</p>', re.S)
    for m in item_re.finditer(html):
        day = _resolve_day(today, int(m.group(1)))
        wdir = re.sub(r'&nbsp;|\s', '', m.group(5) or '')
        scale = float(m.group(6))
        daily.append({
            "date": day.isoformat(),
            "temp_min": float(m.group(3)),
            "temp_max": float(m.group(4)),
            "text": (m.group(2) or "").strip(),
            "wind_dir": wdir,
            "wind_scale": scale,
            "wind_speed": _scale_to_ms(scale),
        })
    # 去重并按日期排序，仅保留今天及以后（页面含当月已过日期）
    uniq: Dict[str, Dict] = {d["date"]: d for d in daily}
    daily = [uniq[k] for k in sorted(uniq) if k >= today.isoformat()]
    if not daily and "temp_min" in now:
        daily = [{"date": today.isoformat(), "temp_min": now.get("temp_min"),
                  "temp_max": now.get("temp_max"), "text": now.get("condition_text", ""),
                  "wind_scale": now.get("wind_scale"), "wind_speed": now.get("wind_speed")}]
    elif daily and "temp_min" in now:
        for d in daily:
            if d["date"] == today.isoformat():
                d["temp_min"] = now["temp_min"]
                d["temp_max"] = now["temp_max"]
                d["text"] = d.get("text") or now.get("condition_text", "")

    return {
        "ok": True, "configured": True, "source": "moji",
        "provider": "墨迹天气（实时）",
        "location": {"name": LOCATION["name"], "lat": LOCATION["lat"],
                     "lon": LOCATION["lon"]},
        "now": now, "daily": daily, "hourly": [],
        "air": {"aqi": now.get("aqi")} if "aqi" in now else {},
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def fetch_moji(force: bool = False, timeout: int = 10) -> Dict:
    """读取墨迹天气实时数据；默认 1 小时内复用缓存（每小时读取一次）。

    force=True 时忽略缓存立即刷新（供后台每小时任务与手动刷新使用）。
    """
    cached = _moji_cache.get("data")
    if (not force and cached
            and time.time() - _moji_cache.get("ts", 0.0) < MOJI_CACHE_TTL):
        return cached
    req = urllib.request.Request(
        MOJI_URL,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                               "AppleWebKit/537.36 (KHTML, like Gecko) "
                               "Chrome/120.0 Safari/537.36"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            html = r.read().decode("utf-8", errors="ignore")
    except Exception as e:  # noqa: BLE001 网络异常统一返回，不抛出
        return {"ok": False, "configured": True, "source": "moji",
                "error": f"墨迹天气读取失败：{e}"}
    data = _parse_moji(html)
    if data.get("ok"):
        _moji_cache.update({"ts": time.time(), "data": data})
    return data


# =========================================================
# 4) 数据源③：自建气象站（预留通道）
# =========================================================
def station_to_now(payload: Dict) -> Dict:
    """把自建站上报数据整理为统一口径（字段别名见 _ALIASES）。

    支持任意常见命名：temp/temp_c/temperature、humi/humidity、windSpeed 等。
    """
    now = normalize_payload(payload)
    now["obs_time"] = payload.get("obs_time") or payload.get("time")
    now["condition_text"] = payload.get("condition_text") or payload.get("text") or ""
    if "wind_speed" in now and "wind_scale" not in now:
        now["wind_scale"] = round(_beaufort(now["wind_speed"]), 1)
    return now


# =========================================================
# 4) 交叉校验
# =========================================================
def compare(obs_a: Optional[Dict], obs_b: Optional[Dict],
            label_a: str = "公开API", label_b: str = "自建气象站") -> Dict:
    """逐字段比对两组观测，输出一致/偏差/缺测与总体结论。

    说明：以 A 为基准，delta = B − A；容差取 FIELDS[*]["tol"]。
    """
    rows: List[Dict] = []
    checked = passed = 0
    missing = []
    if not obs_a:
        missing.append(label_a)
    if not obs_b:
        missing.append(label_b)
    for key, meta in FIELDS.items():
        a = (obs_a or {}).get(key)
        b = (obs_b or {}).get(key)
        tol = meta.get("tol")
        if a is None or b is None:
            rows.append({"field": key, "label": meta["label"], "unit": meta["unit"],
                         "a": a, "b": b, "delta": None, "status": "缺测"})
            continue
        if key == "wind_dir" or tol is None:
            rows.append({"field": key, "label": meta["label"], "unit": meta["unit"],
                         "a": a, "b": b, "delta": None, "status": "仅展示"})
            continue
        try:
            delta = round(float(b) - float(a), 2)
        except (TypeError, ValueError):
            rows.append({"field": key, "label": meta["label"], "unit": meta["unit"],
                         "a": a, "b": b, "delta": None, "status": "缺测"})
            continue
        checked += 1
        ok = abs(delta) <= tol
        passed += 1 if ok else 0
        rows.append({"field": key, "label": meta["label"], "unit": meta["unit"],
                     "a": a, "b": b, "delta": delta, "tol": tol,
                     "status": "一致" if ok else "偏差较大"})
    ratio = round(passed / checked, 3) if checked else 0.0
    bad = [r["label"] for r in rows if r["status"] == "偏差较大"]
    if missing:
        verdict = f"缺少{'、'.join(missing)}数据，暂无法比对"
    elif checked == 0:
        verdict = "无法比对：两路数据字段均不完整"
    elif ratio >= 0.8:
        verdict = "两路数据总体一致，可作为可信输入"
    elif ratio >= 0.5:
        verdict = f"部分字段存在偏差：{'、'.join(bad)}，建议核对传感器或网格偏差"
    else:
        verdict = f"两路数据差异较大：{'、'.join(bad)}，需排查数据源"
    return {"label_a": label_a, "label_b": label_b, "rows": rows,
            "checked": checked, "passed": passed, "consistency": ratio,
            "verdict": verdict}


# =========================================================
# 5) 风险规则引擎（四色信号 + 综合风险指数）
# =========================================================
def _fmt(v, unit: str = "") -> str:
    return "—" if v is None else f"{v:.1f}{unit}"


def _grade_score(risks: List[Dict]) -> Dict:
    """综合风险指数：主导信号权重 + 叠加风险数量惩罚（0~100）。"""
    weights = {"blue": 15, "yellow": 35, "orange": 60, "red": 90}
    if not risks:
        return {"risk_score": 0, "risk_grade": "无"}
    top = max(weights.get(r.get("signal"), 0) for r in risks)
    score = min(100, top + 6 * (len(risks) - 1))
    if score < 25:
        grade = "低"
    elif score < 45:
        grade = "中"
    elif score < 70:
        grade = "高"
    else:
        grade = "极高"
    return {"risk_score": score, "risk_grade": grade}


def assess(temp_c: float, wind_ms: float = 0.0, precip_24h_mm: float = 0.0,
           humidity: Optional[float] = None, text: str = "",
           temp_min_c: Optional[float] = None,
           temp_drop_24h_c: Optional[float] = None,
           stage: str = "adult",
           temp_drop_48h_c: Optional[float] = None,
           precip_12h_mm: Optional[float] = None,
           precip_6h_mm: Optional[float] = None,
           snow_depth_cm: Optional[float] = None) -> Dict:
    """气象要素 → 四色风险清单（寒潮/暴雪/大风/冷应激/热应激/强对流/火险）。

    阈值依据
    --------
    · 寒潮/暴雪/大风：中国气象局《气象灾害预警信号发布与传播办法》四级标准
    · 热应激：绵羊温湿指数 THI（Marai et al., 2007）
    · 冷应激：风寒温度 WCT + 羔羊上移，参考 NWS 家畜冷应激（CANL）思路
    """
    temp_min = temp_min_c if temp_min_c is not None else temp_c
    wind_scale = _beaufort(wind_ms)
    chill = wind_chill_c(temp_c, wind_ms)
    snow_temp = min(temp_c, temp_min)
    thi = thi_sheep(temp_c, humidity) if humidity is not None else None
    risks: List[Dict] = []

    def wind_ok(need: float) -> bool:
        """风力为加强条件：风速缺测（0）时不阻断降温/降雪判定。"""
        return wind_ms <= 0 or wind_scale >= need

    # 1) 寒潮：降温幅度 + 最低气温 + 风力；高寒牧区补充绝对低温阈值
    cw = RULES["cold_wave"]
    sig: Optional[str] = None
    if (temp_drop_48h_c is not None and temp_drop_48h_c >= cw["drop_48h_c"]
            and temp_min <= cw["min_temp_c"] and wind_ok(cw["wind_scale_blue"])):
        sig = "blue"
    if temp_drop_24h_c is not None:
        if (temp_drop_24h_c >= cw["drop_24h_red_c"]
                and temp_min <= cw["min_temp_c_severe"] and wind_ok(cw["wind_scale"])):
            sig = _sig_max(sig, "red")
        elif (temp_drop_24h_c >= cw["drop_24h_orange_c"]
              and temp_min <= cw["min_temp_c_severe"] and wind_ok(cw["wind_scale"])):
            sig = _sig_max(sig, "orange")
        elif (temp_drop_24h_c >= cw["drop_24h_yellow_c"]
              and temp_min <= cw["min_temp_c"] and wind_ok(cw["wind_scale"])):
            sig = _sig_max(sig, "yellow")
    abs_sig = ("red" if temp_min <= cw["abs_red_c"] else
               "orange" if temp_min <= cw["abs_orange_c"] else
               "yellow" if temp_min <= cw["abs_yellow_c"] else None)
    sig = _sig_max(sig, abs_sig)
    if sig:
        risks.append(_make_risk(
            "cold_wave", sig,
            f"最低气温 {_fmt(temp_min, '℃')}，24h 降温 {_fmt(temp_drop_24h_c, '℃')}，"
            f"48h 降温 {_fmt(temp_drop_48h_c, '℃')}，平均风力 {wind_scale:.0f} 级",
            "羔羊/待产母羊优先"))

    # 2) 暴雪/积雪：6h、12h 降雪量 + 24h 近似 + 积雪深度
    sw = RULES["snowstorm"]
    sig = None
    if precip_6h_mm is not None:
        if precip_6h_mm >= sw["p6_red"]:
            sig = "red"
        elif precip_6h_mm >= sw["p6_orange"]:
            sig = "orange"
    if precip_12h_mm is not None:
        if precip_12h_mm >= sw["p12_yellow"]:
            sig = _sig_max(sig, "yellow")
        elif precip_12h_mm >= sw["p12_blue"]:
            sig = _sig_max(sig, "blue")
    if sig is None and snow_temp <= sw["snow_temp_c"] and precip_24h_mm > 0:
        if precip_24h_mm >= sw["p24_orange"]:
            sig = "orange"
        elif precip_24h_mm >= sw["p24_yellow"]:
            sig = "yellow"
        elif precip_24h_mm >= sw["p24_blue"]:
            sig = "blue"
    if "暴雪" in text:
        sig = _sig_max(sig, "orange")
    elif "大雪" in text:
        sig = _sig_max(sig, "yellow")
    if snow_depth_cm is not None:
        depth_sig = ("red" if snow_depth_cm >= sw["depth_red_cm"] else
                     "orange" if snow_depth_cm >= sw["depth_orange_cm"] else
                     "yellow" if snow_depth_cm >= sw["depth_yellow_cm"] else None)
        sig = _sig_max(sig, depth_sig)
    if sig:
        risks.append(_make_risk(
            "snowstorm", sig,
            f"24h 降水 {_fmt(precip_24h_mm, 'mm')}，12h {_fmt(precip_12h_mm, 'mm')}，"
            f"6h {_fmt(precip_6h_mm, 'mm')}，积雪 {_fmt(snow_depth_cm, 'cm')}，"
            f"气温 {_fmt(temp_c, '℃')}，天气：{text or '未知'}",
            "羔羊/放牧群"))

    # 3) 大风：6/8/10/12 级四色
    ga = RULES["gale"]
    if wind_ms >= ga["red_ms"]:
        sig = "red"
    elif wind_ms >= ga["orange_ms"]:
        sig = "orange"
    elif wind_ms >= ga["yellow_ms"]:
        sig = "yellow"
    elif wind_ms >= ga["blue_ms"]:
        sig = "blue"
    else:
        sig = None
    if sig:
        risks.append(_make_risk(
            "gale", sig,
            f"风速 {wind_ms:.1f} m/s（约 {wind_scale:.0f} 级）", "全群"))

    # 4) 冷应激：风寒温度分级，羔羊阈值上移，降水再升级
    cs = RULES["cold_stress"]
    shift = cs["lamb_shift_c"] if stage == "lamb" else 0.0
    if chill <= cs["red_c"] + shift:
        sig = "red"
    elif chill <= cs["orange_c"] + shift:
        sig = "orange"
    elif chill <= cs["yellow_c"] + shift:
        sig = "yellow"
    elif chill <= cs["blue_c"] + shift:
        sig = "blue"
    else:
        sig = None
    if sig and stage == "lamb" and precip_24h_mm > 0:
        sig = _escalate(sig)
    if sig:
        risks.append(_make_risk(
            "cold_stress", sig,
            f"风寒温度 {chill:.1f}℃（气温 {temp_c:.1f}℃、风速 {wind_ms:.1f} m/s"
            f"{'，羔羊' if stage == 'lamb' else ''}）",
            "羔羊" if stage == "lamb" else "全群"))

    # 5) 热应激：优先 THI（含湿度），缺湿度时退化为气温分级
    ht = RULES["heat"]
    if thi is not None:
        if thi >= ht["thi_red"]:
            sig = "red"
        elif thi >= ht["thi_orange"]:
            sig = "orange"
        elif thi >= ht["thi_yellow"]:
            sig = "yellow"
        elif thi >= ht["thi_blue"]:
            sig = "blue"
        else:
            sig = None
        detail = f"温湿指数 THI {thi:.1f}（气温 {temp_c:.1f}℃、湿度 {humidity:.0f}%）"
    else:
        if temp_c >= ht["temp_red_c"]:
            sig = "red"
        elif temp_c >= ht["temp_orange_c"]:
            sig = "orange"
        elif temp_c >= ht["temp_yellow_c"]:
            sig = "yellow"
        elif temp_c >= ht["temp_blue_c"]:
            sig = "blue"
        else:
            sig = None
        detail = f"气温 {temp_c:.1f}℃（未提供湿度，按气温分级）"
    if sig:
        risks.append(_make_risk("heat", sig, detail, "全群"))

    # 6) 强对流：按天气现象关键词分级
    keywords = RULES["convection"]["keywords"]
    if any(k in text for k in keywords):
        sig = "orange" if any(k in text for k in RULES["convection"]["orange_keywords"]) else "yellow"
        if "特大暴雨" in text:
            sig = "red"
        risks.append(_make_risk("convection", sig, f"天气现象：{text}", "全群"))

    # 7) 草原/圈舍火险：干燥度 + 风力 + 温度综合指数
    fr = RULES["fire_risk"]
    fire_index = None
    if humidity is not None and precip_24h_mm < 1 and temp_c >= 15:
        dry = max(0.0, min(1.0, (40.0 - humidity) / 40.0))
        windy = max(0.0, min(1.0, (wind_ms - 3.0) / 12.0))
        hot = max(0.0, min(1.0, (temp_c - 15.0) / 20.0))
        fire_index = round(100 * (0.55 * dry + 0.25 * windy + 0.20 * hot))
        if fire_index >= fr["red"]:
            sig = "red"
        elif fire_index >= fr["orange"]:
            sig = "orange"
        elif fire_index >= fr["yellow"]:
            sig = "yellow"
        elif fire_index >= fr["blue"]:
            sig = "blue"
        else:
            sig = None
        if sig:
            risks.append(_make_risk(
                "fire_risk", sig,
                f"火险指数 {fire_index}（湿度 {humidity:.0f}%、风速 {wind_ms:.1f} m/s、"
                f"气温 {temp_c:.1f}℃、24h 降水 {precip_24h_mm:.1f}mm）", "草场/圈舍"))

    risks.sort(key=lambda r: SIGNAL_ORDER.get(r.get("signal"), 0), reverse=True)
    top_sig = risks[0]["signal"] if risks else None
    top_level = SIGNALS[top_sig]["level"] if top_sig else "info"
    scored = _grade_score(risks)
    level_text = ("正常" if not risks else
                  {"info": "提示", "warning": "警告", "critical": "紧急"}[top_level])
    return {
        "level": top_level,
        "level_text": level_text,
        "signal": top_sig,
        "signal_text": SIGNALS[top_sig]["name"] if top_sig else "无",
        "severity": SIGNALS[top_sig]["severity"] if top_sig else 0,
        **scored,
        "risks": risks,
        "wind_chill_c": round(chill, 1),
        "thi": thi,
        "metrics": {
            "temp_c": temp_c, "temp_min_c": temp_min, "wind_ms": wind_ms,
            "wind_scale": wind_scale, "precip_24h_mm": precip_24h_mm,
            "precip_12h_mm": precip_12h_mm, "precip_6h_mm": precip_6h_mm,
            "snow_depth_cm": snow_depth_cm, "humidity": humidity,
            "text": text, "temp_drop_24h_c": temp_drop_24h_c,
            "temp_drop_48h_c": temp_drop_48h_c, "thi": thi,
            "fire_index": fire_index, "stage": stage,
        },
    }


def _deduce_drop_24h(hourly: List[Dict]) -> Optional[float]:
    temps = [_num(h.get("temp")) for h in hourly[:24]]
    temps = [t for t in temps if t is not None]
    if len(temps) < 12:
        return None
    return round(temps[0] - min(temps), 1)


def _sum_precip(hourly: List[Dict], hours: int) -> Optional[float]:
    """累加未来 N 小时降水量（mm）；数据不足返回 None。"""
    vals = [_num(h.get("precip")) for h in hourly[:hours]]
    vals = [v for v in vals if v is not None]
    if len(vals) < max(1, hours // 2):
        return None
    return round(sum(vals), 1)


def _age_minutes(obs_time) -> Optional[int]:
    """观测时间距今分钟数（用于数据时效与置信度）。"""
    if not obs_time:
        return None
    try:
        dt = datetime.fromisoformat(str(obs_time).replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            dt = dt.astimezone().replace(tzinfo=None)
        return max(0, int((datetime.now() - dt).total_seconds() // 60))
    except (ValueError, OSError):
        raw = str(obs_time).strip()
        for fmt, cut in (("%Y-%m-%d %H:%M:%S", 19), ("%Y-%m-%d %H:%M", 16),
                         ("%Y-%m-%d", 10)):
            try:
                dt = datetime.strptime(raw[:cut], fmt)
                return max(0, int((datetime.now() - dt).total_seconds() // 60))
            except ValueError:
                continue
    return None


def _outlook(daily: List[Dict], stage: str) -> List[Dict]:
    """未来逐日风险展望（最多 3 天），用于提前预警。"""
    out: List[Dict] = []
    for day in (daily or [])[:3]:
        tmin = _num(day.get("temp_min"))
        tmax = _num(day.get("temp_max"))
        if tmin is None and tmax is None:
            continue
        day_res = assess(temp_c=tmax if tmax is not None else tmin,
                         wind_ms=_num(day.get("wind_speed"), 0.0) or 0.0,
                         precip_24h_mm=_num(day.get("precip"), 0.0) or 0.0,
                         humidity=None, text=day.get("text") or "",
                         temp_min_c=tmin, stage=stage)
        out.append({
            "date": day.get("date"), "temp_min": tmin, "temp_max": tmax,
            "precip": _num(day.get("precip"), 0.0),
            "wind_ms": _num(day.get("wind_speed"), 0.0),
            "signal": day_res["signal"], "signal_text": day_res["signal_text"],
            "risk_score": day_res["risk_score"], "risk_grade": day_res["risk_grade"],
            "risks": [{"rule_id": r["rule_id"], "title": r["title"],
                       "signal": r["signal"], "signal_text": r["signal_text"]}
                      for r in day_res["risks"]],
        })
    return out


def assess_from_qweather(data: Dict, stage: str = "adult") -> Dict:
    """把 fetch_weather() / 自建站数据转成风险评估结果（含逐日展望与置信度）。"""
    if not data.get("ok"):
        return {"ok": False, "configured": data.get("configured", True),
                "source": data.get("source", "api"),
                "message": data.get("message") or data.get("error") or "气象数据不可用"}
    now = data.get("now", {})
    daily = data.get("daily") or [{}]
    hourly = data.get("hourly") or []
    today = daily[0] if daily else {}
    temp = _num(now.get("temp"), 0.0)
    wind = _num(now.get("wind_speed"), 0.0)
    precip_24h = _num(today.get("precip"), _num(now.get("precip"), 0.0)) or 0.0
    drop24 = _deduce_drop_24h(hourly)
    res = assess(temp, wind, precip_24h,
                 _num(now.get("humidity")),
                 now.get("condition_text") or today.get("text") or "",
                 _num(today.get("temp_min"), temp), drop24, stage,
                 precip_12h_mm=_sum_precip(hourly, 12),
                 precip_6h_mm=_sum_precip(hourly, 6),
                 snow_depth_cm=_num(now.get("snow_depth_cm")))
    age = _age_minutes(now.get("obs_time"))
    source = data.get("source", "api")
    if age is None:
        confidence = "高"
    elif source == "station":
        confidence = "高" if age <= 30 else ("中" if age <= 120 else "低")
    else:
        confidence = "高" if age <= 180 else ("中" if age <= 360 else "低")
    res.update({
        "ok": True, "configured": True, "source": source,
        "observed_at": now.get("obs_time"), "now": now,
        "outlook": _outlook(daily, stage),
        "confidence": confidence, "data_age_min": age,
        "location": data.get("location"),
    })
    return res
