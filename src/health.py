# -*- coding: utf-8 -*-
"""个体健康预警
=========================================================

思路参考高星开源养殖系统的通用做法（farmOS 的动物健康观察记录 + 告警、
CATTLEX 的群体健康看板）：以个体自身近 7~14 天观测建立基线，用"偏离基线"
而非绝对值判断异常，避免个体差异（羔羊/成羊、体型）造成误报；同时提供
群体分层、症状自查与可执行处置清单，方便牧民直接使用。

数据口径与「羊只性能测定 · 数据采集」一致：个体号、体重/胸围/体高等体尺
字段同名同单位，并自动关联最近一次采集记录。

判定项
------
体温     羔羊（≤60 日龄）39.0~40.0℃；成羊 38.5~39.5℃；≥40.3℃ 发热、≤37.8℃ 低体温
活动量   最近 1~2 次均值 < 基线 70%
采食量   最近 1~2 次均值 < 基线 70%
体况评分 30 天内下降 ≥0.5 分
体重     30 天内下降 ≥5%

组合规则给出疑似方向（感染 / 消化紊乱 / 营养不足 / 冷应激）与处置清单，
风险分 0~100，写入告警中心（category=health）。
"""
from __future__ import annotations

import csv
import statistics
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import config as C
from src import livestock_store as LS

NORMAL_TEMP = (38.5, 39.5)
LAMB_TEMP = (39.0, 40.0)
FEVER_C = 40.3
HYPO_C = 37.8

WEIGHTS = {"fever": 45, "hypothermia": 40, "activity": 25,
           "intake": 25, "bcs_loss": 20, "weight_loss": 20}

FLAG_LABELS = {
    "fever": "体温升高", "hypothermia": "体温偏低", "activity": "活动量下降",
    "intake": "采食量下降", "bcs_loss": "体况下降", "weight_loss": "体重下降",
}

# 症状自查：代号 → (名称, 系统分组, 分值)
SYMPTOMS = {
    "cough": ("咳嗽", "respiratory", 25),
    "nasal": ("流鼻涕", "respiratory", 20),
    "sneeze": ("频繁打喷嚏", "respiratory", 10),
    "dyspnea": ("呼吸困难/张口呼吸", "respiratory", 60),
    "off_feed": ("采食减少或废绝", "digestive", 30),
    "no_rumen": ("反刍减少或停止", "digestive", 30),
    "bloat": ("腹部胀气", "digestive", 55),
    "diarrhea": ("腹泻", "digestive", 30),
    "bloody_stool": ("血便", "digestive", 50),
    "fever": ("发热", "systemic", 35),
    "hypothermia": ("体温偏低", "systemic", 35),
    "depressed": ("精神沉郁", "systemic", 20),
    "isolated": ("离群独处", "systemic", 15),
    "unable_stand": ("无法站立", "systemic", 60),
    "neuro": ("神经症状（转圈/抽搐）", "systemic", 60),
    "lame": ("跛行", "locomotion", 20),
    "mouth_lesion": ("口腔溃疡/流涎", "locomotion", 30),
    "wool_loss": ("脱毛/啃咬", "skin", 15),
    "itch": ("蹭痒", "skin", 10),
    "abortion": ("流产/早产", "reproductive", 45),
    "vaginal": ("阴道异常分泌物", "reproductive", 25),
    "mastitis": ("乳房红肿热痛", "reproductive", 25),
}
RED_FLAGS = {"dyspnea", "bloat", "bloody_stool", "unable_stand", "neuro", "abortion"}
GROUP_LABELS = {"respiratory": "呼吸系统", "digestive": "消化系统", "systemic": "全身症状",
                "locomotion": "运动/口腔", "skin": "皮肤", "reproductive": "繁殖系统"}


def _mean(vals: List[float]) -> Optional[float]:
    vals = [v for v in vals if v is not None]
    return statistics.fmean(vals) if vals else None


def _median(vals: List) -> Optional[float]:
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def _temp_range(age_days: Optional[int]):
    if age_days is not None and age_days <= 60:
        return LAMB_TEMP
    return NORMAL_TEMP


def assess(animal_id: Optional[str] = None, recent: Optional[List[Dict]] = None,
           baseline: Optional[Dict] = None, animal: Optional[Dict] = None) -> Dict:
    """评估个体健康风险。

    参数
    ----
    animal_id : 从库中读取最近观测（与 recent 二选一）
    recent    : [{"ts","temp","activity","intake","bcs","weight"}, ...] 按时间倒序
    baseline  : {"activity":..., "intake":...} 可选，缺省由历史数据估计
    animal    : 个体档案（可选，用于羔羊体温阈值与展示）
    """
    if animal is None and animal_id:
        animal = LS.get_animal(animal_id)
    if recent is None:
        recent = LS.latest_observations(animal_id, days=14) if animal_id else []
    if not recent:
        return {"ok": False, "message": "无观测数据，无法评估；请先在「档案录入」中记录体温、活动量、采食量与体况。"}

    age_days = LS.age_days(animal) if animal else None
    normal_lo, normal_hi = _temp_range(age_days)

    recent = sorted(recent, key=lambda x: str(x.get("ts", "")), reverse=True)
    flags: List[str] = []
    score = 0.0
    metrics: Dict = {}
    components: List[Dict] = []

    # 体温：最近一次异常直接采信；否则取最近 2~3 条平均，抑制单点噪声
    temps = [r.get("temp") for r in recent[:3] if r.get("temp") is not None]
    latest_temp = recent[0].get("temp") if recent else None
    t = _mean(temps[:2])
    if latest_temp is not None and (latest_temp >= FEVER_C or latest_temp <= HYPO_C):
        t = latest_temp
    if t is not None:
        metrics["temp"] = round(t, 2)
        metrics["temp_normal"] = [normal_lo, normal_hi]
        status = "normal"
        if t >= FEVER_C:
            flags.append("fever"); score += WEIGHTS["fever"]; status = "high"
        elif t <= HYPO_C:
            flags.append("hypothermia"); score += WEIGHTS["hypothermia"]; status = "low"
        components.append({
            "key": "temp", "label": "体温", "value": round(t, 2), "unit": "℃",
            "baseline": f"{normal_lo}~{normal_hi}", "status": status,
            "weight": WEIGHTS["fever"] if status != "normal" else 0,
        })

    # 基线：优先使用调用方给出值，否则用较早历史的中位数（排除最近 1~3 条，避免当前异常污染基线）
    if len(recent) > 3:
        hist = recent[3:]
    elif len(recent) >= 2:
        hist = recent[1:]
    else:
        hist = []
    base_activity = (baseline or {}).get("activity") or _median(
        [r.get("activity") for r in hist])
    base_intake = (baseline or {}).get("intake") or _median(
        [r.get("intake") for r in hist])

    act = _mean([r.get("activity") for r in recent[:2]])
    if act is not None and base_activity:
        ratio = act / base_activity
        metrics["activity"] = round(act, 1)
        metrics["activity_ratio"] = round(ratio, 2)
        status = "normal"
        if ratio < 0.7:
            flags.append("activity"); score += WEIGHTS["activity"]; status = "low"
        components.append({
            "key": "activity", "label": "活动量", "value": round(act, 1),
            "unit": "", "baseline": f"基线 {round(base_activity, 1)}",
            "status": status, "weight": WEIGHTS["activity"] if status != "normal" else 0,
        })

    intake = _mean([r.get("intake") for r in recent[:2]])
    if intake is not None and base_intake:
        ratio = intake / base_intake
        metrics["intake"] = round(intake, 2)
        metrics["intake_ratio"] = round(ratio, 2)
        status = "normal"
        if ratio < 0.7:
            flags.append("intake"); score += WEIGHTS["intake"]; status = "low"
        components.append({
            "key": "intake", "label": "采食量", "value": round(intake, 2),
            "unit": "kg", "baseline": f"基线 {round(base_intake, 2)} kg",
            "status": status, "weight": WEIGHTS["intake"] if status != "normal" else 0,
        })

    # 体况与体重变化：recent 为时间倒序，[0] 最新、[-1] 最早，下降 = 最早 − 最新
    bcs_vals = [r.get("bcs") for r in recent if r.get("bcs") is not None]
    if bcs_vals:
        metrics["bcs"] = round(bcs_vals[0], 1)
    if len(bcs_vals) >= 2:
        delta = bcs_vals[-1] - bcs_vals[0]
        status = "low" if delta >= 0.5 else "normal"
        if status == "low":
            flags.append("bcs_loss"); score += WEIGHTS["bcs_loss"]
            metrics["bcs_delta"] = round(-delta, 2)
        components.append({
            "key": "bcs", "label": "体况评分", "value": round(bcs_vals[0], 1),
            "unit": "分", "baseline": f"较前期 {delta:+.1f} 分",
            "status": status, "weight": WEIGHTS["bcs_loss"] if status != "normal" else 0,
        })

    w_vals = [r.get("weight") for r in recent if r.get("weight") is not None]
    if w_vals:
        metrics["weight"] = round(w_vals[0], 1)
    if len(w_vals) >= 2 and w_vals[-1] > 0:
        pct = 100 * (w_vals[-1] - w_vals[0]) / w_vals[-1]
        status = "low" if pct >= 5 else "normal"
        if status == "low":
            flags.append("weight_loss"); score += WEIGHTS["weight_loss"]
            metrics["weight_delta_pct"] = round(pct, 1)
        components.append({
            "key": "weight", "label": "体重", "value": round(w_vals[0], 1),
            "unit": "kg", "baseline": "较前期 " + f"-{pct:.1f}%" if pct > 0 else "稳定",
            "status": status, "weight": WEIGHTS["weight_loss"] if status != "normal" else 0,
        })

    score = min(score, 100.0)
    level = "critical" if score >= 70 else ("warning" if score >= 40 else "info")

    # 数据充分度：数据点越多、时间跨度越长，结论越可靠
    span_days = 0
    try:
        ts_list = [str(r.get("ts", ""))[:10] for r in recent if r.get("ts")]
        if len(ts_list) >= 2:
            span_days = (datetime.strptime(max(ts_list), "%Y-%m-%d")
                         - datetime.strptime(min(ts_list), "%Y-%m-%d")).days
    except ValueError:
        span_days = 0
    if len(recent) >= 6 and span_days >= 3:
        confidence = "高"
    elif len(recent) >= 3:
        confidence = "中"
    else:
        confidence = "低"

    suspected, advice = _interpret(flags, metrics)
    if not flags:
        suspected = "未见异常"
        advice = "各项指标处于正常范围，保持现有饲养管理，按常规频次复测。"

    result = {
        "ok": True, "animal_id": animal_id, "score": round(score, 1),
        "level": level,
        "level_text": {"info": "正常/观察", "warning": "警告", "critical": "紧急"}[level],
        "flags": flags,
        "flag_labels": [FLAG_LABELS.get(f, f) for f in flags],
        "suspected": suspected, "advice": advice,
        "metrics": metrics, "components": components,
        "actions": _actions(flags, level),
        "data_points": len(recent), "span_days": span_days,
        "confidence": confidence,
        "age_days": age_days,
        "need_vet": level == "critical",
    }
    return result


def _interpret(flags: List[str], m: Dict):
    """组合规则 → 疑似方向与处置建议。"""
    f = set(flags)
    if {"fever", "intake"} <= f or {"fever", "activity"} <= f:
        return ("疑似感染性疾病（肺炎/肠炎等）",
                "立即隔离观察，测体温并联系兽医；保证饮水，必要时使用抗生素（遵医嘱）。")
    if {"intake", "activity"} <= f:
        return ("疑似消化紊乱（瘤胃酸中毒/积食）",
                "暂停精料，提供优质干草与清洁饮水；观察反刍，必要时灌服健胃药。")
    if {"bcs_loss", "weight_loss"} & f:
        return ("营养不足或寄生虫消耗",
                "核查日粮能量蛋白水平，安排驱虫；分群补饲，重点观察体况。")
    if "hypothermia" in f:
        return ("低体温/冷应激",
                "转入暖棚，加厚垫草，提供温水与高能量日粮；羔羊单独保温。")
    if "fever" in f:
        return ("发热待查", "隔离并复测体温，记录采食与反刍，必要时请兽医诊断。")
    return ("单项指标异常", "继续观察 24 小时，复测异常项；若持续异常升级处置。")


def _actions(flags: List[str], level: str) -> List[Dict]:
    """生成可执行的处置清单（按优先级排序）。"""
    f = set(flags)
    acts: List[Dict] = []
    if level == "critical":
        acts.append({"priority": 0, "when": "24 小时内", "action": "联系乡村兽医或县动物疫控中心出诊，必要时隔离治疗"})
    if "fever" in f or "hypothermia" in f:
        acts.append({"priority": 1, "when": "今天", "action": "单独隔离，早晚各测一次体温，连续记录 2 天"})
    if {"intake", "activity"} & f:
        acts.append({"priority": 2, "when": "立即", "action": "暂停精料，供给优质干草与清洁饮水，观察反刍与粪便"})
    if "hypothermia" in f:
        acts.append({"priority": 2, "when": "立即", "action": "转入暖棚、加厚垫草，提供温水；羔羊单独保温"})
    if {"bcs_loss", "weight_loss"} & f:
        acts.append({"priority": 3, "when": "3 天内", "action": "核查日粮能量与蛋白，安排驱虫，分群补饲并复称体重"})
    if not acts:
        acts.append({"priority": 4, "when": "按常规", "action": "保持现有管理，按每周 1~2 次记录体温、采食与活动量"})
    acts.append({"priority": 5, "when": "24 小时后", "action": "复测异常指标并重新评估；若持续异常或加重立即请兽医"})
    return acts


def triage(symptoms: Optional[List[str]] = None, temp: Optional[float] = None,
           duration_days: Optional[float] = None) -> Dict:
    """症状自查：牧民勾选症状 → 分级、疑似方向与处置清单。"""
    codes = [s for s in (symptoms or []) if s in SYMPTOMS]
    if not codes and temp is None:
        return {"ok": False, "message": "请至少选择一项症状或填写体温"}

    score = 0.0
    matched, groups = [], set()
    for code in codes:
        label, group, weight = SYMPTOMS[code]
        matched.append(label)
        groups.add(group)
        score += weight
    if temp is not None:
        if temp >= FEVER_C:
            score += 35; matched.append(f"体温 {temp}℃（发热）"); groups.add("systemic")
        elif temp <= HYPO_C:
            score += 35; matched.append(f"体温 {temp}℃（偏低）"); groups.add("systemic")
    if duration_days and duration_days >= 3:
        score += 10
    score = min(score, 100.0)

    urgent = bool(RED_FLAGS & set(codes))
    level = "critical" if (urgent or score >= 70) else ("warning" if score >= 40 else "info")
    suspected, advice, critical = _triage_interpret(codes, temp)
    if critical:
        level = "critical"
        urgent = True
    return {
        "ok": True, "score": round(score, 1), "level": level,
        "level_text": {"info": "可观察", "warning": "需处置", "critical": "紧急"}[level],
        "urgent": urgent,
        "matched": matched,
        "groups": [GROUP_LABELS.get(g, g) for g in sorted(groups)],
        "suspected": suspected, "advice": advice,
        "actions": _triage_actions(codes, level),
        "need_vet": level != "info",
    }


def _triage_interpret(codes: List[str], temp: Optional[float]):
    s = set(codes)
    fever = temp is not None and temp >= FEVER_C
    if {"mouth_lesion", "lame"} <= s:
        return ("疑似口蹄疫等重大动物疫病",
                "立即隔离病羊，禁止移动与交易；2 小时内报告乡镇畜牧兽医站或县动物疫控中心，场地与器具消毒。", True)
    if "dyspnea" in s:
        return ("疑似肺炎/严重呼吸道感染",
                "隔离到通风干燥圈舍，避免冷风直吹与运输；联系兽医听诊，遵医嘱用药。", True)
    if "bloat" in s:
        return ("疑似瘤胃臌气",
                "立即停喂精料，保持前高后低站立，口含木棒助排气；不缓解立即请兽医穿刺放气。", True)
    if "bloody_stool" in s:
        return ("疑似出血性肠炎/球虫病",
                "隔离，保留粪便样本供兽医检查；补充口服补液盐，遵医嘱用药。", True)
    if "neuro" in s or "unable_stand" in s:
        return ("疑似神经系统疾病或严重代谢病",
                "就地隔离，避免驱赶与摔伤，立即联系兽医；记录发病时间与表现。", True)
    if "abortion" in s:
        return ("疑似布鲁氏菌病等繁殖障碍",
                "隔离流产母羊，胎盘与污染物无害化处理并消毒；报告兽医采样检测，人员做好防护。", True)
    if {"cough", "nasal"} & s and fever:
        return ("疑似肺炎/呼吸道感染",
                "隔离至通风干燥圈舍，早晚测体温；联系兽医听诊，遵医嘱用药。", False)
    if {"diarrhea"} & s:
        return ("疑似肠炎/消化不良",
                "暂停精料，供给优质干草与清洁饮水；补充口服补液盐，观察脱水与粪便变化。", False)
    if {"no_rumen", "off_feed"} & s:
        return ("疑似瘤胃机能障碍",
                "停精料、增干草，观察反刍次数；必要时灌服健胃药并请兽医检查。", False)
    if {"lame"} & s:
        return ("疑似蹄病/外伤",
                "检查蹄部与四肢，清理圈舍粪污并保持干燥；修蹄、消毒，必要时请兽医处理。", False)
    if {"wool_loss", "itch"} & s:
        return ("疑似体外寄生虫（螨病/虱）",
                "隔离，药浴或按兽医指导驱虫；消毒圈舍与用具，同群羊只同步检查。", False)
    if {"mastitis"} & s:
        return ("疑似乳房炎",
                "隔离羔羊，挤净乳汁并记录性状；温热敷，遵医嘱用药。", False)
    if fever:
        return ("发热待查", "隔离并复测体温，记录采食与反刍；24 小时不缓解请兽医诊断。", False)
    if "hypothermia" in s or (temp is not None and temp <= HYPO_C):
        return ("低体温/冷应激", "转入暖棚、加厚垫草，提供温水与高能量日粮；羔羊单独保温。", False)
    return ("症状需观察", "记录症状与采食情况，24 小时后复评；加重时联系兽医。", False)


def _triage_actions(codes: List[str], level: str) -> List[Dict]:
    s = set(codes)
    acts: List[Dict] = []
    if level == "critical":
        acts.append({"priority": 0, "when": "立即", "action": "隔离病羊并联系兽医；疑似重大疫病时同步报告县动物疫控中心"})
    if "mouth_lesion" in s:
        acts.append({"priority": 0, "when": "2 小时内", "action": "禁止移动羊只与交易，场地、器具、人员消毒并上报"})
    if "fever" in s:
        acts.append({"priority": 1, "when": "今天", "action": "早晚各测一次体温并记录，观察采食与反刍"})
    if {"off_feed", "no_rumen", "bloat"} & s:
        acts.append({"priority": 2, "when": "立即", "action": "停喂精料，供给优质干草和清洁饮水，观察反刍与排气"})
    if {"diarrhea", "bloody_stool"} & s:
        acts.append({"priority": 2, "when": "立即", "action": "补充口服补液盐，保留粪便样本，防止脱水"})
    if {"cough", "nasal", "dyspnea"} & s:
        acts.append({"priority": 2, "when": "立即", "action": "隔离至通风干燥圈舍，避免冷风直吹与运输"})
    if {"lame", "mouth_lesion"} & s:
        acts.append({"priority": 3, "when": "今天", "action": "检查蹄部/口腔，清理消毒圈舍并保持干燥"})
    if {"wool_loss", "itch"} & s:
        acts.append({"priority": 3, "when": "3 天内", "action": "同群检查，按兽医指导药浴或驱虫，消毒用具"})
    if {"abortion", "vaginal"} & s:
        acts.append({"priority": 1, "when": "立即", "action": "隔离母羊，污染物无害化处理，采样送检"})
    if not acts:
        acts.append({"priority": 4, "when": "按常规", "action": "记录症状与采食量，保持圈舍干燥通风"})
    acts.append({"priority": 5, "when": "24 小时后", "action": "复评症状；出现呼吸困难、腹胀、无法站立等立即请兽医"})
    return acts


# ---------------- 羊只性能（数据采集）关联 ----------------
def phenotype_map() -> Dict[str, Dict]:
    """读取「羊只性能测定 · 数据采集」主表，按个体号取最近一次体尺记录。"""
    path = Path(getattr(C, "RAW_DIR", C.DATA_DIR / "raw")) / "real_collect" / "real_breeding_records.csv"
    if not path.exists():
        return {}
    out: Dict[str, Dict] = {}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                aid = str(row.get("个体号") or "").strip()
                if not aid:
                    continue
                d = str(row.get("collect_date") or "")

                def fnum(key):
                    try:
                        return round(float(row.get(key)), 1)
                    except (TypeError, ValueError):
                        return None

                rec = {"collect_date": d, "weight": fnum("体重(kg)"),
                       "chest_girth": fnum("胸围(cm)"), "body_height": fnum("体高(cm)"),
                       "breeding_index": fnum("breeding_index")}
                prev = out.get(aid)
                if prev is None or d >= str(prev.get("collect_date") or ""):
                    out[aid] = rec
    except OSError:
        return {}
    return out


def overview() -> Dict:
    """群体健康总览：分层计数 + 个体风险列表（含无观测数据个体）。"""
    animals = LS.list_animals(limit=500)
    phenotypes = phenotype_map()
    items: List[Dict] = []
    counts = {"total": len(animals), "critical": 0, "warning": 0, "info": 0, "nodata": 0}
    for a in animals:
        aid = a["animal_id"]
        obs = LS.latest_observations(aid, days=14)
        r = assess(aid, recent=obs, animal=a)
        if not obs:
            level, score, suspected, flags = "nodata", None, "无观测数据", []
            last_obs = None
        elif not r.get("ok"):
            level, score, suspected, flags = "nodata", None, r.get("message"), []
            last_obs = obs[0].get("ts") if obs else None
        else:
            level, score, suspected, flags = r["level"], r["score"], r["suspected"], r["flags"]
            last_obs = obs[0].get("ts") if obs else None
        counts[level] = counts.get(level, 0) + 1
        items.append({
            "animal_id": aid, "ear_tag": a.get("ear_tag"), "breed": a.get("breed"),
            "sex": a.get("sex"), "age_days": LS.age_days(a), "farm": a.get("farm"),
            "level": level, "score": score, "suspected": suspected,
            "flags": flags, "flag_labels": [FLAG_LABELS.get(f, f) for f in flags],
            "data_points": len(obs), "last_obs": last_obs,
            "latest_weight": (r.get("metrics") or {}).get("weight"),
            "latest_bcs": (r.get("metrics") or {}).get("bcs"),
            "phenotype": phenotypes.get(aid),
            "advice": r.get("advice") if r.get("ok") else "",
        })
    order = {"critical": 0, "warning": 1, "info": 2, "nodata": 3}
    items.sort(key=lambda x: (order.get(x["level"], 9), -(x["score"] or 0)))
    return {"ok": True, "counts": counts, "items": items,
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}


def trend(animal_id: str, days: int = 14) -> Dict:
    """个体近 N 天观测趋势（按时间升序），供前端绘图。"""
    obs = LS.latest_observations(animal_id, days=days)
    obs = sorted(obs, key=lambda x: str(x.get("ts", "")))
    metrics = ("temp", "activity", "intake", "weight", "bcs")
    series = {m: [{"ts": r["ts"], "value": r[m]} for r in obs if r.get(m) is not None]
              for m in metrics}
    animal = LS.get_animal(animal_id) or {}
    return {"ok": True, "animal_id": animal_id, "animal": animal,
            "phenotype": phenotype_map().get(animal_id),
            "series": series, "data_points": len(obs)}


def run_scan(persist: bool = True) -> List[Dict]:
    """扫描全部在群个体，把警告及以上写入告警中心。"""
    from src import alert_center as AC
    out = []
    for a in LS.list_animals(limit=500):
        aid = a["animal_id"]
        r = assess(aid, animal=a)
        if not r.get("ok") or r["level"] == "info":
            continue
        if persist:
            first_action = (r.get("actions") or [{}])[0].get("action", "")
            AC.raise_alert(
                level=r["level"], category="health", rule_id=f"health:{aid}",
                title=f"{a.get('ear_tag') or aid} 健康异常",
                detail=(f"风险分 {r['score']}；疑似：{r['suspected']}；"
                        f"异常项：{'、'.join(r.get('flag_labels') or []) or '无'}"),
                advice=(r["advice"] + ("；首要处置：" + first_action if first_action else "")),
                source="健康预警规则引擎")
        out.append(r)
    return out
