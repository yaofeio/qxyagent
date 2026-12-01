# -*- coding: utf-8 -*-
"""出生、养殖、屠宰、销售、餐桌一码到底溯源。

参考 farmOS 的资产+日志模型和 Hyperledger Fabric 资产转移/历史查询思想，
以个体为资产、五环节事件为历史；业务指标仍直接读取系统既有数据源。
原 16 位稳定溯源码保持不变，新增 SHA-256 前序哈希链用于完整性校验。
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from src import livestock_store as LS
from src import health as H
from src import alert_center as AC
from src import trace_store as TS

STAGE_META = [
    {"key": "birth", "label": "出生", "event_types": ["出生登记", "初生称重", "个体建档"]},
    {"key": "raising", "label": "养殖", "event_types": ["饲喂", "免疫", "驱虫", "治疗", "称重", "转场", "配种", "产羔", "出栏"]},
    {"key": "slaughter", "label": "屠宰", "event_types": ["宰前检疫", "屠宰", "宰后检验", "分割包装", "冷链入库"]},
    {"key": "sale", "label": "销售", "event_types": ["冷链出库", "物流配送", "批发出库", "零售上架", "销售"]},
    {"key": "table", "label": "餐桌", "event_types": ["餐厅收货", "家庭签收", "加工烹饪", "上桌"]},
]
STAGE_LABELS = {s["key"]: s["label"] for s in STAGE_META}
STAGE_RANK = {s["key"]: i for i, s in enumerate(STAGE_META)}
EVENT_TYPES = {s["key"]: set(s["event_types"]) for s in STAGE_META}
STAGE_ALIASES = {k: k for k in STAGE_LABELS}
STAGE_ALIASES.update({v: k for k, v in STAGE_LABELS.items()})
DETAIL_LABELS = {
    "weight": "体重kg", "mother_id": "母羊号", "plot": "草场/地块",
    "vaccine": "疫苗", "medicine": "药品", "dose": "剂量",
    "withdrawal_days": "休药期天", "inspection_no": "检疫证号",
    "result": "检验结果", "carcass_weight": "胴体重kg",
    "cold_chain_temp": "冷链温度℃", "product_name": "产品",
    "quantity_kg": "数量kg", "destination": "目的地", "logistics_no": "物流单号",
    "restaurant": "餐饮单位", "dish": "菜品", "feed_lot": "饲料批次",
}
NUMERIC_DETAILS = {"weight", "withdrawal_days", "carcass_weight", "cold_chain_temp", "quantity_kg"}


def trace_code(animal: Dict) -> str:
    """生成个体溯源码（稳定、可复算），兼容既有耳标。"""
    raw = "|".join(str(animal.get(k, "")) for k in
                   ("animal_id", "ear_tag", "breed", "birth_date", "origin"))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16].upper()


def _canonical_code(animal: Dict) -> str:
    """已有账本沿用首次码，无账本时按原算法生成，保证真正一码到底。"""
    return TS.code_for_animal(animal["animal_id"]) or trace_code(animal)


def _event_time(value: Optional[str]) -> str:
    raw = str(value or "").strip()
    if not raw:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo:
            parsed = parsed.astimezone().replace(tzinfo=None)
        return parsed.strftime("%Y-%m-%d %H:%M:%S")
    except ValueError as exc:
        raise ValueError("事件时间格式应为 YYYY-MM-DD HH:MM:SS") from exc


def _resolve(key: str) -> Tuple[List[Dict], bool]:
    key = str(key or "").strip()
    if not key:
        return [], False
    animals = LS.list_animals(limit=10000)
    by_id = {str(a.get("animal_id")): a for a in animals}
    found: Dict[str, Dict] = {}
    upper = key.upper()
    for animal in animals:
        if key in (str(animal.get("animal_id") or ""), str(animal.get("ear_tag") or "")):
            found[animal["animal_id"]] = animal
        elif upper == trace_code(animal):
            found[animal["animal_id"]] = animal
    matches = TS.match(key) + ([] if key == upper else TS.match(upper))
    is_batch = any(str(m.get("batch_no") or "") == key for m in matches)
    for match in matches:
        animal = by_id.get(str(match.get("animal_id") or ""))
        if animal:
            found[animal["animal_id"]] = animal
    return sorted(found.values(), key=lambda a: str(a.get("animal_id"))), is_batch


def _pasture_links(animal_id: str, production_events: List[Dict], trace_events: List[Dict]) -> Dict:
    """按转场/养殖事件中的地块编号关联草场，不用全场数据冒充个体经历。"""
    plots = set()
    for event in production_events:
        payload = event.get("payload") or {}
        plot = str(payload.get("plot") or payload.get("地块") or "").strip()
        if plot:
            plots.add(plot)
    for event in trace_events:
        plot = str((event.get("details") or {}).get("plot") or "").strip()
        if plot:
            plots.add(plot)
    if not plots:
        return {"available": False, "plots": [], "items": [], "records": [],
                "message": "在转场或养殖溯源事件中填写草场/地块编号后，自动关联环境与载畜监测。"}
    try:
        from src import pasture_store as PS
        from src import pasture_monitor as PM
        items = []
        for plot in sorted(plots)[:6]:
            sensor = PS.latest_sensor(plot)
            assessment = PM.detect(sensor, None) if sensor else None
            items.append({"plot": plot, "sensor": sensor, "assessment": assessment})
        records = [r for r in PS.list_records(500) if str(r.get("plot") or "") in plots][:30]
        return {"available": True, "plots": sorted(plots), "items": items, "records": records,
                "source": "pasture_sensor / pasture_records（与草场载畜共用）"}
    except Exception as exc:  # noqa: BLE001 草场异常不影响产品查询
        return {"available": False, "plots": sorted(plots), "items": [], "records": [],
                "message": f"草场数据暂不可用：{exc}"}


def _details_text(details: Dict) -> str:
    return "，".join(f"{DETAIL_LABELS.get(k, k)}={v}" for k, v in (details or {}).items()
                     if v not in (None, ""))


def _build_one(animal: Dict) -> Dict:
    animal_id = animal["animal_id"]
    code = _canonical_code(animal)
    evts = LS.events(animal_id, limit=200)
    obs = LS.latest_observations(animal_id, days=365)
    ledger = TS.list_events(trace_code=code, ascending=True)

    weight_series = LS.series(animal_id, "weight", limit=100)
    weight_summary = None
    if weight_series:
        vals = [w["value"] for w in weight_series]
        days = None
        try:
            d0 = datetime.strptime(str(weight_series[0]["ts"])[:10], "%Y-%m-%d")
            d1 = datetime.strptime(str(weight_series[-1]["ts"])[:10], "%Y-%m-%d")
            days = (d1 - d0).days
        except ValueError:
            days = None
        weight_summary = {
            "first": round(vals[0], 1), "last": round(vals[-1], 1),
            "min": round(min(vals), 1), "max": round(max(vals), 1),
            "gain": round(vals[-1] - vals[0], 1),
            "adg": round((vals[-1] - vals[0]) / days, 3) if days else None,
            "days": days,
        }

    counts: Dict[str, int] = {}
    for event in evts:
        counts[event["type"]] = counts.get(event["type"], 0) + 1

    phenotype = H.phenotype_map().get(animal_id)
    health = None
    try:
        result = H.assess(animal_id, recent=obs, animal=animal)
        if result.get("ok"):
            health = {"level": result.get("level"), "score": result.get("score"),
                      "suspected": result.get("suspected"), "flags": result.get("flags", []),
                      "confidence": result.get("confidence")}
    except Exception:  # noqa: BLE001 健康评估失败不影响溯源
        health = None
    alerts = []
    try:
        for alert in AC.list_alerts(status="active", category="health", limit=200):
            if str(alert.get("rule_id") or "") == f"health:{animal_id}":
                alerts.append({"level": alert.get("level"), "title": alert.get("title"),
                               "ts": alert.get("ts"), "status": alert.get("status")})
    except Exception:  # noqa: BLE001
        alerts = []

    latest = obs[0] if obs else {}
    latest_metrics = {k: latest.get(k) for k in
                      ("ts", "temp", "activity", "intake", "bcs", "weight")
                      if latest.get(k) is not None}
    timeline: List[Dict] = []
    for event in evts:
        # 溯源登记同步过来的生产事件只在五环节账本中展示一次。
        if (event.get("payload") or {}).get("trace_event_id"):
            continue
        timeline.append({"ts": event["ts"], "type": event["type"],
                         "note": event.get("note", ""), "source": "production"})
    for item in ledger:
        bits = [item.get("location"), item.get("operator"), _details_text(item.get("details") or {})]
        timeline.append({"ts": item["event_time"],
                         "type": f"{STAGE_LABELS.get(item['stage'], item['stage'])} · {item['event_type']}",
                         "note": " · ".join(str(x) for x in bits if x), "source": "trace",
                         "event_id": item["id"], "event_hash": item["event_hash"]})
    for observation in obs[:5]:
        bits = []
        if observation.get("temp") is not None:
            bits.append(f"体温{observation['temp']}℃")
        if observation.get("weight") is not None:
            bits.append(f"体重{observation['weight']}kg")
        if observation.get("activity") is not None:
            bits.append(f"活动量{observation['activity']}")
        if observation.get("intake") is not None:
            bits.append(f"采食量{observation['intake']}kg")
        if bits:
            timeline.append({"ts": observation.get("ts"), "type": "观测", "note": "，".join(bits),
                             "source": "observation"})
    timeline.append({"ts": animal.get("created_at"), "type": "建档", "note": "个体档案创建",
                     "source": "profile"})
    timeline = sorted([t for t in timeline if t.get("ts")],
                      key=lambda x: x["ts"], reverse=True)

    stages = []
    for meta in STAGE_META:
        stage_events = [e for e in ledger if e["stage"] == meta["key"]]
        stages.append({**meta, "completed": bool(stage_events), "count": len(stage_events),
                       "last_time": stage_events[-1]["event_time"] if stage_events else None,
                       "events": stage_events})
    present = [s["key"] for s in stages if s["completed"]]
    current = max(present, key=lambda s: STAGE_RANK[s]) if present else None
    return {
        "ok": True, "kind": "individual", "code": code, "animal": animal,
        "age_days": LS.age_days(animal), "weight_summary": weight_summary,
        "weight_series": weight_series, "event_counts": counts,
        "observation_count": len(obs), "latest_metrics": latest_metrics,
        "phenotype": phenotype, "health": health, "alerts": alerts[:5],
        "timeline": timeline[:150], "stages": stages, "trace_events": ledger,
        "integrity": TS.verify(code), "completed_stages": len(present),
        "current_stage": current, "current_stage_label": STAGE_LABELS.get(current, "未登记"),
        "chain_complete": len(present) == len(STAGE_META),
        "batch_nos": sorted({e["batch_no"] for e in ledger if e.get("batch_no")}),
        "pasture": _pasture_links(animal_id, evts, ledger),
        "public_url": f"/trace/{code}",
        "data_sources": {
            "profile": "animals（个体档案）", "health": "observations + 健康评估",
            "phenotype": "羊只性能测定主表", "pasture": "转场/养殖事件的地块编号",
            "ledger": "trace_events（五环节只追加账本）",
        },
        "verify_hint": "输入个体号、耳标、溯源码或批次号均可查询；扫码可打开消费端链路。",
    }


def build(key: str) -> Dict:
    """按个体号、耳标、溯源码或批次汇总全生命周期档案。"""
    animals, is_batch = _resolve(key)
    if not animals:
        return {"ok": False, "message": f"未找到与 {key} 关联的个体或溯源记录"}
    if len(animals) == 1:
        result = _build_one(animals[0])
        result["query"] = key
        result["query_type"] = "batch" if is_batch else "individual"
        return result
    # 批次查询保留每个体独立哈希链，不拼接成一条伪链。
    items = [_build_one(a) for a in animals[:50]]
    return {
        "ok": True, "kind": "batch", "query": key, "query_type": "batch",
        "batch_no": key, "count": len(animals), "returned": len(items),
        "truncated": len(animals) > len(items), "items": items,
        "summary": {
            "complete": sum(1 for i in items if i["chain_complete"]),
            "integrity_errors": sum(1 for i in items if not i["integrity"]["valid"]),
            "events": sum(len(i["trace_events"]) for i in items),
        },
    }


def register(data: Dict) -> Dict:
    """登记环节事件，并同步既有生产事件、观测与在群状态。"""
    if not isinstance(data, dict):
        raise ValueError("请求体必须是 JSON 对象")
    animal_id = str(data.get("animal_id") or "").strip()
    animal = LS.get_animal(animal_id)
    if not animal:
        raise ValueError("个体不存在，请先在档案录入中建档")
    stage = STAGE_ALIASES.get(str(data.get("stage") or "").strip())
    if not stage:
        raise ValueError("环节必须为 birth/raising/slaughter/sale/table")
    event_type = str(data.get("event_type") or "").strip()
    if event_type not in EVENT_TYPES[stage]:
        raise ValueError(f"{STAGE_LABELS[stage]}环节不支持事件类型“{event_type}”")
    event_time = _event_time(data.get("event_time"))
    details = data.get("details") or {}
    if not isinstance(details, dict):
        raise ValueError("details 必须是 JSON 对象")
    details = {str(k).strip(): v for k, v in details.items() if str(k).strip() and v not in (None, "")}
    if len(json.dumps(details, ensure_ascii=False)) > 12000:
        raise ValueError("环节扩展信息过长")
    for key in NUMERIC_DETAILS:
        if key in details:
            try:
                details[key] = float(details[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{DETAIL_LABELS.get(key, key)}必须是数值") from exc
    if "withdrawal_days" in details and details["withdrawal_days"] < 0:
        raise ValueError("休药期不能为负数")

    code = _canonical_code(animal)
    existing = TS.list_events(trace_code=code, ascending=True)
    present = {e["stage"] for e in existing}
    if stage == "birth" and "birth" in present:
        raise ValueError("出生环节已登记；如需补充养殖记录，请选择养殖环节")
    if stage == "slaughter" and any(e["event_type"] == "屠宰" for e in existing):
        raise ValueError("该个体已有屠宰记录，不能重复屠宰")
    required = {"sale": "slaughter", "table": "sale"}.get(stage)
    if required and required not in present:
        raise ValueError(f"请先登记{STAGE_LABELS[required]}环节，再登记{STAGE_LABELS[stage]}环节")
    rank = STAGE_RANK[stage]
    for event in existing:
        other_rank = STAGE_RANK.get(event["stage"], -1)
        if other_rank < rank and str(event["event_time"]) > event_time:
            raise ValueError(f"{STAGE_LABELS[stage]}时间不能早于已有{STAGE_LABELS.get(event['stage'], '')}记录")
        if other_rank > rank and str(event["event_time"]) < event_time:
            raise ValueError(f"{STAGE_LABELS[stage]}时间不能晚于已有{STAGE_LABELS.get(event['stage'], '')}记录")

    batch_no = str(data.get("batch_no") or "").strip()[:80]
    if not batch_no and stage in ("sale", "table"):
        prerequisite = "sale" if stage == "table" else "slaughter"
        batch_no = next((e["batch_no"] for e in reversed(existing)
                         if e["stage"] == prerequisite and e.get("batch_no")), "")
    if not batch_no and stage == "slaughter":
        batch_no = f"TZ{event_time[:10].replace('-', '')}{code[-6:]}"
    event = TS.append_event(
        trace_code=code, animal_id=animal_id, stage=stage, event_type=event_type,
        event_time=event_time, location=str(data.get("location") or "").strip()[:160],
        operator=str(data.get("operator") or "").strip()[:80], batch_no=batch_no,
        details=details, source=str(data.get("source") or "manual").strip()[:32] or "manual")

    warnings = []
    production_synced = False
    try:
        if stage == "raising":
            payload = dict(details)
            payload.update({"trace_event_id": event["id"], "batch_no": batch_no,
                            "location": event["location"], "operator": event["operator"]})
            note = " · ".join(x for x in (event["location"], event["operator"],
                                          _details_text(details)) if x)
            LS.add_event(animal_id, event_type, note=note, ts=event_time, payload=payload)
            production_synced = True
        if stage in ("birth", "raising") and "weight" in details:
            LS.add_observation(animal_id, ts=event_time, weight=details["weight"])
        if stage == "slaughter" and event_type == "屠宰":
            LS.upsert_animal(animal_id, status="已屠宰")
    except Exception as exc:  # noqa: BLE001 账本已提交，明确返回同步异常
        warnings.append(f"溯源事件已保存，但生产数据同步失败：{exc}")
    return {"ok": True, "code": code, "event": event, "production_synced": production_synced,
            "warnings": warnings, "message": "环节登记成功"}


def overview(limit: int = 100) -> Dict:
    """群体五环节总览，档案与账本按同一个 animal_id/trace_code 对齐。"""
    animals = LS.list_animals(limit=10000)
    grouped: Dict[str, List[Dict]] = {}
    for event in TS.list_events(ascending=True):
        grouped.setdefault(event["animal_id"], []).append(event)
    items = []
    stage_counts = {s["key"]: 0 for s in STAGE_META}
    for animal in animals:
        animal_id = animal["animal_id"]
        code = _canonical_code(animal)
        events = grouped.get(animal_id, [])
        present = {e["stage"] for e in events}
        for stage in present:
            if stage in stage_counts:
                stage_counts[stage] += 1
        current = max(present, key=lambda s: STAGE_RANK.get(s, -1)) if present else None
        integrity = TS.verify(code) if events else None
        items.append({
            "animal_id": animal_id, "ear_tag": animal.get("ear_tag"),
            "breed": animal.get("breed"), "farm": animal.get("farm"),
            "status": animal.get("status"), "code": code,
            "stages": {s["key"]: s["key"] in present for s in STAGE_META},
            "completed_stages": len(present), "chain_complete": len(present) == len(STAGE_META),
            "current_stage": current, "current_stage_label": STAGE_LABELS.get(current, "未登记"),
            "event_count": len(events), "last_event": events[-1] if events else None,
            "integrity_valid": integrity["valid"] if integrity else True,
            "batch_nos": sorted({e["batch_no"] for e in events if e.get("batch_no")}),
        })
    items.sort(key=lambda i: ((i["last_event"] or {}).get("id") or 0, str(i["animal_id"])), reverse=True)
    traced = sum(1 for i in items if i["event_count"])
    complete = sum(1 for i in items if i["chain_complete"])
    errors = sum(1 for i in items if not i["integrity_valid"])
    return {
        "ok": True, "stage_meta": STAGE_META,
        "summary": {"total_animals": len(items), "traced": traced, "complete": complete,
                    "completion_rate": round(complete * 100 / traced, 1) if traced else 0,
                    "integrity_errors": errors, "events": sum(i["event_count"] for i in items),
                    "stage_counts": stage_counts},
        "items": items[:max(1, min(int(limit), 500))],
    }
