# -*- coding: utf-8 -*-
"""羊只销售：台账、营销总览与市场行情聚合。

数据全部来自既有数据源：
  - 个体档案与体重：livestock.db（与生产链、生长预测共用）
  - 销售环节事件：trace_events（全程溯源账本）
  - 国家统计局羊只指标：sales_market 参考快照 / 官网导入
本模块只新增销售台账与市场缓存，不复制个体基础数据。
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from src import livestock_store as LS
from src import sales_market as SM
from src import sales_store as SS

SOLD_STATUS = ("已销售", "已屠宰", "淘汰", "死亡")


def _inventory() -> Dict:
    animals = LS.list_animals(limit=10000)
    available, weights = [], []
    for animal in animals:
        status = str(animal.get("status") or "在群")
        if status in SOLD_STATUS:
            continue
        available.append(animal)
        ws = LS.series(animal["animal_id"], "weight", limit=1)
        if ws:
            weights.append(float(ws[-1]["value"]))
    near_market = 0
    try:
        from src import growth as G
        near_market = int(G.herd().get("summary", {}).get("near_market") or 0)
    except Exception:  # noqa: BLE001 生长模型异常不影响销售概览
        near_market = 0
    return {
        "total": len(animals), "available": len(available),
        "sold_or_removed": len(animals) - len(available),
        "avg_weight_kg": round(sum(weights) / len(weights), 1) if weights else None,
        "near_market": near_market,
        "source": "livestock.db（与生产链共用）",
    }


def _bucket(records: List[Dict], key_fn) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    for r in records:
        key = key_fn(r)
        item = out.setdefault(key, {"key": key, "heads": 0, "weight_kg": 0.0,
                                    "amount": 0.0, "count": 0})
        item["heads"] += int(r.get("heads") or 0)
        item["weight_kg"] += float(r.get("weight_kg") or 0)
        item["amount"] += float(r.get("amount") or 0)
        item["count"] += 1
    for item in out.values():
        item["weight_kg"] = round(item["weight_kg"], 1)
        item["amount"] = round(item["amount"], 2)
    return out


def overview(year: Optional[str] = None) -> Dict:
    year = str(year or datetime.now().year)[:4]
    records = SS.list_records(year=year, limit=10000)
    heads = sum(int(r.get("heads") or 0) for r in records)
    weight = sum(float(r.get("weight_kg") or 0) for r in records)
    amount = sum(float(r.get("amount") or 0) for r in records)
    priced = [(float(r["weight_kg"]), float(r["unit_price"]))
              for r in records if r.get("weight_kg") and r.get("unit_price")]
    avg_price = (round(sum(w * p for w, p in priced) / sum(w for w, _ in priced), 2)
                 if priced else None)
    avg_weight = round(weight / heads, 1) if heads else None

    monthly = []
    for m in range(1, 13):
        item = _bucket([r for r in records if str(r["sale_date"])[5:7] == f"{m:02d}"],
                       lambda r: f"{m}月").get(f"{m}月")
        monthly.append({"month": m, "label": f"{m}月",
                        "heads": (item or {}).get("heads", 0),
                        "amount": (item or {}).get("amount", 0.0),
                        "weight_kg": (item or {}).get("weight_kg", 0.0)})
    quarterly = []
    for q in range(1, 5):
        months = {(q - 1) * 3 + i for i in range(1, 4)}
        item = _bucket([r for r in records
                        if int(str(r["sale_date"])[5:7]) in months],
                       lambda r: f"Q{q}").get(f"Q{q}")
        quarterly.append({"quarter": f"Q{q}", "heads": (item or {}).get("heads", 0),
                          "amount": (item or {}).get("amount", 0.0)})

    region_map = _bucket(records, lambda r: r.get("region") or r.get("destination") or "未填")
    channel_map = _bucket(records, lambda r: r.get("channel") or "其他")
    buyer_map = _bucket(records, lambda r: r.get("buyer") or "未填")
    inventory = _inventory()
    marketing_rate = (round(heads / (heads + inventory["available"]) * 100, 1)
                      if (heads + inventory["available"]) else 0.0)
    return {
        "ok": True, "year": year,
        "summary": {
            "records": len(records), "heads": heads, "weight_kg": round(weight, 1),
            "amount": round(amount, 2), "avg_price": avg_price,
            "avg_weight_kg": avg_weight, "buyers": len([k for k in buyer_map if k != "未填"]),
            "last_sale_date": max([r["sale_date"] for r in records], default=None),
            "marketing_rate": marketing_rate,
        },
        "inventory": inventory,
        "monthly": monthly, "quarterly": quarterly,
        "regions": sorted(region_map.values(), key=lambda x: (-x["amount"], -x["heads"]))[:10],
        "channels": sorted(channel_map.values(), key=lambda x: -x["amount"]),
        "buyers": sorted(buyer_map.values(), key=lambda x: -x["amount"])[:8],
        "trace_sync": SS.last_sync("trace"),
        "data_sources": ["livestock.db 个体档案与体重", "trace_events 溯源销售环节",
                         "sales.db 销售台账", "国家统计局公开数据（参考快照/导入）"],
    }


def records(year: Optional[str] = None, channel: Optional[str] = None,
            region: Optional[str] = None, q: Optional[str] = None,
            limit: int = 200) -> Dict:
    items = SS.list_records(year=year, channel=channel, region=region, q=q, limit=limit)
    return {"ok": True, "items": items, "count": len(items),
            "channels": list(SS.CHANNELS)}


def add(data: Dict) -> Dict:
    return SS.add_record(data, source="manual")


def delete(rid: int) -> Dict:
    return SS.delete_record(rid)


def sync_trace() -> Dict:
    """把溯源「销售」环节事件同步为销售台账，按事件 ID 幂等。"""
    from src import trace_store as TS
    existing = SS.trace_event_ids()
    created, skipped, failed = 0, 0, []
    animals = {a["animal_id"]: a for a in LS.list_animals(limit=10000)}
    for event in TS.list_events(ascending=True):
        if event.get("stage") != "sale" or int(event["id"]) in existing:
            if event.get("stage") == "sale":
                skipped += 1
            continue
        details = event.get("details") or {}
        event_type = str(event.get("event_type") or "")
        channel = ("零售" if "零售" in event_type
                   else "餐饮" if "餐饮" in event_type
                   else "电商" if "电商" in event_type else "批发")
        animal = animals.get(str(event.get("animal_id") or "")) or {}
        try:
            SS.add_record({
                "sale_date": event.get("event_time"),
                "animal_id": event.get("animal_id") or "",
                "ear_tag": animal.get("ear_tag") or "",
                "batch_no": event.get("batch_no") or "",
                "heads": details.get("heads") or 1,
                "weight_kg": details.get("quantity_kg") or details.get("weight"),
                "unit_price": details.get("unit_price") or details.get("price"),
                "amount": details.get("amount"),
                "buyer": details.get("buyer") or event.get("location") or "",
                "destination": details.get("destination") or "",
                "region": details.get("region") or details.get("destination") or "",
                "channel": details.get("channel") or channel,
                "operator": event.get("operator") or "",
                "note": " · ".join(str(x) for x in (
                    details.get("product_name"), details.get("logistics_no")) if x),
            }, source="trace", trace_event_id=int(event["id"]))
            created += 1
        except ValueError as exc:
            failed.append({"event_id": event["id"], "reason": str(exc)})
    message = f"新增 {created} 条，跳过 {skipped} 条"
    SS.log_sync("trace", True, message, created)
    return {"ok": True, "created": created, "skipped": skipped,
            "failed": failed[:50], "failed_count": len(failed), "message": message}


def market(frequency: str = "annual", indicator: Optional[str] = None) -> Dict:
    return SM.series(frequency=frequency, indicator=indicator)


def import_market(records: List[Dict]) -> Dict:
    res = SM.normalize_rows(records)
    if not res["rows"]:
        SS.log_sync("market_import", False, "没有可导入的数据行", 0)
        return {"ok": False, "error": "没有可导入的数据行",
                "failed": res["failed"], "failed_count": res["failed_count"]}
    saved = SS.upsert_market(res["rows"])
    SS.log_sync("market_import", True, f"导入 {saved} 条", saved)
    return {"ok": True, "imported": saved, "failed": res["failed"],
            "failed_count": res["failed_count"]}
