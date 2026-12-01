# -*- coding: utf-8 -*-
"""国家统计局羊只生产与市场数据。

国家统计局「国家数据」对羊只主要发布年度/季度指标（羊存栏、羊出栏、
羊肉产量），月度价格类数据由农业农村部等部门发布。本模块内置一份
公开数据参考快照，并支持把官网导出的月度/季度/年度/地区数据导入本地，
统一落到 sales.db，供羊只销售模块聚合展示。

数据来源：https://data.stats.gov.cn/
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from src import sales_store as SS

SOURCE = "国家统计局公开数据"
SNAPSHOT_NOTE = "内置参考快照，可在「市场行情 · 导入官方数据」中更新"

INDICATOR_LABELS = {
    "mutton_output": "羊肉产量",
    "sheep_slaughter": "羊出栏",
    "sheep_stock": "羊存栏",
    "mutton_price": "羊肉价格",
}

# 官方公开数据快照（数值均为国家统计局发布口径）
SNAPSHOT = [
    {"indicator": "mutton_output", "label": "羊肉产量", "frequency": "annual",
     "period": "2024", "region": "全国", "value": 518, "unit": "万吨",
     "source": "国家统计局2024年国民经济和社会发展统计公报",
     "source_url": "https://www.stats.gov.cn/xxgk/sjfb/tjgb2020/202502/t20250228_1958817.html"},
    {"indicator": "mutton_output", "label": "羊肉产量", "frequency": "annual",
     "period": "2025", "region": "全国", "value": 496, "unit": "万吨",
     "source": "国家统计局2025年国民经济和社会发展统计公报",
     "source_url": "https://www.stats.gov.cn/sj/zxfbhjd/202602/t20260228_1962662.html"},
    {"indicator": "sheep_slaughter", "label": "羊出栏", "frequency": "annual",
     "period": "2025", "region": "全国", "value": 30143, "unit": "万只",
     "source": "国家统计局：2025年农业经济形势稳中向好",
     "source_url": "https://www.stats.gov.cn/sj/zxfbhjd/202601/t20260119_1962332.html"},
    {"indicator": "sheep_stock", "label": "羊存栏", "frequency": "annual",
     "period": "2025", "region": "全国", "value": 27962, "unit": "万只",
     "source": "国家统计局：2025年农业经济形势稳中向好",
     "source_url": "https://www.stats.gov.cn/sj/zxfbhjd/202601/t20260119_1962332.html"},
    {"indicator": "mutton_output", "label": "羊肉产量", "frequency": "quarterly",
     "period": "2026Q1", "region": "全国", "value": 103, "unit": "万吨",
     "source": "国家统计局：2026年一季度农业生产形势",
     "source_url": "https://www.stats.gov.cn/sj/zxfbhjd/202604/t20260417_1963346.html"},
    {"indicator": "sheep_slaughter", "label": "羊出栏", "frequency": "quarterly",
     "period": "2026Q1", "region": "全国", "value": 6500, "unit": "万只",
     "source": "国家统计局：2026年一季度农业生产形势",
     "source_url": "https://www.stats.gov.cn/sj/zxfbhjd/202604/t20260417_1963346.html"},
    {"indicator": "sheep_stock", "label": "羊存栏", "frequency": "quarterly",
     "period": "2026Q1", "region": "全国", "value": 28096, "unit": "万只",
     "source": "国家统计局：2026年一季度农业生产形势",
     "source_url": "https://www.stats.gov.cn/sj/zxfbhjd/202604/t20260417_1963346.html"},
]

IMPORT_ALIASES = {
    "指标": "label", "指标名称": "label", "indicator": "label",
    "频率": "frequency", "周期": "frequency", "frequency": "frequency",
    "期间": "period", "时间": "period", "period": "period",
    "地区": "region", "区域": "region", "region": "region",
    "数值": "value", "值": "value", "value": "value",
    "单位": "unit", "unit": "unit",
    "来源": "source", "数据来源": "source", "source": "source",
    "来源链接": "source_url", "链接": "source_url", "source_url": "source_url",
}
FREQ_ALIASES = {
    "月": "monthly", "月度": "monthly", "月报": "monthly", "monthly": "monthly",
    "季": "quarterly", "季度": "quarterly", "季报": "quarterly", "quarterly": "quarterly",
    "年": "annual", "年度": "annual", "年报": "annual", "annual": "annual",
}


def bootstrap() -> int:
    """市场缓存为空时写入官方参考快照，保证首次打开即可看到基线。"""
    if not SS.market_empty():
        return 0
    rows = [dict(item, updated_at="") for item in SNAPSHOT]
    return SS.upsert_market(rows)


def _norm_key(key) -> str:
    s = str(key or "").strip().replace(" ", "")
    s = re.sub(r"[（(].*?[)）]", "", s)
    return s.lower() if s.isascii() else s


def _indicator(label: str) -> str:
    for code, name in INDICATOR_LABELS.items():
        if name in label:
            return code
    return label


def _norm_period(period: str, freq: str) -> str:
    """把 2025年 / 2026年1季度 / 2026年1月 统一成可排序的期间。"""
    s = str(period or "").replace("/", "-").strip()
    if freq == "annual":
        m = re.search(r"(\d{4})", s)
        return m.group(1) if m else s
    if freq == "quarterly":
        m = re.search(r"(\d{4})\D*?([1-4])", s)
        return f"{m.group(1)}Q{m.group(2)}" if m else s
    m = re.search(r"(\d{4})\D+?(\d{1,2})", s)
    return f"{m.group(1)}-{int(m.group(2)):02d}" if m else s


def normalize_rows(records: List[Dict]) -> Dict:
    """把官网导出的表格行归一化为市场序列，逐行返回错误。"""
    rows: List[Dict] = []
    failed: List[Dict] = []
    for idx, raw in enumerate(records, start=2):
        norm: Dict[str, str] = {}
        for k, v in raw.items():
            key = IMPORT_ALIASES.get(_norm_key(k))
            if key:
                norm[key] = str(v).strip() if v is not None else ""
        if not any(norm.values()):
            continue
        label = norm.get("label") or ""
        value = norm.get("value") or ""
        period = norm.get("period") or ""
        freq = FREQ_ALIASES.get(_norm_key(norm.get("frequency") or ""))
        if not label or not period:
            failed.append({"row": idx, "reason": "缺少指标或期间"})
            continue
        if not freq:
            failed.append({"row": idx, "reason": f"频率需为月度/季度/年度：{norm.get('frequency')}"})
            continue
        try:
            number = float(value.replace(",", ""))
        except ValueError:
            failed.append({"row": idx, "reason": f"数值非数字：{value}"})
            continue
        code = _indicator(label)
        period = _norm_period(period, freq)
        rows.append({
            "indicator": code, "label": INDICATOR_LABELS.get(code, label),
            "frequency": freq, "period": period,
            "region": norm.get("region") or "全国",
            "value": number, "unit": norm.get("unit") or "",
            "source": norm.get("source") or SOURCE,
            "source_url": norm.get("source_url") or "",
        })
    return {"ok": True, "rows": rows, "failed": failed[:200],
            "failed_count": len(failed), "accepted": len(rows)}


def frequency_label(freq: str) -> str:
    return {"monthly": "月度", "quarterly": "季度", "annual": "年度"}.get(freq, freq)


def series(frequency: str = "annual", indicator: Optional[str] = None) -> Dict:
    bootstrap()
    freq = FREQ_ALIASES.get(frequency, frequency)
    if freq not in ("monthly", "quarterly", "annual"):
        freq = "annual"
    items = SS.list_market(indicator=indicator, frequency=freq)
    groups: Dict[str, List[Dict]] = {}
    for row in items:
        groups.setdefault(row["label"], []).append(
            {"period": row["period"], "value": row["value"], "unit": row["unit"],
             "region": row["region"], "source": row["source"]})
    latest = []
    for label, points in groups.items():
        last = sorted(points, key=lambda p: p["period"])[-1]
        latest.append({"label": label, "period": last["period"], "value": last["value"],
                       "unit": last["unit"]})
    meta = SS.market_meta()
    return {"ok": True, "frequency": freq, "frequency_label": frequency_label(freq),
            "indicators": [{"key": k, "label": v} for k, v in INDICATOR_LABELS.items()],
            "series": [{"label": k, "points": sorted(v, key=lambda p: p["period"])}
                       for k, v in groups.items()],
            "latest": sorted(latest, key=lambda x: x["label"]),
            "items": items, "meta": meta,
            "source": SOURCE, "note": SNAPSHOT_NOTE,
            "source_url": "https://data.stats.gov.cn/"}
