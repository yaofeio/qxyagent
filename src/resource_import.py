# -*- coding: utf-8 -*-
"""资源与经营数据导入

两类数据，字段与系统内现有口径一致：

    weight   体重记录 -> observations（与生产链「保存观测」同表同单位）
    pasture  草场监测 -> pasture_records（与载畜量核算同字段）

支持 CSV / Excel / JSON，原始文件由接口层归档到 data/uploads/resource/。
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from src import livestock_store as LS
from src import pasture_store as PS
from src import prod_import as PI

KINDS = ("weight", "pasture")

WEIGHT_COLS = ["个体号", "观测时间", "体重(kg)", "活动量", "采食量(kg)", "体况评分", "备注"]
PASTURE_COLS = ["监测日期", "地块/草场", "面积(hm²)", "产草量(kg DM/hm²)", "利用率", "植被盖度(%)", "备注"]

WEIGHT_RANGE = (15.0, 120.0)
PHYSIO_RANGES = {"activity": (0.0, 300.0), "intake": (0.0, 10.0), "bcs": (1.0, 5.0)}


def build_template(kind: str) -> str:
    cols = PASTURE_COLS if kind == "pasture" else WEIGHT_COLS
    return "\ufeff" + ",".join(cols) + "\r\n"


def template_columns(kind: str) -> List[str]:
    return PASTURE_COLS if kind == "pasture" else WEIGHT_COLS


def validate_template(kind: str, columns: List[str]) -> Optional[str]:
    keys = {_norm(k) for k in columns}
    if kind == "pasture":
        need = ("面积", "产草量")
    else:
        need = ("个体号", "体重")
    missing = [n for n in need if n not in keys]
    if missing:
        return "模板缺少必需列：" + "、".join(missing) + "；请下载最新模板"
    return None


def _norm(key) -> str:
    s = str(key or "").strip()
    s = re.sub(r"[（(].*?[)）]", "", s)
    s = s.replace("*", "").replace(" ", "").replace("\n", "").replace("\r", "")
    return s.lower() if s.isascii() else s


def _clean(value) -> str:
    s = str(value).strip() if value is not None else ""
    return "" if s.lower() in ("nan", "none", "null", "-") else s


def _num(value) -> Optional[float]:
    s = str(value).strip().replace(",", "").replace("%", "").replace("％", "")
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _norm_time(value: str) -> str:
    s = value.replace("/", "-").strip()
    return s + " 00:00:00" if len(s) == 10 else s


def import_records(kind: str, records: List[Dict], source: str = "batch") -> Dict:
    if kind not in KINDS:
        return {"ok": False, "error": f"未知数据类型：{kind}"}
    if kind == "pasture":
        return _import_pasture(records, source)
    return _import_weight(records, source)


def _import_weight(records: List[Dict], source: str) -> Dict:
    accepted, obs, failed = 0, 0, []
    for idx, row in enumerate(records, start=2):
        norm = {}
        for k, v in row.items():
            key = _norm(k)
            if key:
                norm[key] = _clean(v)
        if not any(norm.values()):
            continue
        aid = norm.get("个体号") or norm.get("animal_id") or norm.get("羊号") or norm.get("耳号")
        if not aid:
            failed.append({"row": idx, "reason": "缺少个体号"})
            continue
        if not LS.get_animal(aid):
            failed.append({"row": idx, "reason": f"个体 {aid} 未建档，请先在档案录入建档"})
            continue
        raw_weight = norm.get("体重") or norm.get("weight")
        weight = _num(raw_weight)
        if weight is None:
            failed.append({"row": idx, "reason": "缺少体重或体重非数值"})
            continue
        if not (WEIGHT_RANGE[0] <= weight <= WEIGHT_RANGE[1]):
            failed.append({"row": idx, "reason": f"体重 {weight} 超出合理范围 [{WEIGHT_RANGE[0]}, {WEIGHT_RANGE[1]}]"})
            continue

        metrics = {"weight": weight}
        bad = []
        for key, col in (("活动量", "activity"), ("采食量", "intake"), ("体况评分", "bcs")):
            v = norm.get(key)
            if not v:
                continue
            fv = _num(v)
            rng = PHYSIO_RANGES[col]
            if fv is None or not (rng[0] <= fv <= rng[1]):
                bad.append(f"{key}={v} 超出合理范围 [{rng[0]}, {rng[1]}]")
                continue
            metrics[col] = fv
        if bad:
            failed.append({"row": idx, "reason": "；".join(bad)})
            continue

        ts = norm.get("观测时间") or norm.get("日期") or norm.get("时间") or norm.get("ts")
        res = LS.add_observation(aid, _norm_time(ts) if ts else None, **metrics)
        if not res.get("ok"):
            failed.append({"row": idx, "reason": res.get("error") or "写入失败"})
            continue
        accepted += 1
        obs += 1

    return {"ok": True, "kind": "weight", "source": source, "total": len(records),
            "accepted": accepted, "observations": obs, "records": 0,
            "failed": failed[:200], "failed_count": len(failed)}


def _import_pasture(records: List[Dict], source: str) -> Dict:
    accepted, saved, failed = 0, 0, []
    for idx, row in enumerate(records, start=2):
        norm = {}
        for k, v in row.items():
            key = _norm(k)
            if key:
                norm[key] = _clean(v)
        if not any(norm.values()):
            continue
        area = _num(norm.get("面积"))
        yield_ = _num(norm.get("产草量") or norm.get("产量"))
        if area is None or area <= 0:
            failed.append({"row": idx, "reason": "缺少面积或面积非正数"})
            continue
        if yield_ is None or yield_ <= 0:
            failed.append({"row": idx, "reason": "缺少产草量或产草量非正数"})
            continue
        util = _num(norm.get("利用率"))
        if util is not None and util > 1:
            util = util / 100.0
        if util is not None and not (0.1 <= util <= 0.9):
            failed.append({"row": idx, "reason": f"利用率 {util} 超出合理范围 [0.1, 0.9]"})
            continue
        coverage = _num(norm.get("植被盖度"))
        if coverage is not None and not (0 <= coverage <= 100):
            failed.append({"row": idx, "reason": f"植被盖度 {coverage} 超出 0~100"})
            continue
        ts = norm.get("监测日期") or norm.get("日期") or norm.get("时间") or norm.get("ts")
        res = PS.add_record(area, yield_, _norm_time(ts) if ts else None,
                            plot=norm.get("地块/草场") or norm.get("地块") or norm.get("草场") or "",
                            utilization=util, coverage=coverage,
                            note=norm.get("备注") or "", source=source)
        if not res.get("ok"):
            failed.append({"row": idx, "reason": res.get("error") or "写入失败"})
            continue
        accepted += 1
        saved += 1

    return {"ok": True, "kind": "pasture", "source": source, "total": len(records),
            "accepted": accepted, "observations": 0, "records": saved,
            "failed": failed[:200], "failed_count": len(failed)}


def load_table(raw: bytes, filename: str):
    """复用生产链导入的 CSV/Excel/JSON 解析。"""
    return PI.read_table(raw, filename)
