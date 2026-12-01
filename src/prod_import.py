# -*- coding: utf-8 -*-
"""生产链数据批量导入
=========================================================

支持三种来源，共用同一套字段口径（与「羊只性能测定 · 数据采集」一致）：

    batch    批量上传：CSV / Excel，可只含观测字段，个体需已建档
    template 模板上传：CSV / Excel，按标准模板一次性写入档案 + 观测
    pda      PDA 上传：CSV / JSON，观测字段优先，可携带档案字段自动建档

原始文件由接口层保存到 data/uploads/production/ 或 data/pda/incoming/，
本模块只负责把解析后的行写入 livestock.db，并返回逐行校验结果。
"""
from __future__ import annotations

import io
import json
import re
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

from src import livestock_store as LS

# 模板列：档案 10 项 + 扩展档案 + 观测/体尺
TEMPLATE_COLS = [
    "牧场名", "地址", "个体号", "免疫耳号", "品种", "出生地", "年度", "性别",
    "年龄", "被毛颜色", "出生日期", "来源", "胎次", "状态",
    "观测时间", "体温(℃)", "活动量", "采食量(kg)", "体况评分",
    "体重(kg)", "毛辫长(cm)", "体高(cm)", "体斜长(cm)", "胸围(cm)",
    "腹围(cm)", "胸深(cm)", "胸宽(cm)", "管围(cm)", "尻宽(cm)", "备注",
]

# 档案别名（归一化后的列名 → livestock_store.animals 字段）
ARCHIVE_ALIASES = {
    "牧场名": "farm", "牧场": "farm", "场名": "farm", "farm": "farm",
    "地址": "address", "address": "address",
    "个体号": "animal_id", "个体编号": "animal_id", "羊号": "animal_id",
    "animalid": "animal_id", "animal_id": "animal_id",
    "免疫耳号": "ear_tag", "耳号": "ear_tag", "eartag": "ear_tag",
    "品种": "breed", "breed": "breed",
    "出生地": "birth_place", "birthplace": "birth_place",
    "年度": "year", "year": "year",
    "性别": "sex", "sex": "sex",
    "年龄": "age", "age": "age",
    "被毛颜色": "coat_color", "毛色": "coat_color", "coatcolor": "coat_color",
    "出生日期": "birth_date", "birthdate": "birth_date",
    "来源": "origin", "origin": "origin",
    "胎次": "parity", "parity": "parity",
    "状态": "status", "status": "status",
}

# 观测别名（归一化后的列名 → observations 列名）
PHYSIO_ALIASES = {
    "体温": "temp", "温度": "temp", "temp": "temp",
    "活动量": "activity", "活动": "activity", "activity": "activity",
    "采食量": "intake", "采食": "intake", "intake": "intake",
    "体况评分": "bcs", "体况": "bcs", "bcs": "bcs",
}
MEASURE_ALIASES = {
    "毛辫长": "wool_length", "wool_length": "wool_length",
    "体重": "weight", "weight": "weight",
    "体高": "body_height", "body_height": "body_height",
    "体斜长": "body_slant", "body_slant": "body_slant",
    "胸围": "chest_girth", "chest_girth": "chest_girth",
    "腹围": "abdomen_girth", "abdomen_girth": "abdomen_girth",
    "胸深": "chest_depth", "chest_depth": "chest_depth",
    "胸宽": "chest_width", "chest_width": "chest_width",
    "管围": "cannon_girth", "cannon_girth": "cannon_girth",
    "尻宽": "rump_width", "rump_width": "rump_width",
}
TS_ALIASES = ("观测时间", "观测日期", "采样时间", "采集时间", "时间", "日期",
              "ts", "timestamp", "collectdate", "collect_date")

PHYSIO_RANGES = {"temp": (35.0, 43.0), "activity": (0.0, 300.0),
                 "intake": (0.0, 10.0), "bcs": (1.0, 5.0)}
# 与 app.py REAL_RANGES 保持一致的体尺合理范围
MEASURE_RANGES = {
    "wool_length": (5, 50), "weight": (15, 120),
    "body_height": (40, 100), "body_slant": (40, 110),
    "chest_girth": (50, 140), "abdomen_girth": (50, 140),
    "chest_depth": (15, 60), "chest_width": (8, 40),
    "cannon_girth": (4, 14), "rump_width": (8, 35),
}
METRIC_LABELS = {
    "temp": "体温", "activity": "活动量", "intake": "采食量", "bcs": "体况评分",
    "wool_length": "毛辫长", "weight": "体重", "body_height": "体高",
    "body_slant": "体斜长", "chest_girth": "胸围", "abdomen_girth": "腹围",
    "chest_depth": "胸深", "chest_width": "胸宽", "cannon_girth": "管围",
    "rump_width": "尻宽",
}
ARCHIVE_LABELS = {
    "farm": "牧场名", "address": "地址", "ear_tag": "免疫耳号", "breed": "品种",
    "birth_place": "出生地", "year": "年度", "sex": "性别", "age": "年龄",
    "coat_color": "被毛颜色", "birth_date": "出生日期", "origin": "来源",
    "parity": "胎次", "status": "状态",
}


def build_template_csv() -> str:
    """标准导入模板（仅表头，避免示例数据被误导入）。"""
    return "\ufeff" + ",".join(TEMPLATE_COLS) + "\r\n"


def _clean(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    s = str(value).strip()
    return "" if s.lower() in ("nan", "none", "null", "-") else s


def _norm_key(key) -> str:
    s = _clean(key)
    s = re.sub(r"[（(].*?[)）]", "", s)
    s = s.replace("*", "").replace(" ", "").replace("\n", "").replace("\r", "")
    return s.lower() if s.isascii() else s


def _find(norm: Dict[str, str], aliases) -> Optional[str]:
    for alias in aliases:
        if alias in norm and norm[alias] != "":
            return norm[alias]
    return None


def _norm_time(value: str) -> Optional[str]:
    """兼容 2026-11-15 / 2026/11/15 / Excel 时间戳。"""
    if not value:
        return None
    s = value.replace("/", "-").strip()
    if len(s) == 10:
        return s + " 00:00:00"
    return s


# 表头识别：出现在表头中的已知列（档案 / 观测 / 体尺 / 时间）
HEADER_KEYS = (set(ARCHIVE_ALIASES) | set(PHYSIO_ALIASES) | set(MEASURE_ALIASES)
               | {_norm_key(t) for t in TS_ALIASES} | {"备注"})
HEADER_ID_KEYS = {"个体号", "个体编号", "羊号", "animalid", "animal_id",
                  "免疫耳号", "耳号", "eartag"}


def _header_score(cells) -> int:
    """返回表头匹配度；不含个体标识列的行不算表头。"""
    keys = {k for k in (_norm_key(c) for c in cells) if k}
    if not keys & HEADER_ID_KEYS:
        return 0
    return len(keys & HEADER_KEYS)


def _read_excel(raw: bytes):
    """读取 Excel：自动挑选数据工作表并定位表头行。

    兼容含封面页、标题行、空行或序号列的表型数据表（如「数据汇总」）。
    """
    sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, header=None, dtype=str)
    best = None  # (匹配度, 工作表名, 表头行号)
    for name, frame in sheets.items():
        if frame is None or frame.empty:
            continue
        for row in range(min(len(frame), 30)):
            score = _header_score(frame.iloc[row].tolist())
            if score and (best is None or score > best[0]):
                best = (score, name, row)
    if not best:
        df = pd.read_excel(io.BytesIO(raw), dtype=str)
        df = df.dropna(axis=0, how="all")
        return df.to_dict(orient="records"), [str(c) for c in df.columns]

    _, name, header_row = best
    frame = sheets[name]
    header = []
    seen: Dict[str, int] = {}
    for idx, cell in enumerate(frame.iloc[header_row].tolist()):
        label = _clean(cell)
        if not label or label.lower().startswith("unnamed"):
            label = f"列{idx + 1}"
        if label in seen:
            seen[label] += 1
            label = f"{label}_{seen[label]}"
        else:
            seen[label] = 1
        header.append(label)
    body = frame.iloc[header_row + 1:].copy()
    body.columns = header
    body = body.dropna(axis=0, how="all")
    body = body.loc[:, [not re.fullmatch(r"列\d+", str(c)) for c in body.columns]]
    body = body.dropna(axis=1, how="all")
    return (body.to_dict(orient="records"),
            [str(c) for c in body.columns])


def read_table(raw: bytes, filename: str):
    """解析上传文件，返回 (记录列表, 列名列表)。支持 CSV / Excel / JSON。"""
    lower = (filename or "").lower()
    if lower.endswith(".json"):
        data = json.loads(raw.decode("utf-8-sig"))
        if isinstance(data, dict):
            data = data.get("records") or data.get("data") or [data]
        if not isinstance(data, list):
            raise ValueError("JSON 需为记录数组，或含 records 字段")
        records = [r for r in data if isinstance(r, dict)]
        columns = list(records[0].keys()) if records else []
        return records, columns
    if lower.endswith((".xlsx", ".xls")):
        return _read_excel(raw)
    else:
        try:
            df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False,
                             encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False,
                             encoding="gbk")
    return df.to_dict(orient="records"), [str(c) for c in df.columns]


def load_records(raw: bytes, filename: str) -> List[Dict]:
    """解析上传文件为行字典。"""
    return read_table(raw, filename)[0]


def validate_template_header(columns: List[str]) -> Optional[str]:
    """模板上传：检查关键列是否存在。"""
    keys = {_norm_key(c) for c in columns}
    if not keys:
        return "文件为空或没有表头"
    missing = [c for c in ("牧场名", "个体号", "品种", "性别") if c not in keys]
    if missing:
        return "模板缺少必需列：" + "、".join(missing) + "；请下载最新模板"
    if not any(k in keys for k in ("体温", "体重", "活动量", "采食量")):
        return "模板缺少观测列（体温/活动量/采食量/体重至少一项）"
    return None


ID_ALIASES = ("个体号", "个体编号", "羊号", "animalid", "animal_id")
EAR_ALIASES = ("免疫耳号", "耳号", "eartag")


def _normalize_row(row: Dict) -> Dict[str, str]:
    norm: Dict[str, str] = {}
    for k, v in row.items():
        key = _norm_key(k)
        if key:
            norm[key] = _clean(v)
    return norm


def _duplicate_local_ids(records: List[Dict]) -> Dict[str, set]:
    """找出「同个体号、不同免疫耳号」的行（个体号为牧场内编号的场景）。"""
    id_ears: Dict[str, set] = {}
    for row in records:
        norm = _normalize_row(row)
        local_id = _find(norm, ID_ALIASES)
        ear = _find(norm, EAR_ALIASES)
        if local_id and ear:
            id_ears.setdefault(local_id, set()).add(ear)
    return {k: v for k, v in id_ears.items() if len(v) > 1}


def import_records(records: List[Dict], source: str = "batch") -> Dict:
    """把行记录写入 livestock.db，返回逐行结果。"""
    accepted = 0
    observations = 0
    created = 0
    updated = 0
    failed: List[Dict] = []
    renamed: List[Dict] = []
    # 个体号跨牧场重复时，用「个体号-免疫耳号」保持个体唯一，避免互相覆盖
    dup_ids = _duplicate_local_ids(records)

    for idx, row in enumerate(records, start=2):  # 第 1 行为表头
        try:
            norm = _normalize_row(row)
            if not any(norm.values()):
                continue

            aid = _find(norm, ID_ALIASES)
            ear = _find(norm, EAR_ALIASES)
            if not aid:
                aid = ear
            if not aid:
                failed.append({"row": idx, "reason": "缺少个体号（或免疫耳号）"})
                continue
            if ear and aid in dup_ids and ear in dup_ids[aid]:
                aid = f"{aid}-{ear}"
                renamed.append({"row": idx, "animal_id": aid})

            fields: Dict = {}
            for cn, col in ARCHIVE_ALIASES.items():
                if cn not in norm or norm[cn] == "" or col == "animal_id":
                    continue
                value = norm[cn]
                if col in ("age", "parity"):
                    try:
                        value = float(value) if col == "age" else int(float(value))
                    except ValueError:
                        failed.append({"row": idx, "reason": f"{ARCHIVE_LABELS.get(col, col)} 非数值：{value}"})
                        raise _RowError
                fields[col] = value

            metrics: Dict[str, float] = {}
            bad: List[str] = []
            for cn, col in {**PHYSIO_ALIASES, **MEASURE_ALIASES}.items():
                if cn not in norm or norm[cn] == "":
                    continue
                try:
                    fv = float(norm[cn])
                except ValueError:
                    bad.append(f"{METRIC_LABELS.get(col, col)} 非数值：{norm[cn]}")
                    continue
                rng = PHYSIO_RANGES.get(col) or MEASURE_RANGES.get(col)
                if rng and not (rng[0] <= fv <= rng[1]):
                    bad.append(f"{METRIC_LABELS.get(col, col)}={fv} 超出合理范围 [{rng[0]}, {rng[1]}]")
                    continue
                metrics[col] = fv
            if bad:
                failed.append({"row": idx, "reason": "；".join(bad)})
                continue

            existing = LS.get_animal(aid)
            if (existing and ear and _clean(existing.get("ear_tag"))
                    and _clean(existing.get("ear_tag")) != ear):
                # 库中同号个体耳标不同：视为另一只羊，改用「个体号-耳号」
                aid = f"{aid}-{ear}"
                renamed.append({"row": idx, "animal_id": aid})
                existing = LS.get_animal(aid)
            if existing:
                upd = {k: v for k, v in fields.items() if v != ""}
                if upd:
                    LS.upsert_animal(aid, **upd)
                    updated += 1
            else:
                for col in ("farm", "breed", "sex"):
                    if not fields.get(col):
                        failed.append({"row": idx, "reason": f"个体未建档，缺少{ARCHIVE_LABELS[col]}"})
                        raise _RowError
                LS.upsert_animal(aid, **fields)
                created += 1

            if metrics:
                ts = None
                for alias in TS_ALIASES:
                    if norm.get(alias):
                        ts = _norm_time(norm[alias])
                        break
                res = LS.add_observation(aid, ts, **metrics)
                if not res.get("ok"):
                    failed.append({"row": idx, "reason": res.get("error") or "观测写入失败"})
                    continue
                observations += 1
            accepted += 1
        except _RowError:
            continue
        except Exception as e:  # noqa: BLE001
            failed.append({"row": idx, "reason": str(e)})

    return {"ok": True, "source": source, "total": len(records),
            "accepted": accepted, "observations": observations,
            "animals_created": created, "animals_updated": updated,
            "renamed": renamed[:20], "renamed_count": len(renamed),
            "failed": failed[:200], "failed_count": len(failed)}


class _RowError(Exception):
    """行级校验失败，已写入 failed 列表。"""
